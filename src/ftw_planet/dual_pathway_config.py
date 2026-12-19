"""Load experiment configurations from YAML when explicitly requested."""

import os
from pathlib import Path
from types import SimpleNamespace

import yaml


def load_config(script_file, default_filename, env_var, *, config_path=None):
    """Read YAML: explicit path, environment override, then bundled default.

    Default configs can live next to the script or in an ancestor's configs/
    directory. Explicit paths are relative to the current working directory.
    Importing a model module never consumes notebook or evaluator CLI arguments.
    """
    override = config_path or os.getenv(env_var)

    if override:
        path = Path(override).expanduser().resolve()
    else:
        directory = Path(script_file).resolve().parent
        candidates = [parent / "configs" / default_filename
                      for parent in (directory, *directory.parents)]
        path = next((p for p in candidates if p.is_file()), candidates[0])

    if not path.is_file():
        raise FileNotFoundError(f"Experiment configuration not found: {path}")

    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a YAML mapping")

    return config, path


def validate_config(config, path, *, flow=False):
    """Reject missing, unexpected, or incompatible experiment settings."""
    common = {
        "CONFIG_PATH", "DATA_ROOT", "HR_CHECKPOINT", "LR_CHECKPOINT",
        "TRAIN_MODE", "VERSION", "PREDICTOR_TYPE", "OUTPUT_DIR",
        "RESUME_CHECKPOINT", "NORMALIZER_PATH", "SEED", "HIDDEN_CHANNELS",
        "NUM_RES_BLOCKS", "EPOCHS", "BATCH_SIZE", "ACCUMULATION_STEPS",
        "LEARNING_RATE", "WEIGHT_DECAY", "USE_AMP", "FEATURE_LOSS_WEIGHT",
        "LR_SEG_LOSS_WEIGHT", "HR_SEG_LOSS_WEIGHT", "FEATURE_WARMUP_EPOCHS",
        "SEG_RAMPUP_EPOCHS", "INIT_FROM_LR_CHECKPOINT", "LR_BACKBONE",
        "LR_IN_CHANNELS", "NUM_CLASSES", "LR_ENCODER_WEIGHTS", "SEG_IGNORE_INDEX",
        "SEG_CLASS_WEIGHTS", "USE_WANDB", "WANDB_PROJECT", "WANDB_ENTITY",
        "WANDB_MODE", "WANDB_RUN_NAME",
    }
    flow_keys = {
        "FLOW_PARAMETERIZATION", "TRAIN_FLOW_STEPS", "FLOW_STEPS",
        "FLOW_KAPPA_POWER", "FLOW_TIME_DIM", "DEBUG_FINITE",
    }
    expected = common | (flow_keys if flow else set())
    missing, extra = expected - config.keys(), config.keys() - expected
    if missing or extra:
        raise ValueError(f"{path}: missing keys {sorted(missing)}; "
                         f"unexpected keys {sorted(extra, key=str)}")

    def require(key, condition, message):
        if not condition:
            raise ValueError(f"{path}: {key} {message}")

    for key in ("CONFIG_PATH", "DATA_ROOT", "HR_CHECKPOINT", "VERSION",
                "LR_BACKBONE", "WANDB_PROJECT"):
        require(key, isinstance(config[key], str) and bool(config[key].strip()),
                "must be a non-empty string")
    for key in ("LR_CHECKPOINT", "OUTPUT_DIR", "RESUME_CHECKPOINT",
                "NORMALIZER_PATH", "LR_ENCODER_WEIGHTS", "WANDB_ENTITY",
                "WANDB_RUN_NAME"):
        value = config[key]
        require(key, value is None or (isinstance(value, str) and bool(value.strip())),
                "must be null or a non-empty string")
    for key in ("USE_AMP", "USE_WANDB", *(("DEBUG_FINITE",) if flow else ())):
        require(key, type(config[key]) is bool, "must be true or false")
    for key in ("EPOCHS", "BATCH_SIZE", "ACCUMULATION_STEPS", "HIDDEN_CHANNELS",
                "LR_IN_CHANNELS", "NUM_CLASSES",
                *(("TRAIN_FLOW_STEPS", "FLOW_STEPS") if flow else ())):
        require(key, type(config[key]) is int and config[key] > 0,
                "must be a positive integer")
    for key in ("SEED", "SEG_IGNORE_INDEX", "NUM_RES_BLOCKS",
                "FEATURE_WARMUP_EPOCHS", "SEG_RAMPUP_EPOCHS"):
        require(key, type(config[key]) is int and config[key] >= 0,
                "must be a non-negative integer")
    for key in ("LEARNING_RATE", "WEIGHT_DECAY", "FEATURE_LOSS_WEIGHT",
                "LR_SEG_LOSS_WEIGHT", "HR_SEG_LOSS_WEIGHT",
                *(("FLOW_KAPPA_POWER",) if flow else ())):
        value = config[key]
        require(key, type(value) in (int, float) and 0 <= value < float("inf"),
                "must be a finite non-negative number")
    require("LEARNING_RATE", config["LEARNING_RATE"] > 0, "must be positive")
    require("TRAIN_MODE", config["TRAIN_MODE"] in ("dual", "hr_only"),
            "must be dual or hr_only")
    require("PREDICTOR_TYPE", config["PREDICTOR_TYPE"] in
            (("flow_unet",) if flow else ("unet", "projection")),
            "is not supported by this script")
    require("WANDB_MODE", config["WANDB_MODE"] in ("online", "offline", "disabled"),
            "must be online, offline or disabled")
    initialize = config["INIT_FROM_LR_CHECKPOINT"]
    require("INIT_FROM_LR_CHECKPOINT", initialize is None or type(initialize) is bool,
            "must be null, true or false")
    require("LR_CHECKPOINT", initialize is not True or config["LR_CHECKPOINT"] is not None,
            "must be set when INIT_FROM_LR_CHECKPOINT is true")
    weights = config["SEG_CLASS_WEIGHTS"]
    require("SEG_CLASS_WEIGHTS", isinstance(weights, list)
            and len(weights) == config["NUM_CLASSES"]
            and all(type(w) in (int, float) and 0 <= w < float("inf") for w in weights),
            "must contain one finite non-negative number per class")

    if flow:
        require("FLOW_PARAMETERIZATION",
                config["FLOW_PARAMETERIZATION"] == "continuous_endpoint_v1",
                "must be continuous_endpoint_v1 for this implementation")
        require("FLOW_KAPPA_POWER", config["FLOW_KAPPA_POWER"] > 0, "must be positive")
        dim = config["FLOW_TIME_DIM"]
        require("FLOW_TIME_DIM", type(dim) is int and dim >= 4 and dim % 2 == 0,
                "must be an even integer of at least 4")


def load_experiment_config(script_file, *, config_path=None, flow=False):
    """Load, validate and initialize one experiment's runtime configuration.

    Returns:
        SimpleNamespace: YAML settings, derived paths, runtime device and
        resolved W&B settings, accessed as attributes (e.g. cfg.BATCH_SIZE).

    Relative data/checkpoint/output paths retain their original meaning:
    they are relative to the current working directory.
    """
    import numpy as np
    import torch

    name = "dual_pathway_flow" if flow else "dual_pathway"
    raw, path = load_config(
        script_file, f"{name}.yaml", f"{name.upper()}_CONFIG", config_path=config_path,
    )
    validate_config(raw, path, flow=flow)
    cfg = SimpleNamespace(
        **raw,
        EXPERIMENT_CONFIG=raw,
        EXPERIMENT_CONFIG_PATH=path,
    )

    # Derive paths when the corresponding YAML setting is null.
    cfg.OUTPUT_DIR = Path(
        cfg.OUTPUT_DIR or
        f"outputs/{cfg.TRAIN_MODE}_pathway_{cfg.PREDICTOR_TYPE}_{cfg.VERSION}"
    )
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.RESUME_CHECKPOINT = Path(cfg.RESUME_CHECKPOINT or cfg.OUTPUT_DIR / "latest.pt")
    cfg.NORMALIZER_PATH = Path(cfg.NORMALIZER_PATH or cfg.OUTPUT_DIR / "feature_normalizer.pt")

    if cfg.INIT_FROM_LR_CHECKPOINT is None:
        cfg.INIT_FROM_LR_CHECKPOINT = cfg.LR_CHECKPOINT is not None
    cfg.SEG_CLASS_WEIGHTS = tuple(cfg.SEG_CLASS_WEIGHTS)

    # Environment variables take precedence over W&B settings in YAML.
    cfg.WANDB_PROJECT = os.getenv("WANDB_PROJECT", cfg.WANDB_PROJECT)
    cfg.WANDB_ENTITY = os.getenv("WANDB_ENTITY", cfg.WANDB_ENTITY) or None
    cfg.WANDB_MODE = os.getenv("WANDB_MODE", cfg.WANDB_MODE)
    cfg.WANDB_RUN_NAME = os.getenv("WANDB_NAME", cfg.WANDB_RUN_NAME or cfg.OUTPUT_DIR.name)

    cfg.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    return cfg
