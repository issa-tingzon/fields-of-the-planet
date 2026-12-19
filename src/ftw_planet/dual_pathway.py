from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

import dual_pathway_utils as utils
import dual_pathway_training as training
import dual_pathway_visualization as visualization
from dual_pathway_utils import (
    build_unet, augment_batch, FeatureNormalizer, decode_hr_features,
    resize_logits, mask_labels, gradient_norm, feature_loss,
)
from dual_pathway_training import log_wandb_epoch
from dual_pathway_visualization import plot_predictions
from dual_pathway_config import load_experiment_config


_cfg = None


def get_config():
    """Return the active config, loading the default lazily for notebook use."""
    global _cfg
    if _cfg is None:
        _cfg = load_experiment_config(__file__, flow=False)
    return _cfg


def configure(cfg):
    """Install an explicitly loaded config for this module's training callbacks."""
    global _cfg
    if _cfg is not cfg:
        _cfg = cfg
        _comparison_resources.cache_clear()
        _get_seg_loss.cache_clear()


def __getattr__(name):
    """Preserve read access to legacy module constants and cfg."""
    if name == "cfg":
        return get_config()
    if name == "SEG_LOSS":
        return _get_seg_loss()
    if name.isupper():
        cfg = get_config()
        if name in vars(cfg):
            return getattr(cfg, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_model(checkpoint_path, device=None):
    """Load and freeze a segmentation model from a checkpoint.

    Args:
        checkpoint_path: Path to the model checkpoint.
        device: Device for model and tensor operations.

    Returns:
        model, hp: Frozen model and checkpoint metadata.
    """
    cfg = get_config()
    device = cfg.DEVICE if device is None else device
    return utils.load_model(checkpoint_path, device)


def load_data(config_path=None, root=None):
    """Build training and validation dataloaders from a YAML configuration.

    Args:
        config_path: Path to the YAML configuration.
        root: Dataset root directory.

    Returns:
        Training and validation dataloaders.
    """
    cfg = get_config()
    config_path = cfg.CONFIG_PATH if config_path is None else config_path
    root = cfg.DATA_ROOT if root is None else root
    return utils.load_data(config_path, root, batch_size=cfg.BATCH_SIZE)


# Multiscale feature prediction
class MultiscaleUNet(nn.Module):
    """Multiscale U-Net using the SMP U-Net decoder.

    LR features enter at their native scales in both pathways. Each
    decoder scale predicts the corresponding normalized HR features.
    """

    def __init__(
        self,
        hr_channels,
        lr_channels,
        hidden_channels=None,
        num_res_blocks=None,
    ):
        cfg = get_config()
        hidden_channels = cfg.HIDDEN_CHANNELS if hidden_channels is None else hidden_channels
        num_res_blocks = cfg.NUM_RES_BLOCKS if num_res_blocks is None else num_res_blocks
        super().__init__()
        self.num_levels = n = len(hr_channels)
        self.widths = widths = tuple(hidden_channels * min(2**i, 4) for i in range(n))

        self.input_projections = nn.ModuleList(
            [nn.Conv2d(l, w, 1) for l, w in zip(lr_channels, widths)]
        )
        utils.initialize_multiscale_backbone(
            self, hr_channels, lr_channels, num_res_blocks
        )

    def forward(self, lr_features):
        skips = []
        for i, (projection, block, feature) in enumerate(
            zip(self.input_projections, self.encoder_blocks, lr_features)
        ):
            condition = projection(feature)
            if i == 0:
                x = condition
            else:
                x = self.downsamples[i - 1](x)
                if x.shape[-2:] != condition.shape[-2:]:
                    x = F.interpolate(x, size=condition.shape[-2:], mode="nearest")
                x = x + condition
            x = block(x)
            skips.append(x)

        predictions = [None] * self.num_levels
        i = self.num_levels - 1
        x = self.decoder.center(skips[-1]) + self.decoder_conditions[i](lr_features[i])
        predictions[i] = self.output_heads[i](x)

        # Run SMP decoder blocks individually to retain multiscale outputs.
        for j, block in enumerate(self.decoder.blocks):
            i = self.num_levels - 2 - j
            skip = skips[i]
            height, width = skip.shape[-2:]
            x = block(x, height, width, skip_connection=skip)
            x = x + self.decoder_conditions[i](lr_features[i])
            predictions[i] = self.output_heads[i](x)

        return predictions


# Dual-pathway student
class DualPathwayModel(nn.Module):
    """Share a trainable LR encoder between two segmentation pathways."""

    def __init__(
        self,
        lr_model,
        hr_channels,
        predictor_type=None,
        train_mode=None,
    ):
        """Initialize the shared student and feature predictor.

        Args:
            lr_model: LR segmentation U-Net.
            hr_channels: Channel counts of the teacher feature pyramid.
            predictor_type: Feature predictor architecture, either unet or projection.
        """
        cfg = get_config()
        predictor_type = cfg.PREDICTOR_TYPE if predictor_type is None else predictor_type
        train_mode = cfg.TRAIN_MODE if train_mode is None else train_mode
        super().__init__()
        # Enable gradients throughout the LR encoder and decoder.
        self.lr_model = lr_model.requires_grad_(True)
        self.train_mode = train_mode

        if train_mode == "hr_only":
            self.lr_model.decoder = None
            self.lr_model.segmentation_head = None

        self.predictor_type = predictor_type
        lr_channels = lr_model.encoder.out_channels[1:]

        if predictor_type == "projection":
            self.predictor = nn.ModuleList(
                [nn.Conv2d(l, h, 1) for l, h in zip(lr_channels, hr_channels)]
            )
        else:
            self.predictor = MultiscaleUNet(hr_channels, lr_channels)

    def forward(self, lr_image):
        """Predict HR features and direct LR segmentation logits.

        Args:
            lr_image: Batch of LR images in BCHW format.

        Returns:
            Tuple of normalized HR feature tensors and LR segmentation logits.
        """
        # Extract the shared pyramid once for both branches.
        lr_features = self.lr_model.encoder(lr_image)
        lr_logits = (
            self.lr_model.segmentation_head(self.lr_model.decoder(lr_features))
            if self.train_mode == "dual"
            else None
        )

        # Do not detach: both branches train the shared encoder.
        if self.predictor_type == "projection":
            hr_features = [p(f) for p, f in zip(self.predictor, lr_features[1:])]
        else:
            hr_features = self.predictor(lr_features[1:])
        return hr_features, lr_logits


def build_student(
    hr_model,
    initialize=None,
    predictor_type=None,
    device=None,
    architecture=None,
    train_mode=None,
):
    """Build a trainable FTW-style student and HR feature predictor.

    Args:
        hr_model: Frozen HR teacher.
        initialize: Whether to initialize from the LR checkpoint.
        predictor_type: Feature predictor architecture.
        device: Target device.
        architecture: Optional saved LR architecture configuration.

    Returns:
        Trainable dual-pathway student.
    """
    cfg = get_config()
    initialize = cfg.INIT_FROM_LR_CHECKPOINT if initialize is None else initialize
    predictor_type = cfg.PREDICTOR_TYPE if predictor_type is None else predictor_type
    device = cfg.DEVICE if device is None else device
    train_mode = cfg.TRAIN_MODE if train_mode is None else train_mode
    return utils.build_student(
        hr_model, initialize, predictor_type, device, architecture, train_mode,
        student_class=DualPathwayModel, lr_checkpoint=cfg.LR_CHECKPOINT, lr_backbone=cfg.LR_BACKBONE,
        lr_in_channels=cfg.LR_IN_CHANNELS, num_classes=cfg.NUM_CLASSES,
        lr_encoder_weights=cfg.LR_ENCODER_WEIGHTS,
    )


@torch.no_grad()
def fit_hr_normalizer(hr_model, loader, device=None):
    """Fit fixed teacher statistics on unaugmented training images.

    Args:
        hr_model: Frozen HR teacher.
        loader: Training dataloader.
        device: Device used for teacher feature extraction.

    Returns:
        FeatureNormalizer containing HR channel statistics.
    """
    cfg = get_config()
    device = cfg.DEVICE if device is None else device
    return utils.fit_hr_normalizer(hr_model, loader, device)


# Losses and segmentation metrics


class LogCoshDiceLoss(smp.losses.DiceLoss):
    """PRUE weighted log-cosh Dice with SMP multiclass Dice semantics."""

    def aggregate_loss(self, loss):
        cfg = get_config()
        return utils.weighted_log_cosh_dice(loss, cfg.SEG_CLASS_WEIGHTS)


@lru_cache(maxsize=1)
def _get_seg_loss():
    """Construct the loss only after configuration is available."""
    return LogCoshDiceLoss(
        mode="multiclass",
        from_logits=True,
        ignore_index=get_config().SEG_IGNORE_INDEX,
    )


def segmentation_loss(logits, mask):
    """Compute PRUE weighted log-cosh Dice over valid pixels.

    Args:
        logits: BCHW segmentation logits.
        mask: BHW integer class labels.

    Returns:
        Scalar loss, zero when all pixels are ignored.
    """
    return _get_seg_loss()(logits.float(), mask)


def amp_enabled(device):
    """Enable CUDA BF16 autocast only when the hardware supports it."""
    cfg = get_config()
    return utils.amp_enabled(device, use_amp=cfg.USE_AMP)


def joint_loss_weights(epoch, train_mode):
    """Keep feature supervision fixed and linearly introduce task supervision."""
    cfg = get_config()
    return utils.joint_loss_weights(
        epoch, train_mode, feature_loss_weight=cfg.FEATURE_LOSS_WEIGHT,
        lr_seg_loss_weight=cfg.LR_SEG_LOSS_WEIGHT, hr_seg_loss_weight=cfg.HR_SEG_LOSS_WEIGHT,
        feature_warmup_epochs=cfg.FEATURE_WARMUP_EPOCHS, seg_rampup_epochs=cfg.SEG_RAMPUP_EPOCHS,
    )


def compute_losses(student, teacher, normalizer, batch, device=None, *, weights=None):
    """Calculate the three training objectives and segmentation outputs.

    Args:
        student: Trainable dual-pathway model.
        teacher: Frozen HR segmentation model.
        normalizer: Fitted HR feature normalizer.
        batch: Paired LR and HR images and segmentation masks.
        device: Device for model computations.
        weights: Optional scheduled weights; disable HR decoding gradients
            during feature-only warm-up while retaining segmentation metrics.

    Returns:
        Tuple of named losses, per-level losses, LR logits, HR logits, and class labels.
    """
    cfg = get_config()
    device = cfg.DEVICE if device is None else device
    lr = batch["s2_image"].to(device)
    mask = mask_labels(batch["mask"].to(device))

    # Only the teacher target extraction is detached.
    with torch.no_grad():
        with torch.autocast(device_type=device.type, enabled=False):
            targets = teacher.encoder(batch["ps_image"].to(device).float())[1:]
            targets = normalizer.normalize(targets, "HR")

    # Both student pathways share the same trainable encoder.
    predicted, lr_logits = student(lr)
    feat, levels = feature_loss(predicted, targets)

    # Frozen decoder parameters still permit gradients to predicted features.
    # During feature-only warm-up, decode only for monitoring.
    optimize_hr = torch.is_grad_enabled() and (
        weights is None or weights["hr_seg"] > 0
    )
    with torch.set_grad_enabled(optimize_hr):
        hr_logits = decode_hr_features(
            normalizer.denormalize([p.float() for p in predicted]), teacher
        )
        hr_logits = resize_logits(hr_logits, mask.shape[-2:])
        hr_seg = segmentation_loss(hr_logits, mask)

    # Compare both predictions on the ground truth grid.
    losses = {"feature": feat, "hr_seg": hr_seg}
    if lr_logits is not None:
        lr_logits = resize_logits(lr_logits, mask.shape[-2:])
        losses["lr_seg"] = segmentation_loss(lr_logits, mask)
    return losses, levels, lr_logits, hr_logits, mask


# Training and validation
def run_epoch(
    student,
    teacher,
    normalizer,
    loader,
    optimizer=None,
    scaler=None,
    device=None,
    epoch=None,
    accumulation_steps=None,
):
    """Run one training or validation epoch.

    Args:
        student: Trainable dual-pathway model.
        teacher: Frozen HR segmentation model.
        normalizer: Fitted HR feature normalizer.
        loader: Dataloader for the current split.
        optimizer: Optimizer for training, or None for validation.
        scaler: Gradient scaler used during training.
        device: Device for model computations.
        epoch: Current epoch number, used for progress logging.
        accumulation_steps: Number of micro-batches per optimizer update.

    Returns:
        Dictionary of average losses, per-level losses and branch metrics.
    """
    cfg = get_config()
    device = cfg.DEVICE if device is None else device
    accumulation_steps = cfg.ACCUMULATION_STEPS if accumulation_steps is None else accumulation_steps
    return training.run_epoch(
        student, teacher, normalizer, loader, optimizer, scaler, device, epoch,
        accumulation_steps, epochs=cfg.EPOCHS, feature_loss_weight=cfg.FEATURE_LOSS_WEIGHT,
        lr_seg_loss_weight=cfg.LR_SEG_LOSS_WEIGHT, hr_seg_loss_weight=cfg.HR_SEG_LOSS_WEIGHT,
        amp_enabled=amp_enabled, joint_loss_weights=joint_loss_weights,
        compute_losses=compute_losses,
    )


# Inference and visualization
@torch.no_grad()
def predict(student, teacher, normalizer, lr_image, target_size=None, alpha=0.5):
    """Predict both masks and their probability ensemble from LR imagery.

    Args:
        student: Trained dual-pathway model.
        teacher: Frozen HR segmentation model.
        normalizer: Fitted HR feature normalizer.
        lr_image: Batch of LR images.
        target_size: Optional output height and width.
        alpha: Weight of HR probabilities in the ensemble.

    Returns:
        Dictionary of CPU class predictions and denormalized HR features.
    """
    return utils.predict(student, teacher, normalizer, lr_image, target_size, alpha)


def load_trained(checkpoint_path=None, device=None):
    """Restore the trained student, frozen teacher and HR normalizer.

    Args:
        checkpoint_path: Path to the student checkpoint.
        device: Device for model computations.

    Returns:
        Tuple of student, teacher and normalizer.
    """
    cfg = get_config()
    checkpoint_path = cfg.RESUME_CHECKPOINT if checkpoint_path is None else checkpoint_path
    device = cfg.DEVICE if device is None else device
    return training.load_trained(
        checkpoint_path, device, hr_checkpoint=cfg.HR_CHECKPOINT, build_student=build_student,
    )


# Training setup and checkpointing
def load_normalizer(teacher, train_loader, checkpoint=None):
    """Restore fixed HR statistics or calculate them on training data.

    Args:
        teacher: Frozen HR segmentation model.
        train_loader: Training dataloader.
        checkpoint: Optional loaded training checkpoint.

    Returns:
        Fitted HR feature normalizer.
    """
    cfg = get_config()
    return utils.load_normalizer(
        teacher, train_loader, checkpoint, normalizer_path=cfg.NORMALIZER_PATH,
        fit_hr_normalizer=fit_hr_normalizer,
    )


def _validate_resume_checkpoint(checkpoint):
    cfg = get_config()
    if checkpoint is not None and checkpoint.get("train_mode", "dual") != cfg.TRAIN_MODE:
        raise ValueError("Checkpoint train mode differs from TRAIN_MODE")


def setup_training(teacher, train_loader):
    """Initialize training components and optionally resume a checkpoint.

    Args:
        teacher: Frozen HR segmentation model.
        train_loader: Training dataloader.

    Returns:
        Tuple of student, normalizer, optimizer, scheduler, scaler, start epoch, best score, and history.
    """
    cfg = get_config()
    return training.setup_training(
        teacher, train_loader, resume_checkpoint=cfg.RESUME_CHECKPOINT, train_mode=cfg.TRAIN_MODE,
        initialize_from_lr=cfg.INIT_FROM_LR_CHECKPOINT, predictor_type=cfg.PREDICTOR_TYPE,
        learning_rate=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY, epochs=cfg.EPOCHS,
        output_dir=cfg.OUTPUT_DIR, build_student=build_student, load_normalizer=load_normalizer,
        validate_after_build=_validate_resume_checkpoint,
    )


def save_checkpoint(
    student,
    normalizer,
    optimizer,
    scheduler,
    scaler,
    epoch,
    best_score,
    history,
    improved,
):
    """Save training history and latest, best and periodic checkpoints.

    Args:
        student: Dual-pathway model.
        normalizer: Fitted HR feature normalizer.
        optimizer: Training optimizer.
        scheduler: Learning rate scheduler.
        scaler: Gradient scaler.
        epoch: Completed epoch number.
        best_score: Lowest finite total validation loss so far.
        history: Dictionary of epoch metrics.
        improved: Whether this epoch achieved a new best score.
    """
    cfg = get_config()
    return training.save_checkpoint(
        student, normalizer, optimizer, scheduler, scaler, epoch, best_score,
        history, improved, output_dir=cfg.OUTPUT_DIR, resume_checkpoint=cfg.RESUME_CHECKPOINT,
        predictor_metadata={},
        history_metadata={
            "feature_loss_weight": cfg.FEATURE_LOSS_WEIGHT,
            "feature_mse_masked": False,
            "hr_seg_loss_weight": cfg.HR_SEG_LOSS_WEIGHT,
            "lr_seg_loss_weight": cfg.LR_SEG_LOSS_WEIGHT,
            "feature_warmup_epochs": cfg.FEATURE_WARMUP_EPOCHS,
            "seg_rampup_epochs": cfg.SEG_RAMPUP_EPOCHS,
        },
    )


def print_epoch(epoch, train, val):
    """Print aligned loss and metric tables for all three branches."""
    cfg = get_config()
    return training.print_epoch(epoch, train, val, epochs=cfg.EPOCHS, ignore_index=cfg.SEG_IGNORE_INDEX)


@lru_cache(maxsize=1)
def _comparison_resources(
    checkpoint_path,
    lr_checkpoint,
    config_path,
    root,
    device,
):
    return visualization.comparison_resources(
        checkpoint_path, lr_checkpoint, config_path, root, device,
        load_trained=load_trained, load_model=load_model, load_data=load_data,
    )


@torch.no_grad()
def visualize_comparison(
    batch_number=0,
    mode="latest",
    checkpoint_path=None,
    lr_checkpoint="logs/best_checkpoints/prue_efnetb7_ccby_checkpoint.ckpt",
    config_path=None,
    root=None,
    device=None,
    alpha=0.5,
    rgb_bands=(0, 1, 2),
    mask_ignored=True,
    remove_padding=True,
    output_size=512,
    reload=False,
):
    """Compare model predictions and errors for an entire validation batch."""
    cfg = get_config()
    config_path = cfg.CONFIG_PATH if config_path is None else config_path
    root = cfg.DATA_ROOT if root is None else root
    device = cfg.DEVICE if device is None else device
    return visualization.visualize_comparison(
        batch_number, mode, checkpoint_path, lr_checkpoint, config_path, root, device, alpha,
        rgb_bands, mask_ignored, remove_padding, output_size, reload, output_dir=cfg.OUTPUT_DIR,
        ignore_index=cfg.SEG_IGNORE_INDEX, comparison_resources=_comparison_resources,
        predict=predict,
    )


def plot_history(
    output_dir=None,
    checkpoint_name="best.pt",
):
    """Plot training history up to the best saved checkpoint."""
    cfg = get_config()
    output_dir = cfg.OUTPUT_DIR if output_dir is None else output_dir
    return visualization.plot_history(
        output_dir, checkpoint_name, feature_label='Feature reconstruction MSE',
    )


def init_wandb(student, train_loader, optimizer):
    """Initialize optional epoch-level W&B tracking and resume by run ID."""
    cfg = get_config()
    if not cfg.USE_WANDB or cfg.WANDB_MODE == "disabled":
        return None
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "W&B tracking is enabled. Install wandb or set WANDB_MODE=disabled."
        ) from exc

    run_id, entity = training.wandb_resume_metadata(
        student, project=cfg.WANDB_PROJECT, configured_entity=cfg.WANDB_ENTITY
    )

    config = {
        "train_mode": student.train_mode,
        "predictor_type": student.predictor_type,
        "architecture": student.architecture,
        "teacher_checkpoint": cfg.HR_CHECKPOINT,
        "lr_checkpoint": cfg.LR_CHECKPOINT,
        "encoder_weights": cfg.LR_ENCODER_WEIGHTS,
        "dataset_config": cfg.CONFIG_PATH,
        "batch_size": train_loader.batch_size,
        "accumulation_steps": cfg.ACCUMULATION_STEPS,
        "effective_batch_size": train_loader.batch_size * cfg.ACCUMULATION_STEPS,
        "epochs": cfg.EPOCHS,
        "learning_rate": optimizer.param_groups[0].get("initial_lr", cfg.LEARNING_RATE),
        "weight_decay": optimizer.param_groups[0]["weight_decay"],
        "scheduler": "CosineAnnealingLR",
        "optimizer": "AdamW",
        "feature_loss_weight": cfg.FEATURE_LOSS_WEIGHT,
        "feature_mse_masked": False,
        "hr_seg_loss_weight": cfg.HR_SEG_LOSS_WEIGHT,
        "lr_seg_loss_weight": cfg.LR_SEG_LOSS_WEIGHT if student.train_mode == "dual" else 0.0,
        "feature_warmup_epochs": cfg.FEATURE_WARMUP_EPOCHS,
        "seg_rampup_epochs": cfg.SEG_RAMPUP_EPOCHS,
        "seg_class_weights": list(cfg.SEG_CLASS_WEIGHTS),
        "ignore_index": cfg.SEG_IGNORE_INDEX,
        "seed": cfg.SEED,
        "mixed_precision": "bf16" if amp_enabled(cfg.DEVICE) else "fp32",
        "hidden_channels": cfg.HIDDEN_CHANNELS,
        "num_res_blocks": cfg.NUM_RES_BLOCKS,
        "best_monitor": "val/total",
        "best_mode": "min",
        "object_metrics_every_val_epoch": True,
    }
    config["feature_objective"] = "deterministic_mse"

    return training.start_wandb_run(
        student, wandb, config, run_id, entity,
        project=cfg.WANDB_PROJECT, run_name=cfg.WANDB_RUN_NAME, mode=cfg.WANDB_MODE,
    )


def main(cfg=None):
    """Train using the supplied config; default lazily for notebook calls."""
    cfg = get_config() if cfg is None else cfg
    configure(cfg)
    return training.main(
        load_data=load_data, load_model=load_model, setup_training=setup_training,
        init_wandb=init_wandb, run_epoch=run_epoch, print_epoch=print_epoch,
        save_checkpoint=save_checkpoint, log_wandb_epoch=log_wandb_epoch,
        accumulation_steps=cfg.ACCUMULATION_STEPS, epochs=cfg.EPOCHS, hr_checkpoint=cfg.HR_CHECKPOINT,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the deterministic dual-pathway model.")
    parser.add_argument(
        "--config", type=str, default=None,
        help="Experiment YAML (default: configs/dual_pathway.yaml)",
    )
    args = parser.parse_args()
    cfg = load_experiment_config(__file__, config_path=args.config, flow=False)
    main(cfg)
