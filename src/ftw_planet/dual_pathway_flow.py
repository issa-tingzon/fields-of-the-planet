"""MOSS-inspired continuous endpoint flow for privileged HR feature learning.

Reference: Chenu et al., MOSS, arXiv:2612.24898, section 3.2 and appendix B.2.
MOSS itself uses discrete categorical replacement and CE; this adaptation
uses a continuous interpolated Gaussian-to-HR path and unmasked endpoint MSE.
Training uses a fixed feature loss plus a linear warm-up of both task losses.
"""
import math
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
        _cfg = load_experiment_config(__file__, flow=True)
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
    """Time-conditioned multiscale endpoint U-Net using the SMP decoder.

    LR features enter at their native scales in both pathways. Each decoder scale predicts the corresponding clean normalized HR feature.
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
        self.noise_projections = nn.ModuleList(
            [nn.Conv2d(h, w, 1) for h, w in zip(hr_channels, widths)]
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.FLOW_TIME_DIM, cfg.FLOW_TIME_DIM), nn.SiLU(),
            nn.Linear(cfg.FLOW_TIME_DIM, cfg.FLOW_TIME_DIM),
        )
        self.time_projections = nn.ModuleList(
            [nn.Linear(cfg.FLOW_TIME_DIM, w) for w in widths]
        )
        utils.initialize_multiscale_backbone(
            self, hr_channels, lr_channels, num_res_blocks
        )

    def forward(self, lr_features, x_t, t):
        """Predict clean normalized HR features at all scales, conditioned on kappa."""
        cfg = get_config()
        half = cfg.FLOW_TIME_DIM // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(
            half, device=t.device, dtype=torch.float32) / (half - 1))
        angles = 1000 * t.float()[:, None] * frequencies[None]
        time = self.time_mlp(torch.cat([angles.sin(), angles.cos()], dim=1))
        conditions = []
        for i, feature in enumerate(lr_features):
            condition = self.input_projections[i](feature)
            if condition.shape[-2:] != x_t[i].shape[-2:]:
                condition = F.interpolate(condition, size=x_t[i].shape[-2:],
                                          mode="bilinear", align_corners=False)
            conditions.append(condition + self.noise_projections[i](x_t[i])
                              + self.time_projections[i](time)[:, :, None, None])
        skips = []
        for i, (projection, block, feature) in enumerate(
            zip(self.input_projections, self.encoder_blocks, lr_features)
        ):
            condition = conditions[i]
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
        x = self.decoder.center(skips[-1]) + F.interpolate(self.decoder_conditions[i](lr_features[i]), size=skips[i].shape[-2:], mode="bilinear", align_corners=False) + self.time_projections[i](time)[:, :, None, None]
        predictions[i] = self.output_heads[i](x)

        # Run SMP decoder blocks individually to retain multiscale outputs.
        for j, block in enumerate(self.decoder.blocks):
            i = self.num_levels - 2 - j
            skip = skips[i]
            height, width = skip.shape[-2:]
            x = block(x, height, width, skip_connection=skip)
            x = x + F.interpolate(self.decoder_conditions[i](lr_features[i]), size=skips[i].shape[-2:], mode="bilinear", align_corners=False) + self.time_projections[i](time)[:, :, None, None]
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
            predictor_type: Feature predictor architecture, flow_endpoint_unet.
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

        self.hr_channels = tuple(hr_channels)
        self.predictor = MultiscaleUNet(hr_channels, lr_channels)

    def encode(self, lr_image):
        """Extract LR conditions and optional direct segmentation logits."""
        features = self.lr_model.encoder(lr_image)
        logits = (self.lr_model.segmentation_head(self.lr_model.decoder(features))
                  if self.train_mode == "dual" else None)
        return features[1:], logits

    def endpoint(self, conditions, x_t, kappa):
        """Predict the clean HR feature pyramid from a corrupted state."""
        return self.predictor(conditions, x_t, kappa)

    def sample(self, conditions, steps=None, generator=None):
        """Generate HR features via continuous endpoint-based integration.

        Only the LR pyramid and independent Gaussian noise are used. The
        update is Euler in kappa-space, with a quadratic time grid.
        """
        cfg = get_config()
        steps = cfg.FLOW_STEPS if steps is None else steps
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        x = [torch.randn((f.shape[0], c, *f.shape[-2:]), device=f.device,
                         dtype=torch.float32, generator=generator)
             for f, c in zip(conditions, self.hr_channels)]
        for i in range(steps):
            k = flow_kappa(i / steps)
            k_next = flow_kappa((i + 1) / steps)
            k_tensor = torch.full((x[0].shape[0],), k, device=x[0].device,
                                  dtype=torch.float32)
            clean = [f.float() for f in self.endpoint(conditions, x, k_tensor)]
            if cfg.DEBUG_FINITE:
                check_finite(f"sample endpoint step {i}", clean)
            # At the final step alpha=1, with no division near the endpoint.
            if i == steps - 1:
                x = clean
            else:
                alpha = flow_step_fraction(k, k_next)
                x = [torch.lerp(z, f, alpha) for z, f in zip(x, clean)]
            if cfg.DEBUG_FINITE:
                check_finite(f"sample state step {i}", x)
        return x

    def forward(self, lr_image, steps=None, generator=None):
        """Generate normalized HR features using LR imagery alone."""
        cfg = get_config()
        steps = cfg.FLOW_STEPS if steps is None else steps
        conditions, logits = self.encode(lr_image)
        return self.sample(conditions, steps, generator), logits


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


def flow_kappa(t):
    """Quadratic mixing schedule, following MOSS-FLOW (Table A8)."""
    cfg = get_config()
    return t ** cfg.FLOW_KAPPA_POWER


def flow_step_fraction(kappa, next_kappa):
    """Finite Euler fraction for the continuous endpoint parameterization."""
    return (next_kappa - kappa) / (1.0 - kappa)


def amp_enabled(device):
    """Enable CUDA BF16 autocast only when the hardware supports it."""
    cfg = get_config()
    return utils.amp_enabled(device, use_amp=cfg.USE_AMP)


def check_finite(name, tensors):
    """Fail at the first non-finite tensor instead of saving a bad checkpoint."""
    if isinstance(tensors, torch.Tensor):
        tensors = [tensors]
    for i, tensor in enumerate(tensors):
        if not torch.isfinite(tensor).all().item():
            raise FloatingPointError(f"Non-finite {name}, tensor/level {i}")


def joint_loss_weights(epoch, train_mode):
    """Keep feature supervision fixed and linearly introduce task supervision."""
    cfg = get_config()
    return utils.joint_loss_weights(
        epoch, train_mode, feature_loss_weight=cfg.FEATURE_LOSS_WEIGHT,
        lr_seg_loss_weight=cfg.LR_SEG_LOSS_WEIGHT, hr_seg_loss_weight=cfg.HR_SEG_LOSS_WEIGHT,
        feature_warmup_epochs=cfg.FEATURE_WARMUP_EPOCHS, seg_rampup_epochs=cfg.SEG_RAMPUP_EPOCHS,
    )


def flow_matching_loss(student, conditions, targets, generator=None):
    """Regress the clean HR endpoint on a continuous, quadratic noise path.

    Unlike MOSS's categorical CE, this uses MSE on normalized continuous
    teacher features, including padded pixels at each feature level.
    """
    cfg = get_config()
    if len(conditions) != len(targets) or any(
        c.shape[-2:] != f.shape[-2:] for c, f in zip(conditions, targets)
    ):
        raise ValueError("Endpoint flow requires aligned LR/HR pyramid grids")

    t = torch.rand(targets[0].shape[0], device=targets[0].device,
                   generator=generator, dtype=torch.float32)
    kappa = flow_kappa(t)
    k = kappa[:, None, None, None]
    noise = [torch.randn(f.shape, device=f.device, dtype=torch.float32,
                         generator=generator) for f in targets]
    x_t = [torch.lerp(z, f.float(), k) for z, f in zip(noise, targets)]
    endpoint = student.endpoint(conditions, x_t, kappa)
    if cfg.DEBUG_FINITE:
        check_finite("flow training endpoint", endpoint)
    feat, levels = feature_loss(endpoint, targets)
    return feat, endpoint, levels


def compute_losses(student, teacher, normalizer, batch, device=None,
                   generator=None, *, weights):
    """Learn clean endpoints; report HR metrics on independent LR-only samples."""
    cfg = get_config()
    device = cfg.DEVICE if device is None else device
    lr = batch["s2_image"].to(device)
    mask = mask_labels(batch["mask"].to(device))
    with torch.no_grad():
        with torch.autocast(device_type=device.type, enabled=False):
            targets = teacher.encoder(batch["ps_image"].to(device).float())[1:]
            targets = normalizer.normalize(targets, "HR")
    conditions, lr_logits = student.encode(lr)
    if cfg.DEBUG_FINITE:
        check_finite("LR input", lr)
        check_finite("HR targets", targets)
        check_finite("LR conditions", conditions)
        if lr_logits is not None:
            check_finite("LR logits", lr_logits)

    feat, _, levels = flow_matching_loss(
        student, conditions, targets, generator)

    steps = cfg.TRAIN_FLOW_STEPS if student.training else cfg.FLOW_STEPS
    # During warm-up, sample only for monitoring. Once the scheduled HR loss
    # is positive, propagate task gradients through the generated features
    # and frozen HR decoder back to the flow predictor and shared LR encoder.
    optimize_hr = student.training and weights["hr_seg"] > 0
    if optimize_hr:
        predicted = student.sample(conditions, steps=steps, generator=generator)
        hr_logits = decode_hr_features(normalizer.denormalize(predicted), teacher)
        hr_logits = resize_logits(hr_logits, mask.shape[-2:])
        hr_seg = segmentation_loss(hr_logits, mask)
    else:
        predictor_training = student.predictor.training
        student.predictor.eval()
        try:
            with torch.no_grad():
                predicted = student.sample(conditions, steps=steps, generator=generator)
                hr_logits = decode_hr_features(normalizer.denormalize(predicted), teacher)
                hr_logits = resize_logits(hr_logits, mask.shape[-2:])
                hr_seg = segmentation_loss(hr_logits, mask)
        finally:
            student.predictor.train(predictor_training)

    if cfg.DEBUG_FINITE:
        check_finite("generated HR features", predicted)
        check_finite("HR logits", hr_logits)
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
        compute_losses=compute_losses, flow=True, seed=cfg.SEED,
    )


# Inference and visualization
@torch.no_grad()
def predict(student, teacher, normalizer, lr_image, target_size=None, alpha=0.5, steps=None, seed=None):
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
    cfg = get_config()
    steps = cfg.FLOW_STEPS if steps is None else steps
    seed = cfg.SEED if seed is None else seed
    return utils.predict(
        student, teacher, normalizer, lr_image, target_size, alpha,
        forward=lambda model, image, device: model(
            image, steps=steps, generator=torch.Generator(device=device).manual_seed(seed)
        )
    )


def _validate_inference_checkpoint(checkpoint):
    cfg = get_config()
    if checkpoint.get("flow_parameterization") != cfg.FLOW_PARAMETERIZATION:
        raise ValueError("Expected an endpoint-flow checkpoint; old velocity weights are incompatible")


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
        validate_checkpoint=_validate_inference_checkpoint,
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
    if checkpoint is not None and checkpoint.get("flow_parameterization") != cfg.FLOW_PARAMETERIZATION:
        raise ValueError("Cannot automatically resume a velocity-flow checkpoint")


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
        validate_before_build=_validate_resume_checkpoint,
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
        predictor_metadata={
            "flow_steps": cfg.FLOW_STEPS,
            "train_flow_steps": cfg.TRAIN_FLOW_STEPS,
            "flow_parameterization": cfg.FLOW_PARAMETERIZATION,
            "flow_kappa_power": cfg.FLOW_KAPPA_POWER,
            "feature_warmup_epochs": cfg.FEATURE_WARMUP_EPOCHS,
            "seg_rampup_epochs": cfg.SEG_RAMPUP_EPOCHS,
            "feature_loss_scale": cfg.FEATURE_LOSS_WEIGHT,
            "feature_loss_weight": cfg.FEATURE_LOSS_WEIGHT,
            "feature_mse_masked": False,
            "lr_seg_loss_weight": cfg.LR_SEG_LOSS_WEIGHT,
            "hr_seg_loss_weight": cfg.HR_SEG_LOSS_WEIGHT,
        },
        history_metadata={},
    )


def print_epoch(epoch, train, val):
    """Print aligned loss and metric tables for all three branches."""
    cfg = get_config()
    return training.print_epoch(
        epoch, train, val, epochs=cfg.EPOCHS, ignore_index=cfg.SEG_IGNORE_INDEX, flow=True,
        train_flow_steps=cfg.TRAIN_FLOW_STEPS, flow_steps=cfg.FLOW_STEPS,
    )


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
        output_dir, checkpoint_name, feature_label='HR endpoint MSE', flow=True,
    )


def init_wandb(student, train_loader, optimizer):
    """Initialize optional epoch-level W&B tracking and resume by run ID."""
    cfg = get_config()
    if not cfg.USE_WANDB or cfg.WANDB_MODE == "disabled":
        return None
    import wandb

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
        "feature_loss_scale": cfg.FEATURE_LOSS_WEIGHT,
        "feature_loss_weight": cfg.FEATURE_LOSS_WEIGHT,
        "feature_mse_masked": False,
        "lr_seg_loss_weight": cfg.LR_SEG_LOSS_WEIGHT,
        "hr_seg_loss_weight": cfg.HR_SEG_LOSS_WEIGHT,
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
    config.update(
        feature_objective="conditional_continuous_endpoint_mse",
        flow_parameterization=cfg.FLOW_PARAMETERIZATION,
        flow_kappa_power=cfg.FLOW_KAPPA_POWER,
        flow_steps=cfg.FLOW_STEPS,
        flow_time_dim=cfg.FLOW_TIME_DIM,
        train_flow_steps=cfg.TRAIN_FLOW_STEPS,
        train_metric_flow_steps=cfg.TRAIN_FLOW_STEPS,
    )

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

    parser = argparse.ArgumentParser(description="Train the flow dual-pathway model.")
    parser.add_argument(
        "--config", type=str, default=None,
        help="Experiment YAML (default: configs/dual_pathway_flow.yaml)",
    )
    args = parser.parse_args()
    cfg = load_experiment_config(__file__, config_path=args.config, flow=True)
    main(cfg)
