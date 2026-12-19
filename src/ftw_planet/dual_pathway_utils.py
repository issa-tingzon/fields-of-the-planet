"""Shared data, augmentation, model, normalization, loss and inference utilities.

Experiment-specific settings are passed in by the entry points.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder
from ftw_planet.datamodules import FTWPlanetDataModule
from tqdm.auto import tqdm
from torchvision.transforms import functional as TF, InterpolationMode, RandomResizedCrop
import inspect


def build_unet(backbone, in_channels, num_classes, encoder_weights=None):
    """Construct an FTW-style EfficientNet U-Net.

    Args:
        backbone: SMP encoder name.
        in_channels: Number of input bands.
        num_classes: Number of segmentation classes.
        encoder_weights: Optional encoder initialization.

    Returns:
        Segmentation model.
    """
    return smp.Unet(
        encoder_name=backbone,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
    )


@torch.no_grad()
def augment_batch(
    batch,
    p_flip=0.5,
    p_rotation=0.5,
    rotation_degrees=90.0,
    p_sharpness=0.5,
    sharpness_range=(0.0, 1.0),
    p_shuffle=0.5,
    preprocess_aug=False,
    divisor_range=(0.5, 1.5),
    resize_aug=False,
    crop_scale=(0.3, 0.9),
    crop_ratio=(0.75, 1.33),
    p_resize=0.5,
    per_band_gamma_aug=False,
    per_band_gamma_range=(0.8, 1.2),
    per_band_gamma_p=0.3,
    per_band_affine_aug=False,
    per_band_affine_a_range=(0.9, 1.1),
    per_band_affine_b_range=(-0.02, 0.02),
    per_band_affine_p=0.3,
    gaussian_blur_aug=False,
    gaussian_blur_sigma=(0.5, 1.5),
    gaussian_blur_p=0.3,
    gaussian_noise_aug=False,
    gaussian_noise_std=0.015,
    gaussian_noise_p=0.3,
    single_window_dropout_p=0.0,
    small_angle_rotation_aug=False,
    small_angle_rotation_degrees=30.0,
    small_angle_rotation_p=0.5,
    shear_aug=False,
    shear_degrees=5.0,
    shear_p=0.3,
    boundary_jitter_aug=False,
    boundary_jitter_max_px=2,
    boundary_jitter_p=0.5,
    ignore_index=3,
):
    """Apply FTP-inspired augmentations to paired HR/LR imagery.

    Spatial and temporal transformations are synchronized across
    PlanetScope, Sentinel-2, and the segmentation mask where applicable.
    Radiometric transformations are sampled independently per sensor.

    Images must already be scaled to their expected model input ranges.

    Args:
        batch: Dictionary containing ps_image, s2_image, and mask.
        ignore_index: Label assigned to invalid or padded mask pixels.

    Returns:
        Augmented batch with unchanged tensor shapes and metadata.
    """

    image_keys = [
        k for k in ("ps_image", "s2_image")
        if batch.get(k) is not None
    ]

    keys = image_keys + (
        ["mask"] if batch.get("mask") is not None else []
    )

    result = dict(batch)
    augmented = {k: [] for k in keys}
    batch_size = batch[image_keys[0]].shape[0]

    def uniform(bounds):
        return torch.empty(()).uniform_(*bounds).item()

    def chance(p):
        return torch.rand(()).item() < p

    def spatial_transform(sample, transform):
        """Apply shared geometry with modality-specific interpolation."""

        for key, x in sample.items():
            shape = x.shape
            dtype = x.dtype
            h, w = shape[-2:]

            is_mask = key == "mask"

            interpolation = (
                InterpolationMode.NEAREST
                if is_mask
                else InterpolationMode.BILINEAR
            )

            fill = ignore_index if is_mask else 0

            x = x.reshape(-1, h, w).float()
            x = transform(x, interpolation, fill)

            sample[key] = x.reshape(shape).to(dtype)

    for i in range(batch_size):

        sample = {k: batch[k][i] for k in keys}

        # Random divisor normalization
        if preprocess_aug:
            for key in image_keys:
                divisor = uniform(divisor_range)
                sample[key] = sample[key] / divisor

        # Random continuous rotation
        if chance(p_rotation):
            angle = uniform(
                (-rotation_degrees, rotation_degrees)
            )

            spatial_transform(
                sample,
                lambda x, interp, fill: TF.rotate(
                    x,
                    angle=angle,
                    interpolation=interp,
                    fill=fill,
                ),
            )

        # Horizontal and vertical flips
        if chance(p_flip):
            for key in keys:
                sample[key] = TF.hflip(sample[key])

        if chance(p_flip):
            for key in keys:
                sample[key] = TF.vflip(sample[key])

        # Random sharpness
        # Apply independently to each sensor.
        # Treat each spectral channel as a single-channel image.
        for key in image_keys:
            if chance(p_sharpness):
                x = sample[key]
                factor = uniform(sharpness_range)

                sample[key] = TF.adjust_sharpness(
                    x.unsqueeze(1),
                    sharpness_factor=factor,
                ).squeeze(1)

        # Additional small-angle rotation
        if small_angle_rotation_aug and chance(
            small_angle_rotation_p
        ):
            angle = uniform(
                (
                    -small_angle_rotation_degrees,
                    small_angle_rotation_degrees,
                )
            )

            spatial_transform(
                sample,
                lambda x, interp, fill: TF.affine(
                    x,
                    angle=angle,
                    translate=[0, 0],
                    scale=1.0,
                    shear=[0.0, 0.0],
                    interpolation=interp,
                    fill=fill,
                ),
            )

        # Random shear
        if shear_aug and chance(shear_p):
            shear = uniform((-shear_degrees, shear_degrees))

            spatial_transform(
                sample,
                lambda x, interp, fill: TF.affine(
                    x,
                    angle=0.0,
                    translate=[0, 0],
                    scale=1.0,
                    shear=[shear, 0.0],
                    interpolation=interp,
                    fill=fill,
                ),
            )

        # Sensor-specific radiometric transformations
        for key in image_keys:

            x = sample[key]
            dtype = x.dtype
            x = x.float()
            c = x.shape[0]

            # Per-band gamma
            if per_band_gamma_aug and chance(per_band_gamma_p):

                gamma = torch.empty(
                    c, 1, 1, device=x.device
                ).uniform_(*per_band_gamma_range)

                x = x.clamp(min=1e-6).pow(gamma)

            # Per-band affine
            if per_band_affine_aug and chance(per_band_affine_p):

                a = torch.empty(
                    c, 1, 1, device=x.device
                ).uniform_(*per_band_affine_a_range)

                b = torch.empty(
                    c, 1, 1, device=x.device
                ).uniform_(*per_band_affine_b_range)

                x = a * x + b

            # Gaussian blur
            if gaussian_blur_aug and chance(gaussian_blur_p):

                sigma = uniform(gaussian_blur_sigma)

                x = TF.gaussian_blur(
                    x,
                    kernel_size=[3, 3],
                    sigma=[sigma, sigma],
                )

            # Gaussian noise
            if gaussian_noise_aug and chance(gaussian_noise_p):

                x = x + torch.randn_like(x) * gaussian_noise_std

            sample[key] = x.to(dtype)

        # Random resized crop
        # Sample one crop and transfer its relative coordinates
        # to each modality.
        if resize_aug and chance(p_resize):

            ref = sample.get("mask")

            if ref is None:
                ref = sample[image_keys[0]]

            ref_h, ref_w = ref.shape[-2:]

            top, left, crop_h, crop_w = (
                RandomResizedCrop.get_params(
                    ref,
                    scale=crop_scale,
                    ratio=crop_ratio,
                )
            )

            y0 = top / ref_h
            x0 = left / ref_w
            y1 = (top + crop_h) / ref_h
            x1 = (left + crop_w) / ref_w

            for key, x in sample.items():

                shape = x.shape
                dtype = x.dtype
                h, w = shape[-2:]

                t = min(h - 1, round(y0 * h))
                l = min(w - 1, round(x0 * w))

                b = min(h, max(t + 1, round(y1 * h)))
                r = min(w, max(l + 1, round(x1 * w)))

                is_mask = key == "mask"

                interpolation = (
                    InterpolationMode.NEAREST
                    if is_mask
                    else InterpolationMode.BILINEAR
                )

                x = x.reshape(-1, h, w).float()

                x = TF.resized_crop(
                    x,
                    top=t,
                    left=l,
                    height=b - t,
                    width=r - l,
                    size=[h, w],
                    interpolation=interpolation,
                    antialias=not is_mask,
                )

                sample[key] = x.reshape(shape).to(dtype)

        # Synchronized temporal window swapping
        if chance(p_shuffle):

            for key in image_keys:

                x = sample[key]

                if x.shape[0] == 8:
                    sample[key] = torch.cat(
                        [x[4:], x[:4]], dim=0
                    )

        # Synchronized single-window dropout
        if chance(single_window_dropout_p):

            start = 0 if chance(0.5) else 4

            for key in image_keys:

                x = sample[key].clone()

                if x.shape[0] == 8:
                    x[start:start + 4] = 0

                sample[key] = x

        # Boundary jitter
        if (
            "mask" in sample
            and boundary_jitter_aug
            and chance(boundary_jitter_p)
        ):

            mask = sample["mask"]
            h, w = mask.shape[-2:]

            iters = torch.randint(
                0, boundary_jitter_max_px + 1, ()
            ).item()

            if iters > 0:

                boundary = (mask == 2).float()
                boundary = boundary.reshape(1, -1, h, w)

                for _ in range(iters):
                    boundary = F.max_pool2d(
                        boundary,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                    )

                boundary = boundary.reshape(mask.shape)

                mask = mask.clone()

                mask[
                    (boundary > 0.5)
                    & (mask != ignore_index)
                ] = 2

                sample["mask"] = mask

        for key in keys:
            augmented[key].append(sample[key])

    for key in keys:
        result[key] = torch.stack(augmented[key], dim=0)

    return result


class FeatureNormalizer:
    """Store and apply per-channel HR and LR feature statistics."""

    def __init__(self):
        """Initialize the module and its configuration."""
        self.hr_mean = None
        self.hr_std = None

        self.lr_mean = None
        self.lr_std = None

    @staticmethod
    def calculate_stats(feature_batches):
        """Calculate per-channel statistics using batch-wise Welford updates.

        Args:
            feature_batches: Iterable of feature pyramids.

        Returns:
            Lists of channel means and standard deviations.
        """

        means = None
        m2_values = None
        counts = None

        for features in feature_batches:
            if means is None:
                num_levels = len(features)
                means = [None] * num_levels
                m2_values = [None] * num_levels
                counts = [0] * num_levels

            for i, feature in enumerate(features):
                # Reduce on the feature's current device.
                x = feature.detach().float()

                # Per-channel batch statistics.
                batch_count = x.shape[0] * x.shape[2] * x.shape[3]
                batch_mean = x.mean(dim=(0, 2, 3)).double().cpu()

                batch_var = (
                    x.var(
                        dim=(0, 2, 3),
                        unbiased=False,
                    )
                    .double()
                    .cpu()
                )

                batch_m2 = batch_var * batch_count

                # Initialize running statistics.
                if counts[i] == 0:

                    means[i] = batch_mean
                    m2_values[i] = batch_m2
                    counts[i] = batch_count

                    continue

                # Merge batch statistics.
                old_count = counts[i]
                new_count = old_count + batch_count

                delta = batch_mean - means[i]
                means[i] += delta * batch_count / new_count

                m2_values[i] += (
                    batch_m2 + delta.square() * old_count * batch_count / new_count
                )

                counts[i] = new_count

        # Convert accumulated variance to standard deviation.
        stds = []

        for i in range(len(means)):
            variance = m2_values[i] / counts[i]
            std = variance.clamp(min=1e-8).sqrt()
            stds.append(std.float())
            means[i] = means[i].float()

        return means, stds

    def fit(
        self,
        hr_feature_batches,
        lr_feature_batches,
    ):
        """Fit separate normalization statistics for HR and LR features.

        Args:
            hr_feature_batches: Iterable of HR feature pyramids.
            lr_feature_batches: Iterable of LR feature pyramids.
        """

        self.hr_mean, self.hr_std = self.calculate_stats(hr_feature_batches)
        self.lr_mean, self.lr_std = self.calculate_stats(lr_feature_batches)

    def normalize(self, features, modality):
        """Standardize each feature level using its modality statistics.

        Args:
            features: List of feature tensors.
            modality: Feature modality, either HR or LR.

        Returns:
            List of normalized features.
        """

        if modality == "HR":
            means, stds = self.hr_mean, self.hr_std

        elif modality == "LR":
            means, stds = self.lr_mean, self.lr_std

        # Broadcast channel statistics across batch and spatial dimensions.
        return [
            (feature - mean.to(feature.device)[None, :, None, None])
            / std.to(feature.device)[None, :, None, None]
            for feature, mean, std in zip(features, means, stds)
        ]

    def denormalize(self, features):
        """Restore normalized HR features to their original scales.

        Args:
            features: List of feature tensors.

        Returns:
            List of denormalized HR features.
        """
        # Reverse the channel-wise standardization.
        return [
            feature * std.to(feature.device)[None, :, None, None]
            + mean.to(feature.device)[None, :, None, None]
            for feature, mean, std in zip(
                features,
                self.hr_mean,
                self.hr_std,
            )
        ]

    def state_dict(self):
        """Return the stored normalization statistics.

        Returns:
            Dictionary of HR and LR statistics.
        """

        return {
            "hr_mean": self.hr_mean,
            "hr_std": self.hr_std,
            "lr_mean": self.lr_mean,
            "lr_std": self.lr_std,
        }

    def load_state_dict(self, state):
        """Restore normalization statistics from a saved dictionary.

        Args:
            state: Saved normalization statistics.
        """

        self.hr_mean = state["hr_mean"]
        self.hr_std = state["hr_std"]

        self.lr_mean = state["lr_mean"]
        self.lr_std = state["lr_std"]


def decode_hr_features(generated_features, hr_model):
    """Decode HR features using the pretrained segmentation decoder.

    Args:
        generated_features: Denormalized generated HR feature pyramid.
        hr_model: Frozen HR segmentation model.

    Returns:
        Segmentation logits.
    """

    # Use the finest generated feature to infer the placeholder shape.
    reference = generated_features[0]

    batch_size = reference.shape[0]
    device = reference.device
    dtype = reference.dtype

    # Infer level-0 dimensions from level-1.
    height = reference.shape[-2] * 2
    width = reference.shape[-1] * 2

    # Infer level-0 channels from the encoder configuration.
    channels = hr_model.encoder.out_channels[0]

    placeholder = torch.zeros(
        batch_size,
        channels,
        height,
        width,
        device=device,
        dtype=dtype,
    )

    decoder_features = [placeholder] + generated_features

    decoder_output = hr_model.decoder(decoder_features)
    logits = hr_model.segmentation_head(decoder_output)

    return logits


def resize_logits(logits, size):
    """Align segmentation logits with the target grid.

    Args:
        logits: BCHW segmentation logits.
        size: Target height and width.

    Returns:
        Logits on the target grid.
    """
    return (
        F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
        if logits.shape[-2:] != size
        else logits
    )


def mask_labels(mask):
    """Convert singleton-channel or one-hot masks to class indices.

    Args:
        mask: Batch of segmentation masks.

    Returns:
        Integer class labels of shape BHW.
    """
    if mask.ndim == 4:
        mask = mask[:, 0] if mask.shape[1] == 1 else mask.argmax(dim=1)
    return mask.long()


def gradient_norm(loss, parameters):
    """Calculate the L2 gradient norm of a loss."""

    gradients = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )

    norms = [grad.detach().float().norm(2) for grad in gradients if grad is not None]

    return torch.stack(norms).norm(2).item() if norms else 0.0


def feature_loss(predictions, targets):
    """Compute unmasked MSE at each normalized HR feature level and average.

    Args:
        predictions: Predicted normalized HR feature pyramid.
        targets: Matching normalized teacher feature pyramid.

    Returns:
        Mean feature loss and individual level losses.
    """
    if not predictions or len(predictions) != len(targets):
        raise ValueError("Predicted and target feature pyramids must have matching levels")

    levels = []
    for pred, target in zip(predictions, targets):
        if pred.shape != target.shape:
            raise ValueError("Predicted and target feature shapes must match")
        levels.append(F.mse_loss(pred.float(), target.float()))
    return torch.stack(levels).mean(), levels


def load_model(checkpoint_path, device):
    """Load and freeze a segmentation model from a checkpoint.

    Args:
        checkpoint_path: Path to the model checkpoint.
        device: Device for model and tensor operations.

    Returns:
        model, hp: Frozen model and checkpoint metadata.
    """

    # Read the saved architecture and weights.
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    hp = ckpt["hyper_parameters"]
    model = build_unet(hp["backbone"], hp["in_channels"], hp["num_classes"])

    state_dict = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state_dict)

    model = model.to(device)
    model.eval()

    for param in model.parameters():
        param.requires_grad = False

    print(f"\nLoaded: {checkpoint_path}")
    print(f"Backbone: {hp['backbone']}")
    print(f"Input channels: {hp['in_channels']}")
    print(f"Classes: {hp['num_classes']}")

    return model, hp


def load_data(config_path, root, *, batch_size):
    """Build dataloaders and configure paired HR/LR augmentations."""

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]

    kwargs = {
        **data_cfg["init_args"],
        **data_cfg.get("dict_kwargs", {}),
        "root": root,
        "batch_size": batch_size,
    }

    # Extract settings supported by augment_batch.
    aug_params = inspect.signature(augment_batch).parameters

    aug_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key in aug_params and key != "batch"
    }

    # Map the configuration's temporal swapping option.
    aug_kwargs["p_shuffle"] = (
        0.5 if kwargs.get("swap_order", False) else 0.0
    )

    aug_kwargs["ignore_index"] = cfg["model"]["init_args"].get(
        "ignore_index", 3
    )

    # Prevent independent temporal swapping at the dataset level.
    # Temporal swapping is handled jointly by augment_batch.
    kwargs["swap_order"] = False

    datamodule = FTWPlanetDataModule(**kwargs)
    datamodule.setup("fit")

    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()

    # Store augmentation settings alongside the training dataloader.
    train_loader.augmentation_kwargs = aug_kwargs

    return train_loader, val_loader


def build_student(hr_model, initialize, predictor_type, device, architecture, train_mode, *, student_class, lr_checkpoint, lr_backbone, lr_in_channels, num_classes, lr_encoder_weights):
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
    # Use checkpoint metadata for pretrained initialization.
    if initialize:
        lr_model, hp = load_model(lr_checkpoint, device)
        architecture = dict(
            backbone=hp["backbone"],
            in_channels=hp["in_channels"],
            num_classes=hp["num_classes"],
        )
    else:
        restoring = architecture is not None
        architecture = architecture or dict(
            backbone=lr_backbone, in_channels=lr_in_channels, num_classes=num_classes
        )
        lr_model = build_unet(
            **architecture, encoder_weights=None if restoring else lr_encoder_weights
        )

    # Match the predictor outputs to the teacher channel counts.
    student = student_class(
        lr_model, hr_model.encoder.out_channels[1:], predictor_type, train_mode
    )
    student.architecture = architecture
    return student.to(device)


def fit_hr_normalizer(hr_model, loader, device):
    """Fit fixed teacher statistics on unaugmented training images.

    Args:
        hr_model: Frozen HR teacher.
        loader: Training dataloader.
        device: Device used for teacher feature extraction.

    Returns:
        FeatureNormalizer containing HR channel statistics.
    """
    hr_model.eval()

    def batches():
        """Yield teacher feature pyramids one batch at a time.

        Returns:
            Iterator of HR feature pyramids.
        """
        for batch in tqdm(loader, desc="HR feature statistics"):
            yield hr_model.encoder(batch["ps_image"].to(device))[1:]

    normalizer = FeatureNormalizer()
    normalizer.hr_mean, normalizer.hr_std = normalizer.calculate_stats(batches())
    return normalizer


def load_normalizer(teacher, train_loader, checkpoint, *, normalizer_path, fit_hr_normalizer):
    """Restore fixed HR statistics or calculate them on training data.

    Args:
        teacher: Frozen HR segmentation model.
        train_loader: Training dataloader.
        checkpoint: Optional loaded training checkpoint.

    Returns:
        Fitted HR feature normalizer.
    """
    normalizer = FeatureNormalizer()
    if checkpoint is not None:
        normalizer.load_state_dict(checkpoint["normalizer"])
    elif normalizer_path.exists():
        normalizer.load_state_dict(
            torch.load(normalizer_path, map_location="cpu", weights_only=True)
        )
    else:
        normalizer = fit_hr_normalizer(teacher, train_loader)
        torch.save(normalizer.state_dict(), normalizer_path)
    return normalizer


def amp_enabled(device, *, use_amp):
    """Enable CUDA BF16 autocast only when the hardware supports it."""
    return use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()


def joint_loss_weights(epoch, train_mode, *, feature_loss_weight, lr_seg_loss_weight, hr_seg_loss_weight, feature_warmup_epochs, seg_rampup_epochs):
    """Keep feature supervision fixed and linearly introduce task supervision."""
    epoch = 1 if epoch is None else epoch
    seg_weight = min(
        1.0,
        max(0.0, (epoch - feature_warmup_epochs) / max(1, seg_rampup_epochs)),
    )
    return {
        "feature": feature_loss_weight,
        "lr_seg": lr_seg_loss_weight * seg_weight if train_mode == "dual" else 0.0,
        "hr_seg": hr_seg_loss_weight * seg_weight,
    }


def weighted_log_cosh_dice(loss, class_weights):
    """Match PRUE's weighted mean, including its division by class count."""
    weights = loss.new_tensor(class_weights)
    loss = (loss * weights / weights.sum()).mean()
    return torch.log(torch.cosh(loss))


def initialize_multiscale_backbone(model, hr_channels, lr_channels, num_res_blocks):
    """Register common encoder/decoder layers after the variant's input projections."""
    n = model.num_levels
    widths = model.widths
    model.downsamples = nn.ModuleList(
        [
            nn.Conv2d(widths[i - 1], widths[i], 3, stride=2, padding=1)
            for i in range(1, n)
        ]
    )
    # A lightweight encoder accepts the entire LR feature pyramid.
    model.encoder_blocks = nn.ModuleList(
        [
            nn.Sequential(
                *[
                    layer
                    for _ in range(num_res_blocks)
                    for layer in (
                        nn.Conv2d(w, w, 3, padding=1),
                        nn.GroupNorm(8, w),
                        nn.SiLU(),
                    )
                ]
            )
            for w in widths
        ]
    )
    # SMP discards the first encoder entry (the raw input resolution).
    # Our finest actual feature is a skip, so prepend a metadata entry.
    model.decoder = UnetDecoder(
        encoder_channels=(widths[0], *widths),
        decoder_channels=tuple(reversed(widths[:-1])),
        n_blocks=n - 1,
    )
    model.decoder_conditions = nn.ModuleList(
        [nn.Conv2d(l, w, 1) for l, w in zip(lr_channels, widths)]
    )
    model.output_heads = nn.ModuleList(
        [nn.Conv2d(w, h, 3, padding=1) for w, h in zip(widths, hr_channels)]
    )


def predict(student, teacher, normalizer, lr_image, target_size, alpha, *, forward=None):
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
    student.eval()
    teacher.eval()
    device = next(student.parameters()).device
    lr_image = lr_image.to(device)
    features, lr_logits = (student(lr_image) if forward is None
                           else forward(student, lr_image, device))
    features = normalizer.denormalize([f.float() for f in features])
    hr_logits = decode_hr_features(features, teacher)
    size = target_size or hr_logits.shape[-2:]
    if lr_logits is None:
        return {
            "hr_prediction": resize_logits(hr_logits, size).argmax(1).cpu(),
            "hr_features": [f.cpu() for f in features],
        }
    lr_logits, hr_logits = resize_logits(lr_logits, size), resize_logits(
        hr_logits, size
    )
    probs = (1 - alpha) * lr_logits.softmax(1) + alpha * hr_logits.softmax(1)
    return {
        "lr_prediction": lr_logits.argmax(1).cpu(),
        "hr_prediction": hr_logits.argmax(1).cpu(),
        "ensemble_prediction": probs.argmax(1).cpu(),
        "hr_features": [f.cpu() for f in features],
    }