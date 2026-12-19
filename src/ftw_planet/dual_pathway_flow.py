"""MOSS-inspired continuous endpoint flow for privileged HR feature learning.

Reference: Chenu et al., MOSS, arXiv:2612.24898, section 3.2 and appendix B.2.
MOSS itself uses discrete categorical replacement and CE; this adaptation
uses a continuous interpolated Gaussian-to-HR path and unmasked endpoint MSE.
Training uses a fixed feature loss plus a linear warm-up of both task losses.
"""
from torchvision import transforms
import yaml
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm.auto import tqdm

import segmentation_models_pytorch as smp
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder
from ftw_planet.datamodules import FTWPlanetDataModule
from ftw_planet.eval import EvaluationAccumulator

import torch
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

# Dataset configuration and pretrained checkpoints.
CONFIG_PATH = "configs/ftw_fusion_efnet3_512_prueplus.yaml"
DATA_ROOT = "data"

HR_CHECKPOINT = "logs/best_checkpoints/ftp-b3.ckpt"
LR_CHECKPOINT = None

# Keep experiment outputs together for automatic resumption.
TRAIN_MODE = "dual"  # "dual" or "hr_only"
VERSION = "v1"  # Fresh run for the unmasked MSE comparison.
PREDICTOR_TYPE = "flow_unet"
FLOW_PARAMETERIZATION = "continuous_endpoint_v1"
TRAIN_FLOW_STEPS = 1  # HR task supervision after the feature-only warm-up.
FLOW_STEPS = 3  # Validation and inference; try 1, 3, 10, 20
FLOW_KAPPA_POWER = 2.0
FLOW_TIME_DIM = 128
OUTPUT_DIR = Path(
    f"outputs/{TRAIN_MODE}_pathway_{PREDICTOR_TYPE}_{VERSION}" 
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESUME_CHECKPOINT = OUTPUT_DIR / "latest.pt"
NORMALIZER_PATH = OUTPUT_DIR / "feature_normalizer.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 7

# Predictor
HIDDEN_CHANNELS = 32
NUM_RES_BLOCKS = 2

# Training
EPOCHS = 100
BATCH_SIZE = 4  # Physical batch size (training and validation).
ACCUMULATION_STEPS = 8  # Effective batch size = BATCH_SIZE * ACCUMULATION_STEPS.
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01

# Prefer BF16; use FP32 when BF16 is unavailable (never silently use FP16).
USE_AMP = True

# Three-term objective: feature MSE + LR segmentation + HR segmentation.
FEATURE_LOSS_WEIGHT = 0.05
LR_SEG_LOSS_WEIGHT = 1.0
HR_SEG_LOSS_WEIGHT = 1.0

# Epochs 1–5: feature reconstruction only.
# Epochs 6 onward: all three loss weights remain fixed.
FEATURE_WARMUP_EPOCHS = 0
SEG_RAMPUP_EPOCHS = 0
DEBUG_FINITE = False  # Extra intermediate checks; loss/gradient checks always on.

# Configure the LR student independently of the frozen HR teacher.
INIT_FROM_LR_CHECKPOINT = LR_CHECKPOINT is not None
LR_BACKBONE = "efficientnet-b7"
LR_IN_CHANNELS = 8
NUM_CLASSES = 3
LR_ENCODER_WEIGHTS = "imagenet"
SEG_IGNORE_INDEX = 3
SEG_CLASS_WEIGHTS = (0.05, 0.20, 0.75)

# Weights & Biases (set WANDB_MODE=offline or disabled as needed).
USE_WANDB = True
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "ftw-planet-dual-pathways")
WANDB_ENTITY = os.getenv("WANDB_ENTITY") or None
WANDB_MODE = os.getenv("WANDB_MODE", "online")
WANDB_RUN_NAME = os.getenv("WANDB_NAME", OUTPUT_DIR.name)

torch.manual_seed(SEED)
np.random.seed(SEED)

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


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


def load_model(checkpoint_path, device=DEVICE):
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


def load_data(config_path=CONFIG_PATH, root=DATA_ROOT):
    """Build training and validation dataloaders from a YAML configuration.

    Args:
        config_path: Path to the YAML configuration.
        root: Dataset root directory.

    Returns:
        Training and validation dataloaders.
    """

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    kwargs = {
        **data_cfg["init_args"],
        **data_cfg.get("dict_kwargs", {}),
        "root": root,
        "batch_size": BATCH_SIZE,
    }

    datamodule = FTWPlanetDataModule(**kwargs)
    datamodule.setup("fit")

    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()

    return train_loader, val_loader


import torch
import torch.nn.functional as F

from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from torchvision.transforms import RandomResizedCrop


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


# Feature normalization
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


# Multiscale feature prediction
class MultiscaleUNet(nn.Module):
    """Time-conditioned multiscale endpoint U-Net using the SMP decoder.

    LR features enter at their native scales in both pathways. Each decoder scale predicts the corresponding clean normalized HR feature.
    """

    def __init__(
        self,
        hr_channels,
        lr_channels,
        hidden_channels=HIDDEN_CHANNELS,
        num_res_blocks=NUM_RES_BLOCKS,
    ):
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
            nn.Linear(FLOW_TIME_DIM, FLOW_TIME_DIM), nn.SiLU(),
            nn.Linear(FLOW_TIME_DIM, FLOW_TIME_DIM),
        )
        self.time_projections = nn.ModuleList(
            [nn.Linear(FLOW_TIME_DIM, w) for w in widths]
        )
        self.downsamples = nn.ModuleList(
            [
                nn.Conv2d(widths[i - 1], widths[i], 3, stride=2, padding=1)
                for i in range(1, n)
            ]
        )
        # A lightweight encoder accepts the entire LR feature pyramid.
        self.encoder_blocks = nn.ModuleList(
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
        self.decoder = UnetDecoder(
            encoder_channels=(widths[0], *widths),
            decoder_channels=tuple(reversed(widths[:-1])),
            n_blocks=n - 1,
        )
        self.decoder_conditions = nn.ModuleList(
            [nn.Conv2d(l, w, 1) for l, w in zip(lr_channels, widths)]
        )
        self.output_heads = nn.ModuleList(
            [nn.Conv2d(w, h, 3, padding=1) for w, h in zip(widths, hr_channels)]
        )

    def forward(self, lr_features, x_t, t):
        """Predict clean normalized HR features at all scales, conditioned on kappa."""
        half = FLOW_TIME_DIM // 2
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


# Dual-pathway student
class DualPathwayModel(nn.Module):
    """Share a trainable LR encoder between two segmentation pathways."""

    def __init__(
        self,
        lr_model,
        hr_channels,
        predictor_type=PREDICTOR_TYPE,
        train_mode=TRAIN_MODE,
    ):
        """Initialize the shared student and feature predictor.

        Args:
            lr_model: LR segmentation U-Net.
            hr_channels: Channel counts of the teacher feature pyramid.
            predictor_type: Feature predictor architecture, flow_endpoint_unet.
        """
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

    def sample(self, conditions, steps=FLOW_STEPS, generator=None):
        """Generate HR features via continuous endpoint-based integration.

        Only the LR pyramid and independent Gaussian noise are used. The
        update is Euler in kappa-space, with a quadratic time grid.
        """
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
            if DEBUG_FINITE:
                check_finite(f"sample endpoint step {i}", clean)
            # At the final step alpha=1, with no division near the endpoint.
            if i == steps - 1:
                x = clean
            else:
                alpha = flow_step_fraction(k, k_next)
                x = [torch.lerp(z, f, alpha) for z, f in zip(x, clean)]
            if DEBUG_FINITE:
                check_finite(f"sample state step {i}", x)
        return x

    def forward(self, lr_image, steps=FLOW_STEPS, generator=None):
        """Generate normalized HR features using LR imagery alone."""
        conditions, logits = self.encode(lr_image)
        return self.sample(conditions, steps, generator), logits


def build_student(
    hr_model,
    initialize=INIT_FROM_LR_CHECKPOINT,
    predictor_type=PREDICTOR_TYPE,
    device=DEVICE,
    architecture=None,
    train_mode=TRAIN_MODE,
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
    # Use checkpoint metadata for pretrained initialization.
    if initialize:
        lr_model, hp = load_model(LR_CHECKPOINT, device)
        architecture = dict(
            backbone=hp["backbone"],
            in_channels=hp["in_channels"],
            num_classes=hp["num_classes"],
        )
    else:
        restoring = architecture is not None
        architecture = architecture or dict(
            backbone=LR_BACKBONE, in_channels=LR_IN_CHANNELS, num_classes=NUM_CLASSES
        )
        lr_model = build_unet(
            **architecture, encoder_weights=None if restoring else LR_ENCODER_WEIGHTS
        )

    # Match the predictor outputs to the teacher channel counts.
    student = DualPathwayModel(
        lr_model, hr_model.encoder.out_channels[1:], predictor_type, train_mode
    )
    student.architecture = architecture
    return student.to(device)


@torch.no_grad()
def fit_hr_normalizer(hr_model, loader, device=DEVICE):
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


# Losses and segmentation metrics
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


class LogCoshDiceLoss(smp.losses.DiceLoss):
    """PRUE weighted log-cosh Dice with SMP multiclass Dice semantics."""

    def aggregate_loss(self, loss):
        # Match PRUE's weighted mean, including its division by class count.
        weights = loss.new_tensor(SEG_CLASS_WEIGHTS)
        loss = (loss * weights / weights.sum()).mean()
        return torch.log(torch.cosh(loss))


SEG_LOSS = LogCoshDiceLoss(
    mode="multiclass",
    from_logits=True,
    ignore_index=SEG_IGNORE_INDEX,
)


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


def segmentation_loss(logits, mask):
    """Compute PRUE weighted log-cosh Dice over valid pixels.

    Args:
        logits: BCHW segmentation logits.
        mask: BHW integer class labels.

    Returns:
        Scalar loss, zero when all pixels are ignored.
    """
    return SEG_LOSS(logits.float(), mask)


def flow_kappa(t):
    """Quadratic mixing schedule, following MOSS-FLOW (Table A8)."""
    return t ** FLOW_KAPPA_POWER


def flow_step_fraction(kappa, next_kappa):
    """Finite Euler fraction for the continuous endpoint parameterization."""
    return (next_kappa - kappa) / (1.0 - kappa)


def amp_enabled(device):
    """Enable CUDA BF16 autocast only when the hardware supports it."""
    return USE_AMP and device.type == "cuda" and torch.cuda.is_bf16_supported()


def check_finite(name, tensors):
    """Fail at the first non-finite tensor instead of saving a bad checkpoint."""
    if isinstance(tensors, torch.Tensor):
        tensors = [tensors]
    for i, tensor in enumerate(tensors):
        if not torch.isfinite(tensor).all().item():
            raise FloatingPointError(f"Non-finite {name}, tensor/level {i}")


def joint_loss_weights(epoch, train_mode):
    """Keep feature supervision fixed and linearly introduce task supervision."""
    epoch = 1 if epoch is None else epoch
    seg_weight = min(
        1.0,
        max(0.0, (epoch - FEATURE_WARMUP_EPOCHS) / max(1, SEG_RAMPUP_EPOCHS)),
    )
    return {
        "feature": FEATURE_LOSS_WEIGHT,
        "lr_seg": LR_SEG_LOSS_WEIGHT * seg_weight if train_mode == "dual" else 0.0,
        "hr_seg": HR_SEG_LOSS_WEIGHT * seg_weight,
    }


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


def flow_matching_loss(student, conditions, targets, generator=None):
    """Regress the clean HR endpoint on a continuous, quadratic noise path.

    Unlike MOSS's categorical CE, this uses MSE on normalized continuous
    teacher features, including padded pixels at each feature level.
    """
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
    if DEBUG_FINITE:
        check_finite("flow training endpoint", endpoint)
    feat, levels = feature_loss(endpoint, targets)
    return feat, endpoint, levels


def compute_losses(student, teacher, normalizer, batch, device=DEVICE,
                   generator=None, *, weights):
    """Learn clean endpoints; report HR metrics on independent LR-only samples."""
    lr = batch["s2_image"].to(device)
    mask = mask_labels(batch["mask"].to(device))
    with torch.no_grad():
        with torch.autocast(device_type=device.type, enabled=False):
            targets = teacher.encoder(batch["ps_image"].to(device).float())[1:]
            targets = normalizer.normalize(targets, "HR")
    conditions, lr_logits = student.encode(lr)
    if DEBUG_FINITE:
        check_finite("LR input", lr)
        check_finite("HR targets", targets)
        check_finite("LR conditions", conditions)
        if lr_logits is not None:
            check_finite("LR logits", lr_logits)

    feat, _, levels = flow_matching_loss(
        student, conditions, targets, generator)

    steps = TRAIN_FLOW_STEPS if student.training else FLOW_STEPS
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

    if DEBUG_FINITE:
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
    device=DEVICE,
    epoch=None,
    accumulation_steps=ACCUMULATION_STEPS,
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
    # An optimizer is supplied only during training.
    training = optimizer is not None
    if not isinstance(accumulation_steps, int) or accumulation_steps < 1:
        raise ValueError("accumulation_steps must be a positive integer")
    accumulated_samples = 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    student.train(training)
    teacher.eval()
    amp = amp_enabled(device)
    weights = joint_loss_weights(epoch, student.train_mode)
    sums, level_sums, count = {}, None, 0
    # Run connected-component object scoring on every validation epoch.
    evaluate_objects = not training
    branches = ("lr", "hr", "ensemble") if student.train_mode == "dual" else ("hr",)
    metrics = {
        branch: EvaluationAccumulator(
            device, objects=evaluate_objects, watershed=False,
            polygons=False, per_class=True,
        )
        for branch in branches
    }
    phase = "Train" if training else "Validation"
    desc = f"Epoch {epoch}/{EPOCHS} | {phase}" if epoch is not None else phase
    pbar = tqdm(loader, desc=desc, dynamic_ncols=True, leave=False)
    generator = None if training else torch.Generator(device=device).manual_seed(SEED)
    for batch_idx, batch in enumerate(pbar):
        if training:
            batch = augment_batch(batch)
        # Disable gradient tracking for validation.
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                losses, levels, lr_logits, hr_logits, mask = compute_losses(
                    student, teacher, normalizer, batch, device,
                    generator=generator, weights=weights,
                )

            # A fixed monitoring score keeps best.pt comparable across epochs.
            # The actual optimization objective has scheduled weights instead.
            total = (
                FEATURE_LOSS_WEIGHT * losses["feature"].detach()
                + HR_SEG_LOSS_WEIGHT * losses["hr_seg"].detach()
                + LR_SEG_LOSS_WEIGHT * losses.get(
                    "lr_seg", losses["feature"].new_zeros(())
                ).detach()
            )
            objective = sum(weights[key] * value for key, value in losses.items()
                            if weights[key] > 0)
            phase_label = f"{phase} epoch {epoch}, batch {batch_idx}"
            loss_names = [*losses, "objective", "total"]
            loss_values = torch.stack([value.detach() for value in losses.values()]
                                      + [objective.detach(), total])
            finite = torch.isfinite(loss_values)
            if not finite.all().item():
                bad = [name for name, ok in zip(loss_names, finite.cpu().tolist()) if not ok]
                raise FloatingPointError(f"{phase_label}: non-finite {bad}")
            if training:
                # Weight micro-batch means by sample count, then normalize
                # once per update (including a short final accumulation group).
                b = mask.shape[0]
                scaler.scale(objective * b).backward()
                accumulated_samples += b
                if ((batch_idx + 1) % accumulation_steps == 0
                        or batch_idx + 1 == len(loader)):
                    scaler.unscale_(optimizer)
                    for param in student.parameters():
                        if param.grad is not None:
                            param.grad.div_(accumulated_samples)
                    nn.utils.clip_grad_norm_(
                        student.parameters(), 1.0, error_if_nonfinite=True
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    accumulated_samples = 0
        # Aggregate metrics without retaining the computation graph.
        with torch.no_grad():
            # Reuse the noise-only predictions already computed for the losses.
            b = mask.shape[0]
            count += b
            for key, value in {"total": total, "objective": objective, **losses}.items():
                sums[key] = sums.get(key, 0.0) + b * value.item()
            values = np.array([v.item() for v in levels]) * b
            level_sums = values if level_sums is None else level_sums + values
            probabilities = {"hr": hr_logits.float().softmax(1)}
            if lr_logits is not None:
                probabilities["lr"] = lr_logits.float().softmax(1)
                probabilities["ensemble"] = (
                    probabilities["lr"] + probabilities["hr"]
                ) / 2
            for k, probs in probabilities.items():
                metrics[k].update(probs.argmax(1), mask)
            pbar.set_postfix({
                "total": f"{sums['total']/count:.6f}",
                "feat": f"{sums['feature']/count:.6f}",
                "hr_seg": f"{sums['hr_seg']/count:.6f}",
                **(
                    {"lr_seg": f"{sums['lr_seg']/count:.6f}"}
                    if "lr_seg" in sums else {}
                ),
            })
    return {
        **{k: v / count for k, v in sums.items()},
        "levels": (level_sums / count).tolist(),
        "loss_weights": weights,
        **{k: metric.compute_training() for k, metric in metrics.items()},
    }


# Inference and visualization
@torch.no_grad()
def predict(student, teacher, normalizer, lr_image, target_size=None, alpha=0.5, steps=FLOW_STEPS, seed=SEED):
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
    features, lr_logits = student(lr_image, steps=steps, generator=torch.Generator(device=device).manual_seed(seed))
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


def plot_predictions(batch, result, image_index=0):
    """Display ground truth and the three inference strategies.

    Args:
        batch: Batch containing ground truth masks.
        result: Dictionary returned by predict.
        image_index: Sample index within the batch.

    Returns:
        Matplotlib figure.
    """
    panels = [(mask_labels(batch["mask"])[image_index].cpu(), "Ground truth")]
    for key, title in (
        ("lr_prediction", "LR branch"),
        ("hr_prediction", "HR branch"),
        ("ensemble_prediction", "Ensemble"),
    ):
        if key in result:
            panels.append((result[key][image_index], title))
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    for ax, (image, title) in zip(axes, panels):
        ax.imshow(image, vmin=0, vmax=3, cmap="tab10")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    return fig


def load_trained(checkpoint_path=RESUME_CHECKPOINT, device=DEVICE):
    """Restore the trained student, frozen teacher and HR normalizer.

    Args:
        checkpoint_path: Path to the student checkpoint.
        device: Device for model computations.

    Returns:
        Tuple of student, teacher and normalizer.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if ckpt.get("flow_parameterization") != FLOW_PARAMETERIZATION:
        raise ValueError("Expected an endpoint-flow checkpoint; old velocity weights are incompatible")
    teacher, _ = load_model(HR_CHECKPOINT, device)
    student = build_student(
        teacher,
        False,
        ckpt["predictor_type"],
        device,
        architecture=ckpt.get("architecture"),
        train_mode=ckpt.get("train_mode", "dual"),
    )
    student.load_state_dict(ckpt["student"])
    normalizer = FeatureNormalizer()
    normalizer.load_state_dict(ckpt["normalizer"])
    student.eval()
    return student, teacher, normalizer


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
    normalizer = FeatureNormalizer()
    if checkpoint is not None:
        normalizer.load_state_dict(checkpoint["normalizer"])
    elif NORMALIZER_PATH.exists():
        normalizer.load_state_dict(
            torch.load(NORMALIZER_PATH, map_location="cpu", weights_only=True)
        )
    else:
        normalizer = fit_hr_normalizer(teacher, train_loader)
        torch.save(normalizer.state_dict(), NORMALIZER_PATH)
    return normalizer


def setup_training(teacher, train_loader):
    """Initialize training components and optionally resume a checkpoint.

    Args:
        teacher: Frozen HR segmentation model.
        train_loader: Training dataloader.

    Returns:
        Tuple of student, normalizer, optimizer, scheduler, scaler, start epoch, best score, and history.
    """
    # Resume automatically when a previous checkpoint exists.
    checkpoint = None
    if RESUME_CHECKPOINT.exists():
        checkpoint = torch.load(
            RESUME_CHECKPOINT, map_location="cpu", weights_only=True
        )
    if checkpoint is not None and checkpoint.get("flow_parameterization") != FLOW_PARAMETERIZATION:
        raise ValueError("Cannot automatically resume a velocity-flow checkpoint")
    student = build_student(
        teacher,
        train_mode=TRAIN_MODE,
        initialize=INIT_FROM_LR_CHECKPOINT if checkpoint is None else False,
        predictor_type=(
            PREDICTOR_TYPE if checkpoint is None else checkpoint["predictor_type"]
        ),
        architecture=None if checkpoint is None else checkpoint.get("architecture"),
    )
    # Optimize student parameters only; the teacher stays frozen.
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, amsgrad=True
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    # BF16 has FP32-like dynamic range and does not require loss scaling.
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    normalizer = load_normalizer(teacher, train_loader, checkpoint)
    start_epoch, best_score, history = 0, float("inf"), {}

    # Keep tracking metadata outside the model state_dict for compatibility.
    student.wandb_run_id = None
    student.wandb_run_project = None
    student.wandb_run_entity = None
    student.legacy_best_pending = False
    student.best_pixel_iou = float("-inf")

    # Restore optimizer and scheduler state for a continuous training run.
    if checkpoint is not None:
        student.load_state_dict(checkpoint["student"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"]
        history = checkpoint["history"]
        student.best_pixel_iou = checkpoint.get("best_pixel_iou", float("-inf"))
        student.wandb_run_id = checkpoint.get("wandb_run_id")
        student.wandb_run_project = checkpoint.get("wandb_run_project")
        student.wandb_run_entity = checkpoint.get("wandb_run_entity")
        if checkpoint.get("best_monitor") == "val/total":
            best_score = checkpoint["best_val_loss"]
            student.legacy_best_pending = checkpoint.get("legacy_best_pending", False)
        else:
            # Old checkpoints stored maximum IoU. Never compare IoU with a loss.
            # Preserve the old best until a new finite validation loss is saved.
            student.legacy_best_pending = (OUTPUT_DIR / "best.pt").exists()
            print("Legacy IoU monitor: selecting minimum validation loss from this resumed run.")


    return (
        student,
        normalizer,
        optimizer,
        scheduler,
        scaler,
        start_epoch,
        best_score,
        history,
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
    # Archive an IoU-selected best only when replacing it with a new loss-selected best.
    if improved and getattr(student, "legacy_best_pending", False):
        old_best = OUTPUT_DIR / "best.pt"
        if old_best.exists():
            archive = OUTPUT_DIR / "best_iou.pt"
            index = 1
            while archive.exists():
                archive = OUTPUT_DIR / f"best_iou_{index}.pt"
                index += 1
            old_best.rename(archive)
            print(f"Archived previous IoU-selected checkpoint: {archive}")
        student.legacy_best_pending = False

    # Independently select the best validation pixel IoU.
    branch = "ensemble" if student.train_mode == "dual" else "hr"
    pixel_iou = history[epoch]["val"][branch]["pixel_iou"]
    iou_improved = np.isfinite(pixel_iou) and pixel_iou > student.best_pixel_iou
    if iou_improved:
        student.best_pixel_iou = float(pixel_iou)

    # Store everything needed to resume training or run inference.
    state = {
        "student": student.state_dict(),
        "architecture": student.architecture,
        "predictor_type": student.predictor_type,
        "flow_steps": FLOW_STEPS,
        "train_flow_steps": TRAIN_FLOW_STEPS,
        "flow_parameterization": FLOW_PARAMETERIZATION,
        "flow_kappa_power": FLOW_KAPPA_POWER,
        "feature_warmup_epochs": FEATURE_WARMUP_EPOCHS,
        "seg_rampup_epochs": SEG_RAMPUP_EPOCHS,
        "feature_loss_scale": FEATURE_LOSS_WEIGHT,
        "feature_loss_weight": FEATURE_LOSS_WEIGHT,
        "feature_mse_masked": False,
        "lr_seg_loss_weight": LR_SEG_LOSS_WEIGHT,
        "hr_seg_loss_weight": HR_SEG_LOSS_WEIGHT,
        "train_mode": student.train_mode,
        "normalizer": normalizer.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best": best_score,
        "best_val_loss": best_score,
        "best_pixel_iou": student.best_pixel_iou,
        "best_monitor": "val/total",
        "best_mode": "min",
        "legacy_best_pending": getattr(student, "legacy_best_pending", False),
        "wandb_run_id": getattr(student, "wandb_run_id", None),
        "wandb_run_project": getattr(student, "wandb_run_project", None),
        "wandb_run_entity": getattr(student, "wandb_run_entity", None),
        "history": history,
        "loss_weights": history[epoch]["train"]["loss_weights"],
    }
    # Save history every epoch and retain the best validation checkpoint.
    np.save(OUTPUT_DIR / "history.npy", history, allow_pickle=True)
    if improved:
        torch.save(state, OUTPUT_DIR / "best.pt")
    if iou_improved:
        torch.save(state, OUTPUT_DIR / "best_pixel_iou.pt")
    torch.save(state, RESUME_CHECKPOINT)
    if epoch % 5 == 0:
        torch.save(state, OUTPUT_DIR / f"checkpoint_epoch_{epoch}.pt")


def print_epoch(epoch, train, val):
    """Print aligned loss and metric tables for all three branches."""

    def table(title, headers, rows, decimals=4):
        label_width = 25
        col_width = 12
        width = label_width + col_width * len(headers)
        print(f"\n{title}")
        print(
            f"{'Metric':<{label_width}}" + "".join(f"{h:>{col_width}}" for h in headers)
        )
        print("-" * width)
        for label, values in rows:
            cells = ["--" if v is None else f"{v:.{decimals}f}" for v in values]
            print(
                f"{label:<{label_width}}"
                + "".join(f"{cell:>{col_width}}" for cell in cells)
            )

    print(f"\nTrain metrics: {TRAIN_FLOW_STEPS}-step LR-only samples; "
          f"validation: {FLOW_STEPS}-step LR-only samples.")
    print("Optimization weights:", train["loss_weights"])
    print("HR segmentation is monitoring only this epoch."
          if train["loss_weights"]["hr_seg"] == 0
          else "HR segmentation also optimizes sampled features.")
    print(f"\n{'=' * 97}")
    print(f"EPOCH {epoch}/{EPOCHS} | SUMMARY")
    print("=" * 97)
    table(
        "LOSSES (fixed monitor; scheduled objective; raw components)",
        ("Train", "Val"),
        [
            (label, (train[key], val[key]))
            for key, label in (
                ("total", "Total (fixed monitor)"),
                ("objective", "Optimization objective"),
                ("feature", "HR endpoint MSE"),
                ("lr_seg", "LR segmentation"),
                ("hr_seg", "HR segmentation"),
            )
            if key in train
        ],
        decimals=6,
    )
    branches = tuple(b for b in ("lr", "hr", "ensemble") if b in val)
    headers = tuple(
        f"{b.upper()[:3]} {split}" for b in branches for split in ("train", "val")
    )
    pairs = [split[branch] for branch in branches for split in (train, val)]
    for key, title in (
        ("iou_per_class", "PER-CLASS IoU"),
        ("f1_per_class", "PER-CLASS F1"),
    ):
        table(
            title,
            headers,
            [
                (f"Class {i}", [m[key][i] for m in pairs])
                for i in range(len(pairs[0][key]))
                if i != SEG_IGNORE_INDEX
            ],
        )
    if "object_f1" in val["hr"]:
        table(
            "OBJECT METRICS (validation only)",
            tuple(b.upper() for b in branches),
            [
                (label, [val[b][key] for b in branches])
                for key, label in (
                    ("object_precision", "Object precision"),
                    ("object_recall", "Object recall"),
                    ("object_f1", "Object F1"),
                )
            ],
        )
    table(
        "PIXEL METRICS",
        headers,
        [
            (label, [m[key] for m in pairs])
            for key, label in (
                ("pixel_iou", "Pixel IoU"),
                ("pixel_precision", "Pixel precision"),
                ("pixel_recall", "Pixel recall"),
                ("pixel_f1", "Pixel F1"),
                ("miou", "Macro IoU"),
                ("f1", "Macro F1"),
            )
        ],
    )
    print("=" * 97, flush=True)


from functools import lru_cache
from itertools import islice
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch


@lru_cache(maxsize=1)
def _comparison_resources(
    checkpoint_path,
    lr_checkpoint,
    config_path,
    root,
    device,
):
    device = torch.device(device)

    # Load trained dual-pathway student, HR teacher,
    # and HR feature normalizer.
    student, teacher, normalizer = load_trained(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    # Load the original pretrained PRUE baseline.
    baseline, _ = load_model(
        checkpoint_path=lr_checkpoint,
        device=device,
    )

    # Load validation data.
    _, val_loader = load_data(
        config_path=config_path,
        root=root,
    )

    student.eval()
    teacher.eval()
    baseline.eval()

    return student, teacher, normalizer, baseline, val_loader


@torch.no_grad()
def visualize_comparison(
    batch_number=0,
    mode="latest",
    checkpoint_path=None,
    lr_checkpoint="logs/best_checkpoints/prue_efnetb7_ccby_checkpoint.ckpt",
    config_path=CONFIG_PATH,
    root=DATA_ROOT,
    device=DEVICE,
    alpha=0.5,
    rgb_bands=(0, 1, 2),
    mask_ignored=True,
    remove_padding=True,
    output_size=512,
    reload=False,
):
    """Compare model predictions and errors for an entire validation batch."""

    device = torch.device(device)

    if reload:
        _comparison_resources.cache_clear()

    checkpoint_path = Path(checkpoint_path or OUTPUT_DIR / f"{mode}.pt")
    student, teacher, normalizer, baseline, loader = _comparison_resources(
        str(checkpoint_path.resolve()),
        str(Path(lr_checkpoint).resolve()),
        str(Path(config_path).resolve()),
        str(Path(root).resolve()),
        str(device),
    )

    batch = next(islice(iter(loader), batch_number, None))
    ps_batch = batch["ps_image"].cpu()
    s2_batch = batch["s2_image"].cpu()
    gt_batch = mask_labels(batch["mask"]).cpu()

    batch_size = s2_batch.shape[0]
    size = gt_batch.shape[-2:]

    hr_input = ps_batch.float().to(device)
    lr_input = s2_batch.float().to(device)

    # HR teacher prediction (PlanetScope)
    hr_logits = resize_logits(
        teacher(hr_input),
        size,
    )
    hr_pred = hr_logits.argmax(dim=1).cpu()

    # Pretrained LR baseline prediction (Sentinel-2)
    lr_logits = resize_logits(
        baseline(lr_input),
        size,
    )
    lr_pred = lr_logits.argmax(dim=1).cpu()

    # Dual-pathway student predictions
    results = predict(
        student=student,
        teacher=teacher,
        normalizer=normalizer,
        lr_image=lr_input,
        target_size=size,
        alpha=alpha,
    )

    # Collect predictions
    predictions = [
        (hr_pred, "HR teacher"),
        (lr_pred, "LR baseline (PRUE)"),
    ]

    for key, label in (
        ("lr_prediction", "LR branch"),
        ("hr_prediction", "HR branch"),
        ("ensemble_prediction", "Ensemble"),
    ):
        if key in results:
            predictions.append((results[key].cpu(), label))

    # Align input images for visualization only

    def align_images(images):
        if images.shape[-2:] != size:
            images = F.interpolate(
                images.float(),
                size=size,
                mode="bilinear",
                align_corners=False,
            )

        return images

    ps_batch = align_images(ps_batch)
    s2_batch = align_images(s2_batch)

    # Visualization colors
    colors = [
        "#252525",  # 0: True negative (background)
        "#4CAF50",  # 1: True positive (field)
        "#FFB000",  # 2: Correct boundary
        "#E53935",  # 3: False positive (field)
        "#2196F3",  # 4: False negative (field)
        "#9E9E9E",  # 5: Boundary/background confusion
        "#FFFFFF",  # 6: Ignored pixels (not in legend)
    ]

    cmap = ListedColormap(colors)

    norm = BoundaryNorm(
        np.arange(-0.5, len(colors) + 0.5, 1),
        cmap.N,
    )

    # Convert predictions into error maps
    def make_error_map(pred, gt):
        error_map = torch.full_like(gt, 5)
        valid = gt != SEG_IGNORE_INDEX

        # Correct background
        error_map[valid & (gt == 0) & (pred == 0)] = 0

        # True positive: field
        error_map[valid & (gt == 1) & (pred == 1)] = 1

        # Correct boundary
        error_map[valid & (gt == 2) & (pred == 2)] = 2

        # False positive: predicted field,
        # but ground truth is not field
        error_map[valid & (gt != 1) & (pred == 1)] = 3

        # False negative: ground truth is field,
        # but prediction is not field
        error_map[valid & (gt == 1) & (pred != 1)] = 4

        # Ignored pixels are never classified as errors
        if mask_ignored:
            error_map[~valid] = 6
        else:
            error_map[~valid] = pred[~valid]

        return error_map

    # Create figure
    titles = [
        "PlanetScope",
        "Sentinel-2",
        "Ground truth",
        *[label for _, label in predictions],
    ]

    ncols = len(titles)
    fig, axes = plt.subplots(
        batch_size,
        ncols,
        figsize=(3 * ncols, 3 * batch_size),
        squeeze=False,
    )

    # Visualize each sample
    for image_index in range(batch_size):

        ps = ps_batch[image_index]
        s2 = s2_batch[image_index]
        gt = gt_batch[image_index]

        # Identify non-padded region

        top, left = 0, 0
        bottom, right = size

        if remove_padding:
            valid = (
                (ps != 0).any(dim=0) | (s2 != 0).any(dim=0) | (gt != SEG_IGNORE_INDEX)
            )

            rows, cols = torch.where(valid)

            if rows.numel():
                top = rows.min().item()
                bottom = rows.max().item() + 1
                left = cols.min().item()
                right = cols.max().item() + 1

        # Visualization helpers

        def crop_resize(image, is_mask=False):
            image = image[..., top:bottom, left:right]

            if is_mask:
                return F.interpolate(
                    image[None, None].float(),
                    size=(output_size, output_size),
                    mode="nearest",
                )[0, 0].long()

            return F.interpolate(
                image[None].float(),
                size=(output_size, output_size),
                mode="bilinear",
                align_corners=False,
            )[0]

        def to_rgb(image):
            image = crop_resize(image)
            image = image[list(rgb_bands)]
            image = image.permute(1, 2, 0).numpy()

            return (image - image.min()) / (image.max() - image.min() + 1e-8)

        gt = crop_resize(gt, is_mask=True)

        # Ground truth display

        gt_display = gt.clone()

        # Display ignored pixels in white
        gt_display[gt == SEG_IGNORE_INDEX] = 6

        # Input images and ground truth

        axes[image_index, 0].imshow(to_rgb(ps))
        axes[image_index, 1].imshow(to_rgb(s2))

        axes[image_index, 2].imshow(
            gt_display,
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
        )

        # Prediction error maps

        for col_index, (prediction, label) in enumerate(
            predictions,
            start=3,
        ):
            pred = crop_resize(
                prediction[image_index].cpu(),
                is_mask=True,
            )
            error_map = make_error_map(pred, gt)
            ax = axes[image_index, col_index]

            ax.imshow(
                error_map,
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
            )

        # Clean axes while retaining labels

        for col_index in range(ncols):
            ax = axes[image_index, col_index]

            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

            if image_index == 0:
                ax.set_title(
                    titles[col_index],
                    fontsize=12,
                    fontweight="bold",
                )

        axes[image_index, 0].set_ylabel(
            f"Sample {image_index}",
            fontsize=11,
            fontweight="bold",
        )

    # Shared legend (exclude ignored pixels)
    legend_labels = [
        "True negative (background)",
        "True positive (field)",
        "Correct boundary",
        "False positive (field)",
        "False negative (field)",
        "Boundary/background confusion",
    ]

    handles = [
        Patch(facecolor=color, label=label)
        for color, label in zip(
            colors[:6],
            legend_labels,
        )
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 0.005),
    )

    fig.suptitle(
        f"Validation batch {batch_number} " f"({batch_size} samples)",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout(
        pad=0.5,
        h_pad=1.0,
        w_pad=0.5,
        rect=[0, 0.05, 1, 0.97],
    )

    plt.show()
    return fig


def plot_history(
    output_dir=OUTPUT_DIR,
    checkpoint_name="best.pt",
):
    """Plot training history up to the best saved checkpoint."""

    checkpoint = torch.load(
        Path(output_dir) / checkpoint_name,
        map_location="cpu",
        weights_only=True,
    )

    history = checkpoint["history"]
    best_epoch = checkpoint["epoch"]
    epochs = sorted(history.keys())

    branches = {
        "lr": "LR branch",
        "hr": "HR branch",
        "ensemble": "Ensemble",
    }

    print(f"Loaded checkpoint: Epoch {best_epoch}")
    if checkpoint.get("best_monitor") == "val/total":
        print(f"Best validation loss: {checkpoint['best_val_loss']:.6f}")
    else:
        print(f"Legacy best validation mIoU: {checkpoint['best']:.4f}")

    branches = {k: v for k, v in branches.items() if k in history[best_epoch]["val"]}
    # Plot training and validation losses.
    losses = {
        "total": "Total (fixed monitor)",
        "objective": "Optimization objective",
        "feature": "HR endpoint MSE",
        "hr_seg": "HR segmentation loss",
        "lr_seg": "LR segmentation loss",
    }

    losses = {k: v for k, v in losses.items() if k in history[best_epoch]["val"]}
    nrows = math.ceil(len(losses) / 2)
    fig, axes = plt.subplots(nrows, 2, figsize=(14, 4 * nrows), squeeze=False)
    for ax in list(axes.flat)[len(losses) :]:
        ax.axis("off")

    for ax, (key, title) in zip(axes.flat, losses.items()):
        for split in ("train", "val"):
            values = [history[e][split][key] for e in epochs]

            ax.plot(
                epochs,
                values,
                label=split.capitalize(),
            )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.tight_layout()
    plt.show()

    # Plot pixel-level metrics.
    metrics = {
        "pixel_iou": "Pixel IoU",
        "pixel_f1": "Pixel F1",
        "miou": "Macro IoU",
        "f1": "Macro F1",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, (metric, title) in zip(axes.flat, metrics.items()):
        for branch, label in branches.items():
            (line,) = ax.plot(
                epochs,
                [history[e]["val"][branch][metric] for e in epochs],
                label=f"{label} (Val)",
            )

            ax.plot(
                epochs,
                [history[e]["train"][branch][metric] for e in epochs],
                linestyle="--",
                color=line.get_color(),
                alpha=0.5,
                label=f"{label} (Train)",
            )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    fig.tight_layout()
    plt.show()

    # Plot object-level validation metrics.
    object_metrics = {
        "object_precision": "Object precision",
        "object_recall": "Object recall",
        "object_f1": "Object F1",
    }

    object_epochs = [
        e for e in epochs if "object_f1" in history[e]["val"][next(iter(branches))]
    ]

    if object_epochs:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))

        for ax, (metric, title) in zip(axes, object_metrics.items()):
            for branch, label in branches.items():
                ax.plot(
                    object_epochs,
                    [history[e]["val"][branch][metric] for e in object_epochs],
                    marker="o",
                    label=label,
                )

            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.legend()
            ax.grid(alpha=0.2)

        fig.tight_layout()
        plt.show()

    # Print validation results at the best checkpoint.
    print(f"\nValidation results at epoch {best_epoch}")
    print("-" * 65)
    print(f"{'Metric':<25}" + "".join(f"{b.upper():>12}" for b in branches))
    print("-" * 65)

    for metric, title in {**metrics, **object_metrics}.items():
        values = [
            history[best_epoch]["val"][branch].get(metric, np.nan)
            for branch in branches
        ]

        print(
            f"{title:<25}"
            + "".join(
                f"{v:>12.4f}" if np.isfinite(v) else f"{'--':>12}" for v in values
            )
        )
    return history


def init_wandb(student, train_loader, optimizer):
    """Initialize optional epoch-level W&B tracking and resume by run ID."""
    if not USE_WANDB or WANDB_MODE == "disabled":
        return None
    import wandb

    run_id = getattr(student, "wandb_run_id", None)
    previous_project = getattr(student, "wandb_run_project", None)
    previous_entity = getattr(student, "wandb_run_entity", None)
    entity = WANDB_ENTITY or previous_entity
    if previous_project not in (None, WANDB_PROJECT) or (
        WANDB_ENTITY is not None and previous_entity not in (None, WANDB_ENTITY)
    ):
        run_id = None

    config = {
        "train_mode": student.train_mode,
        "predictor_type": student.predictor_type,
        "architecture": student.architecture,
        "teacher_checkpoint": HR_CHECKPOINT,
        "lr_checkpoint": LR_CHECKPOINT,
        "encoder_weights": LR_ENCODER_WEIGHTS,
        "dataset_config": CONFIG_PATH,
        "batch_size": train_loader.batch_size,
        "accumulation_steps": ACCUMULATION_STEPS,
        "effective_batch_size": train_loader.batch_size * ACCUMULATION_STEPS,
        "epochs": EPOCHS,
        "learning_rate": optimizer.param_groups[0].get("initial_lr", LEARNING_RATE),
        "weight_decay": optimizer.param_groups[0]["weight_decay"],
        "scheduler": "CosineAnnealingLR",
        "optimizer": "AdamW",
        "feature_loss_scale": FEATURE_LOSS_WEIGHT,
        "feature_loss_weight": FEATURE_LOSS_WEIGHT,
        "feature_mse_masked": False,
        "lr_seg_loss_weight": LR_SEG_LOSS_WEIGHT,
        "hr_seg_loss_weight": HR_SEG_LOSS_WEIGHT,
        "feature_warmup_epochs": FEATURE_WARMUP_EPOCHS,
        "seg_rampup_epochs": SEG_RAMPUP_EPOCHS,
        "seg_class_weights": list(SEG_CLASS_WEIGHTS),
        "ignore_index": SEG_IGNORE_INDEX,
        "seed": SEED,
        "mixed_precision": "bf16" if amp_enabled(DEVICE) else "fp32",
        "hidden_channels": HIDDEN_CHANNELS,
        "num_res_blocks": NUM_RES_BLOCKS,
        "best_monitor": "val/total",
        "best_mode": "min",
        "object_metrics_every_val_epoch": True,
    }
    config.update(
        feature_objective="conditional_continuous_endpoint_mse",
        flow_parameterization=FLOW_PARAMETERIZATION,
        flow_kappa_power=FLOW_KAPPA_POWER,
        flow_steps=FLOW_STEPS,
        flow_time_dim=FLOW_TIME_DIM,
        train_flow_steps=TRAIN_FLOW_STEPS,
        train_metric_flow_steps=TRAIN_FLOW_STEPS,
    )

    kwargs = dict(
        project=WANDB_PROJECT,
        entity=entity,
        name=WANDB_RUN_NAME,
        mode=WANDB_MODE,
        config=config,
        group="dual-pathways",
        job_type="train",
    )
    if run_id is not None:
        kwargs.update(id=run_id, resume="allow")
        # Retain original run config except when user explicitly changes hyperparameters.
        kwargs["allow_val_change"] = True
    run = wandb.init(**kwargs)
    student.wandb_run_id = run.id
    student.wandb_run_project = run.project
    student.wandb_run_entity = run.entity
    run.define_metric("epoch")
    run.define_metric("train/*", step_metric="epoch")
    run.define_metric("val/*", step_metric="epoch")
    run.define_metric("optimizer/*", step_metric="epoch")
    return run


def log_wandb_epoch(run, epoch, train, val, learning_rate, best_score, improved):
    """Report scalar losses and branch metrics with consistent names."""
    if run is None:
        return

    logged = {
        "epoch": epoch,
        "optimizer/lr": float(learning_rate),
        "val/is_best": int(improved),
    }

    def flatten(prefix, values):
        for key, value in values.items():
            name = f"{prefix}/{key}"
            if isinstance(value, dict):
                flatten(name, value)
            elif isinstance(value, (list, tuple)):
                # Preserve per-class and per-level curves as individual scalars.
                for i, element in enumerate(value):
                    if isinstance(element, (int, float, np.number)) and np.isfinite(element):
                        logged[f"{name}/{i}"] = float(element)
            elif isinstance(value, (int, float, np.number)) and np.isfinite(value):
                logged[name] = float(value)

    flatten("train", train)
    flatten("val", val)
    if np.isfinite(best_score):
        logged["val/best_total"] = float(best_score)
        run.summary["best_val_loss"] = float(best_score)
    if improved:
        run.summary["best_epoch"] = epoch
    if not np.isfinite(val["total"]):
        logged["val/nonfinite_total"] = 1
    run.log(logged, step=epoch)


def main():
    """Train the dual-pathway model and save validation checkpoints."""
    # Load data and the frozen HR teacher.
    train_loader, val_loader = load_data()
    print(f"Physical batch size: {train_loader.batch_size}; "
          f"accumulation steps: {ACCUMULATION_STEPS}; "
          f"effective batch size: {train_loader.batch_size * ACCUMULATION_STEPS}")
    teacher, _ = load_model(HR_CHECKPOINT)

    # Initialize or resume training.
    (
        student,
        normalizer,
        optimizer,
        scheduler,
        scaler,
        start_epoch,
        best_score,
        history,
    ) = setup_training(teacher, train_loader)

    if start_epoch >= EPOCHS:
        print(f"Training already completed ({start_epoch}/{EPOCHS} epochs).")
        return history

    run = init_wandb(student, train_loader, optimizer)
    try:
        for epoch in range(start_epoch + 1, EPOCHS + 1):
            print(f"\nStarting epoch {epoch}/{EPOCHS}", flush=True)
            learning_rate = optimizer.param_groups[0]["lr"]
            train = run_epoch(
                student, teacher, normalizer, train_loader, optimizer, scaler, epoch=epoch
            )
            val = run_epoch(student, teacher, normalizer, val_loader, epoch=epoch)
            scheduler.step()

            history[epoch] = {"train": train, "val": val}
            score = val["total"]
            improved = np.isfinite(score) and score < best_score
            if improved:
                best_score = score

            print_epoch(epoch, train, val)
            save_checkpoint(
                student, normalizer, optimizer, scheduler, scaler,
                epoch, best_score, history, improved,
            )
            log_wandb_epoch(run, epoch, train, val, learning_rate, best_score, improved)
    except BaseException:
        if run is not None:
            run.finish(exit_code=1)
        raise
    else:
        if run is not None:
            run.finish()
    return history


if __name__ == "__main__":
    main()
