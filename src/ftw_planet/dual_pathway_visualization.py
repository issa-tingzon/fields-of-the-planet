"""Shared comparison plots and training history visualizations."""
import math
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from dual_pathway_utils import mask_labels, resize_logits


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


def comparison_resources(
    checkpoint_path, lr_checkpoint, config_path, root, device, *,
    load_trained, load_model, load_data,
):
    """Load comparison models and validation data for an entrypoint cache."""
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


def visualize_comparison(
    batch_number, mode, checkpoint_path, lr_checkpoint, config_path, root,
    device, alpha, rgb_bands, mask_ignored, remove_padding, output_size, reload,
    *, output_dir, ignore_index, comparison_resources, predict,
):
    """Compare model predictions and errors for an entire validation batch."""

    device = torch.device(device)

    if reload:
        comparison_resources.cache_clear()

    checkpoint_path = Path(checkpoint_path or output_dir / f"{mode}.pt")
    student, teacher, normalizer, baseline, loader = comparison_resources(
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
        valid = gt != ignore_index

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
                (ps != 0).any(dim=0) | (s2 != 0).any(dim=0) | (gt != ignore_index)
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
        gt_display[gt == ignore_index] = 6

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


def plot_history(output_dir, checkpoint_name, *, feature_label, flow=False):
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
        "feature": feature_label,
        "hr_seg": "HR segmentation loss",
        "lr_seg": "LR segmentation loss",
    }

    losses = {k: v for k, v in losses.items() if k in history[best_epoch]["val"]}
    nrows = math.ceil(len(losses) / 2) if flow else (len(losses) + 1) // 2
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
