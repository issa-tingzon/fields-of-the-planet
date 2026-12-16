"""Per-country checkpoint evaluation: pixel, object, and polygon-level metrics
(PQ/SQ/RQ, COCO-grid object F1, boundary chamfer error) from a single D4 TTA +
watershed inference pass per patch. Models are scored as parcel-recovery
systems on vectorized predictions, not pixel maps.
"""

from pathlib import Path
import csv
import torch.nn.functional as F
from typing import Any, cast

import numpy as np
import rasterio.features
import torch
from ftw_tools.training.metrics import get_object_level_metrics
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader
from torchmetrics import JaccardIndex, MetricCollection, Precision, Recall
from tqdm import tqdm

from ftw_planet.dual_pathway import decode_hr_features
from ftw_planet.dual_pathway import load_trained, HR_CHECKPOINT
from ftw_planet.inference import (
    load_task,
    pad_to_min,
    predict,
    predict_tta,
    watershed_instances,
)

from ftw_planet.eval import (
    _make_dataset as _reference_make_dataset, _extract_shapes, _match_shapes, _boundary_pixels, _symmetric_chamfer,
    _aggregate, AP_IOU_THRESHOLDS, CSV_COLUMNS as ftp_columns, S2_SCALE, GSD_M,
)
from ftw_planet.datasets import PLANET_SR_SCALE, FTWPlanet, FTWPlanetFusion

CSV_COLUMNS = (*ftp_columns[:2], "pathway", *ftp_columns[2:6],
               "pixel_level_f1", *ftp_columns[6:])

def _make_dataset(country: str, root: str, split: str, backend: str, s2_root: str=None) -> tuple[Any, float]:
    if backend == "fusion":
        from ftw_tools.training.datasets import FTW

        s2 = FTW(
            root=str(s2_root or Path(root) / "ftw"),
            countries=[country],
            split=split,
            transforms=None,
            load_boundaries=True,
            temporal_options="stacked",
        )
        planet = FTWPlanet(
            root=root,
            countries=[country],
            split=split,
            transforms=None,
            load_boundaries=True,
        )
        ds = FTWPlanetFusion(planet=planet, s2=s2, transforms=None)
        return ds, None
    else:
        return _reference_make_dataset(country, root, split, backend)


class _NativeS2Pairs(torch.utils.data.Dataset):
    """Reuse fusion pairing without its input interpolation or scaling."""

    def __init__(self, fusion):
        self.fusion = fusion

    def __len__(self):
        return len(self.fusion.pairs)

    def __getitem__(self, index):
        pi, si = self.fusion.pairs[index]
        return {
            "image": self.fusion.s2[si]["image"],
            "s2_mask": self.fusion.s2[si]["mask"],
            "mask": self.fusion.planet[pi]["mask"],
        }


def native_baseline_probs(model, image, mask, tta, min_pad_size, s2_mask):
    # Native orientation and resolution during PRUE inference.
    image = image.float() / S2_SCALE
    if s2_mask.ndim == 4 and s2_mask.shape[1] == 1:
        s2_mask = s2_mask[:, 0]
    image, _, ih, iw = pad_to_min(image, s2_mask, min_size=min_pad_size)
    probs = predict_tta(model, image) if tta else predict(model, image)
    # Apply the intentional S2-to-Planet orientation correction after inference.
    probs = probs[..., :ih, :iw].float().flip(-2)
    return F.interpolate(
        probs, size=mask.shape[-2:], mode="bilinear", align_corners=True
    )


@torch.inference_mode()
def evaluate_country(
    dataset,
    probability_fn,
    device,
    country,
    num_workers,
    watershed,
    h_min,
    iou_threshold=0.5,
):
    """One FTP scoring loop for every pathway, on the original HR mask grid."""
    dl = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    gsd_m = GSD_M["planet"]
    metrics = MetricCollection(
        [
            JaccardIndex(task="multiclass", average="none", num_classes=2, ignore_index=3),
            Precision(task="multiclass", average="none", num_classes=2, ignore_index=3),
            Recall(task="multiclass", average="none", num_classes=2, ignore_index=3),
        ]
    ).to(device)
    obj_pix = [0, 0, 0]  # tp, fp, fn from connected components
    obj_ws = [0, 0, 0]  # tp, fp, fn from watershed instances
    counts = {t: [0, 0, 0] for t in AP_IOU_THRESHOLDS}  # per-threshold poly counts
    matched_ious: list[float] = []
    chamfer_px: list[float] = []
    poly_deltas: list[int] = []

    for batch in tqdm(dl, desc=country, leave=False):
        mask = batch["mask"].to(device).long()
        if mask.ndim == 4 and mask.shape[1] == 1:
            mask = mask[:, 0]
        h, w = mask.shape[-2:]
        probs = probability_fn(batch, mask)
        seg_pred = probs.argmax(dim=1)  # (1, H, W) 0/1/2

        # Collapse 3-class to 2-class field metrics (boundary -> background).
        mask_eval = mask.clone()
        mask_eval[mask_eval == 2] = 0
        mask_eval[mask == 3] = 3  # keep padded ignore
        metrics.update((seg_pred == 1).long(), mask_eval)

        seg_np = seg_pred.squeeze(0).cpu().numpy().astype(np.uint8)[:h, :w]
        gt_np = mask_eval.squeeze(0).cpu().numpy().astype(np.uint8)[:h, :w]

        # Object metrics from connected components of the predicted field class.
        tps, fps, fns = get_object_level_metrics(
            gt_np, (seg_np == 1).astype(np.uint8), iou_threshold=iou_threshold
        )
        obj_pix[0] += tps
        obj_pix[1] += fps
        obj_pix[2] += fns

        if watershed:
            boundary = (seg_np == 2).astype(np.uint8)
            dist = distance_transform_edt(boundary == 0).astype(np.float32)
            inst = watershed_instances(seg_np, dist, h_min=h_min)
            pred_bin = (inst > 0).astype(np.uint8)
            tps, fps, fns = get_object_level_metrics(
                gt_np, pred_bin, iou_threshold=iou_threshold
            )
            obj_ws[0] += tps
            obj_ws[1] += fps
            obj_ws[2] += fns
        else:
            pred_bin = (seg_np == 1).astype(np.uint8)

        # Polygon-level PQ / AP / count delta / boundary error.
        gt_shapes = _extract_shapes((gt_np == 1).astype(np.uint8))
        pred_shapes = _extract_shapes(pred_bin)
        poly_deltas.append(abs(len(pred_shapes) - len(gt_shapes)))
        per_t, matched_low = _match_shapes(gt_shapes, pred_shapes)
        for t, (tp, fp, fn) in per_t.items():
            counts[t][0] += tp
            counts[t][1] += fp
            counts[t][2] += fn
        matched_ious.extend(iou for _, _, iou in matched_low)
        # Chamfer over IoU>=0.5 matched pairs (rasterize each matched shape).
        for i, j, _ in matched_low:
            pm = rasterio.features.rasterize(
                [pred_shapes[j]], out_shape=pred_bin.shape, dtype=np.uint8
            )
            gm = rasterio.features.rasterize(
                [gt_shapes[i]], out_shape=pred_bin.shape, dtype=np.uint8
            )
            c = _symmetric_chamfer(_boundary_pixels(pm), _boundary_pixels(gm))
            if c is not None:
                chamfer_px.append(c)

    return _aggregate(
        metrics,
        obj_pix,
        obj_ws,
        counts,
        matched_ious,
        chamfer_px,
        poly_deltas,
        gsd_m,
        watershed,
    )


class _PairedPlanet(torch.utils.data.Dataset):
    """Retrieve original PlanetScope samples from the paired fusion dataset.

    Ensures that the HR teacher is evaluated on exactly the same geographic
    samples as the LR baseline and dual-pathway student, while preserving
    the original PlanetScope imagery and masks without applying fusion
    preprocessing.
    """
    def __init__(self, fusion):
        self.fusion = fusion

    def __len__(self):
        return len(self.fusion.pairs)

    def __getitem__(self, index):
        return self.fusion.planet[self.fusion.pairs[index][0]]


def native_teacher_probs(model, image, mask, tta, min_pad_size):
    image = image / PLANET_SR_SCALE
    image, _, h, w = pad_to_min(image, mask, min_size=min_pad_size)
    probs = predict_tta(model, image) if tta else predict(model, image)
    return probs[..., :h, :w]


class _DualPathwayModel(torch.nn.Module):
    def __init__(self, student, teacher, normalizer, pathway):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.normalizer = normalizer
        self.pathway = pathway

    def forward(self, x):
        features, lr_logits = self.student(x)
        if self.pathway == "lr":
            logits = lr_logits
        else:
            logits = decode_hr_features(
                self.normalizer.denormalize([f.float() for f in features]),
                self.teacher,
            )
        return F.interpolate(logits.float(), size=x.shape[-2:],
                             mode="bilinear", align_corners=False)


def dual_pathway_probs(student, teacher, normalizer, image, pathway, alpha,
                  tta, min_pad_size, mask):
    image, _, h, w = pad_to_min(image, mask, min_size=min_pad_size)
    infer = predict_tta if tta else predict
    if pathway == "ensemble":
        hr = infer(_DualPathwayModel(student, teacher, normalizer, "hr").eval(), image)
        lr = infer(_DualPathwayModel(student, teacher, normalizer, "lr").eval(), image)
        probs = alpha * hr + (1 - alpha) * lr
    else:
        probs = infer(_DualPathwayModel(student, teacher, normalizer, pathway).eval(), image)
    return F.interpolate(probs[..., :h, :w], size=mask.shape[-2:],
                         mode="bilinear", align_corners=False)


def evaluate_checkpoint(
    ckpt,
    out,
    countries=None,
    *,
    root="data",
    split="test",
    num_workers=8,
    tta=True,
    watershed=True,
    h_min=2.0,
    min_pad_size=512,
    gpu=0,
    alpha=0.5,
    lr_checkpoint=None,
    include_teacher=False,
    pathways=None,
    iou_threshold=0.5,
    teacher_checkpoint=None,
    s2_root=None,
    paired_teacher=True,
):
    """Shared FTP metrics and aggregation; paired HR labels by default."""
    from ftw_planet.evaluation import DENSE_LABEL_COUNTRIES, macro_average
    s2_root = str(s2_root or Path(root) / "ftw"),
    countries = (
        list(DENSE_LABEL_COUNTRIES)
        if countries is None
        else ([countries] if isinstance(countries, str) else list(countries))
    )
    pathways = None if pathways is None else list(pathways)
    device = torch.device(
        f"cuda:{gpu}" if torch.cuda.is_available() and gpu >= 0 else "cpu"
    )
    student = teacher = normalizer = None
    if pathways is None or set(pathways) & {"lr", "hr", "ensemble"}:
        student, teacher, normalizer = load_trained(ckpt, device=device)
        student.eval()
        teacher.eval()
    available = (
        []
        if student is None
        else (["hr"] if student.train_mode == "hr_only" else ["lr", "hr", "ensemble"])
    )
    if lr_checkpoint is not None:
        available.insert(0, "baseline")
    if include_teacher:
        available.insert(0, "teacher")
    pathways = available if pathways is None else pathways
    teacher_checkpoint = teacher_checkpoint or HR_CHECKPOINT
    baseline = load_task(lr_checkpoint, device) if "baseline" in pathways else None
    teacher_task = (
        load_task(teacher_checkpoint, device) if "teacher" in pathways else None
    )
    if baseline is not None:
        baseline.model.eval()
    if teacher_task is not None:
        teacher_task.model.eval()
    checkpoints = {"baseline": lr_checkpoint, "teacher": teacher_checkpoint}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {p: [] for p in pathways}
    print(f"Root: {Path(root).resolve()}; countries: {countries}; split: {split}")
    print(
        f"Paired teacher: {paired_teacher}; TTA: {tta}; watershed: {watershed}; padding: {min_pad_size}; h_min: {h_min}"
    )

    def fmt(m):
        return {k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in m.items()}

    def report(label, m):
        print(
            f"{label}: IoU={m['pixel_level_iou']:.4f} PQ={m['pq']:.4f} Object F1={m.get('object_ws_f1', m['object_pix_f1']):.4f}"
        )

    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for country in countries:
            fusion = None
            if any(p != "teacher" or paired_teacher for p in pathways):
                fusion, _ = _make_dataset(
                    country, root, split, "fusion", s2_root=s2_root
                )
            for pathway in pathways:
                if pathway == "teacher":
                    ds = (
                        _PairedPlanet(fusion)
                        if paired_teacher
                        else _make_dataset(country, root, split, "planet")[0]
                    )

                    def probability_fn(batch, mask):
                        return native_teacher_probs(
                            teacher_task.model,
                            batch["image"].to(device),
                            mask,
                            tta,
                            min_pad_size,
                        )

                elif pathway == "baseline":
                    ds = _NativeS2Pairs(fusion)

                    def probability_fn(batch, mask):
                        return native_baseline_probs(
                            baseline.model,
                            batch["image"].to(device),
                            mask,
                            tta,
                            min_pad_size,
                            batch["s2_mask"].to(device),
                        )

                else:
                    ds = fusion

                    def probability_fn(batch, mask):
                        return dual_pathway_probs(
                            student,
                            teacher,
                            normalizer,
                            batch["s2_image"].to(device).float(),
                            pathway,
                            alpha,
                            tta,
                            min_pad_size,
                            mask,
                        )

                m = evaluate_country(
                    ds,
                    probability_fn,
                    device,
                    country,
                    num_workers,
                    watershed,
                    h_min,
                    iou_threshold,
                )
                iou = m["pixel_level_iou"]
                m["pixel_level_f1"] = 2 * iou / (1 + iou)
                row = dict(
                    checkpoint=str(checkpoints.get(pathway, ckpt)), country=country, **m
                )
                results[pathway].append(row)
                writer.writerow(dict(pathway=pathway, **fmt(row)))
                f.flush()
                report(f"{country} | {pathway}", m)
                
        print("\n=== Macro-average across countries ===")
        for pathway, rows in results.items():
            suffix = {"teacher": "ftp_teacher", "baseline": "ftp_baseline"}.get(
                pathway, f"ftp_{pathway}"
            )
            metric_csv = out.with_name(out.stem + "_" + suffix + ".csv")
            with metric_csv.open("w", newline="") as g:
                w = csv.DictWriter(g, fieldnames=ftp_columns, extrasaction="ignore")
                w.writeheader()
                w.writerows(fmt(r) for r in rows)
            official = macro_average(metric_csv, tuple(countries))

            # FTP may summarize only headline metrics. Use the same fallback for all pathways.
            summary = {}
            for key in CSV_COLUMNS[3:]:
                vals = np.array([float(fmt(r).get(key, float("nan"))) for r in rows])
                if key == "n_patches":
                    summary[key] = int(vals.sum())
                elif key in official:
                    summary[key] = float(official[key])
                elif not np.isnan(vals).all():
                    summary[key] = float(np.nanmean(vals))
                else:
                    summary[key] = float("nan")
            writer.writerow(
                dict(
                    checkpoint=str(checkpoints.get(pathway, ckpt)),
                    country="AVERAGE",
                    pathway=pathway,
                    **fmt(summary),
                )
            )
            report(pathway, summary)
    return out


@torch.inference_mode()
def visualize_comparison(
    country="austria",
    sample_indices=(0, 1, 2),
    checkpoint_path="outputs/dual_pathway/best.pt",
    lr_checkpoint="logs/best_checkpoints/prue_efnetb7_ccby_checkpoint.ckpt",
    root="data",
    split="test",
    gpu=0,
    alpha=0.5,
    tta=True,
    min_pad_size=512,
    rgb_bands=(0, 1, 2),
    remove_padding=True,
    output_size=512,
    save_path=None,
):
    """Plot field errors on paired HR grids; ignored pixels are always hidden.
    """

    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm

    device = torch.device(
        f"cuda:{gpu}" if torch.cuda.is_available() and gpu >= 0 else "cpu"
    )

    # Load models
    student, teacher, normalizer = load_trained(checkpoint_path, device=device)

    student.eval()
    teacher.eval()
    baseline = None

    if lr_checkpoint is not None:
        baseline = load_task(lr_checkpoint, device)
        baseline.eval()

    # Load test dataset
    dataset, _ = _make_dataset(
        country=country,
        root=root,
        split=split,
        backend="fusion",
    )

    if isinstance(sample_indices, int):
        sample_indices = [sample_indices]

    sample_indices = list(sample_indices)
    print(f"Country: {country}")
    print(f"Split: {split}")
    print(f"Available samples: {len(dataset)}")
    print(f"TTA: {tta}")
    print("Baseline uses native S2 inference; all panels use paired HR-grid IoU.")

    # Determine available pathways
    pathways = ["teacher"]

    if baseline is not None:
        pathways.append("baseline")

    if student.train_mode == "hr_only":
        pathways.append("hr")
    else:
        pathways.extend(["lr", "hr", "ensemble"])

    pathway_titles = {
        "teacher": "HR teacher",
        "baseline": "LR baseline (PRUE)",
        "lr": "LR branch",
        "hr": "HR branch",
        "ensemble": "Ensemble",
    }

    titles = [
        "PlanetScope",
        "Sentinel-2",
        "Ground truth",
    ] + [pathway_titles[p] for p in pathways]

    # Visualization helpers
    cmap = ListedColormap(
        [
            "#000000",  # True background
            "#56B870",  # True field interior
            "#F4D03F",  # True boundary
            "#E74C3C",  # False positive field
            "#3498DB",  # False negative field
            "#999999",  # Boundary/background mismatch
            "#FFFFFF",  # Hidden ignored pixels
        ]
    )
    norm = BoundaryNorm(np.arange(-0.5, 7.5, 1), cmap.N)

    def error_map(pred, gt):
        valid = gt != 3
        result = torch.full_like(gt, 6)
        result[valid & (pred == 0) & (gt == 0)] = 0
        result[valid & (pred == 1) & (gt == 1)] = 1
        result[valid & (pred == 2) & (gt == 2)] = 2
        result[valid & (pred == 1) & (gt != 1)] = 3
        result[valid & (pred != 1) & (gt == 1)] = 4
        result[valid & (((pred == 2) & (gt == 0)) | ((pred == 0) & (gt == 2)))] = 5
        return result

    def resize_image(image, size):
        return F.interpolate(
            image.float(),
            size=size,
            mode="bilinear",
            align_corners=False,
        )

    def resize_mask(mask, size):
        return F.interpolate(
            mask[None, None].float(),
            size=size,
            mode="nearest",
        )[0, 0].long()

    def prepare_rgb(image):
        rgb = image[0, list(rgb_bands)]
        rgb = rgb.permute(1, 2, 0).cpu().numpy()

        # Percentile stretch for visualization only.
        for c in range(3):
            band = rgb[..., c]
            valid = np.isfinite(band) & (band != 0)

            if valid.any():
                lo, hi = np.percentile(band[valid], [2, 98])
                rgb[..., c] = np.clip(
                    (band - lo) / max(hi - lo, 1e-8),
                    0,
                    1,
                )
        return np.nan_to_num(rgb)

    def field_iou(pred, gt):
        valid = gt != 3

        pred_field = (pred == 1) & valid
        gt_field = (gt == 1) & valid

        intersection = (pred_field & gt_field).sum()
        union = (pred_field | gt_field).sum()

        if union.item() == 0:
            return float("nan")

        return (intersection.float() / union).item()

    # Create figure
    nrows = len(sample_indices)
    ncols = len(titles)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.0 * ncols, 3.2 * nrows),
        squeeze=False,
    )

    # Process selected test samples
    for row, idx in enumerate(sample_indices):
        sample = dataset[idx]
        ps_image = sample["ps_image"].unsqueeze(0).float().to(device)
        s2_image = sample["s2_image"].unsqueeze(0).float().to(device)
        mask = sample["mask"].long().to(device)

        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask[0]

        target_size = tuple(mask.shape[-2:])

        # Generate predictions using evaluation pipeline
        predictions = {}
        scores = {}

        for pathway in pathways:

            if pathway == "teacher":
                native = _PairedPlanet(dataset)[idx]["image"].unsqueeze(0).to(device)
                probs = native_teacher_probs(teacher, native, mask[None], tta, min_pad_size)
            elif pathway == "baseline":
                native = _NativeS2Pairs(dataset)[idx]
                probs = native_baseline_probs(
                    baseline.model, native["image"].unsqueeze(0).to(device),
                    mask[None], tta, min_pad_size,
                    native["s2_mask"].unsqueeze(0).to(device),
                )
            else:
                probs = dual_pathway_probs(student, teacher, normalizer, s2_image,
                                      pathway, alpha, tta, min_pad_size, mask[None])

            pred = probs.argmax(dim=1)[0]

            # Calculate IoU before visualization resizing.
            scores[pathway] = field_iou(pred, mask)
            predictions[pathway] = error_map(pred, mask)

        # Align RGB images to ground-truth grid
        ps_display = resize_image(ps_image, target_size)
        s2_display = resize_image(s2_image, target_size)

        # Remove padded borders for visualization
        if remove_padding:
            valid = mask != 3

            if valid.any():
                ys, xs = torch.where(valid)
                y0 = ys.min().item()
                y1 = ys.max().item() + 1
                x0 = xs.min().item()
                x1 = xs.max().item() + 1

                ps_display = ps_display[..., y0:y1, x0:x1]
                s2_display = s2_display[..., y0:y1, x0:x1]
                mask = mask[y0:y1, x0:x1]

                predictions = {p: pred[y0:y1, x0:x1] for p, pred in predictions.items()}

        # Resize panels for visualization only
        if output_size is not None:
            display_size = (
                (output_size, output_size)
                if isinstance(output_size, int)
                else tuple(output_size)
            )

            ps_display = resize_image(ps_display, display_size)
            s2_display = resize_image(s2_display, display_size)
            mask = resize_mask(mask, display_size)

            predictions = {
                p: resize_mask(pred, display_size) for p, pred in predictions.items()
            }

        # Plot imagery and ground truth
        axes[row, 0].imshow(prepare_rgb(ps_display))
        axes[row, 1].imshow(prepare_rgb(s2_display))

        axes[row, 2].imshow(
            torch.where(mask == 3, 6, mask).cpu().numpy(),
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
        )

        # Plot segmentation predictions
        for col, pathway in enumerate(pathways, start=3):
            axes[row, col].imshow(
                predictions[pathway].cpu().numpy(),
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
            )

            axes[row, col].set_xlabel(
                f"IoU: {scores[pathway]:.3f}",
                fontsize=11,
            )

        # Format axes
        for col in range(ncols):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

            if row == 0:
                ax.set_title(
                    titles[col],
                    fontsize=12,
                    fontweight="bold",
                )

        axes[row, 0].set_ylabel(
            f"Sample {idx}",
            fontsize=11,
        )

    # Legend and layout
    from matplotlib.patches import Patch

    legend = [
        Patch(color="#000000", label="True negative (background)"),
        Patch(color="#56B870", label="True positive (field)"),
        Patch(color="#F4D03F", label="True positive (boundary)"),
        Patch(color="#E74C3C", label="False positive (field)"),
        Patch(color="#3498DB", label="False negative (field)"),
        Patch(color="#999999", label="Boundary/background error"),
    ]

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=11,
    )

    fig.suptitle(
        f"{country.title()} — {split.title()} set",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=[0, 0.09, 1, 0.95],
        w_pad=1.0,
        h_pad=1.5,
    )

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            save_path,
            dpi=200,
            bbox_inches="tight",
        )

    plt.show()

    return fig
