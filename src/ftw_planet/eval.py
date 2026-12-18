"""Per-country checkpoint evaluation: pixel, object, and polygon-level metrics
(PQ/SQ/RQ, COCO-grid object F1, boundary chamfer error) from a single D4 TTA +
watershed inference pass per patch. Models are scored as parcel-recovery
systems on vectorized predictions, not pixel maps.
"""

from pathlib import Path
from typing import Any, cast

import numpy as np
import rasterio.features
import shapely.geometry
import torch
from ftw_tools.training.metrics import get_object_level_metrics
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader
from torchmetrics import JaccardIndex, MetricCollection, Precision, Recall
from tqdm import tqdm

from ftw_planet.datasets import PLANET_SR_SCALE, FTWPlanet
from ftw_planet.inference import load_task, pad_to_min, predict, predict_tta, watershed_instances

S2_SCALE = 3000.0
GSD_M = {
    "planet": 3.0,
    "s2": 10.0,
    "fusion": 3.0,
    "sen2sr": 3.0,
    "sen2srlite": 3.0,
    "ldsrs2": 3.0,
}  # ground-sample distance in meters
AP_IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2).tolist()

CSV_COLUMNS = (
    "checkpoint",
    "country",
    "n_patches",
    "pixel_level_iou",
    "pixel_level_precision",
    "pixel_level_recall",
    "object_pix_precision",
    "object_pix_recall",
    "object_pix_f1",
    "object_ws_precision",
    "object_ws_recall",
    "object_ws_f1",
    "pq_sq",
    "pq_rq",
    "pq",
    "ap_5_95",
    "polygon_count_delta_mean",
    "polygon_count_delta_median",
    "boundary_error_m_mean",
    "boundary_error_m_p95",
)


def _make_dataset(country: str, root: str, split: str, backend: str) -> tuple[Any, float]:
    if backend == "s2":
        from ftw_tools.training.datasets import FTW

        ds = FTW(
            root=root,
            countries=[country],
            split=split,
            transforms=None,
            load_boundaries=True,
            temporal_options="stacked",
        )
        return ds, S2_SCALE
    elif backend in ("planet", "sen2sr", "sen2srlite", "ldsrs2"):
        ds = FTWPlanet(
            root=root,
            countries=[country],
            split=split,
            transforms=None,
            load_boundaries=True,
            sr_root=None if backend == "planet" else backend,
        )
        return ds, PLANET_SR_SCALE


def _extract_shapes(mask: np.ndarray) -> list[shapely.geometry.base.BaseGeometry]:
    """Connected-component polygons of value==1 in ``mask`` (uint8)."""
    return [
        shapely.geometry.shape(geom)
        for geom, val in rasterio.features.shapes(mask.astype(np.uint8))
        if val == 1
    ]


def _match_shapes(
    gt_shapes: list, pred_shapes: list
) -> tuple[dict[float, tuple[int, int, int]], list[tuple[int, int, float]]]:
    """Greedy-match GT vs predicted polygons from a single pairwise-IoU matrix
    (get_object_level_metrics' greedy strategy: first prediction with
    IoU > threshold wins). Returns per-threshold (tp, fp, fn) counts and the
    (i, j, iou) pairs matched at the lowest threshold (for SQ and chamfer).
    """
    n_gt, n_pred = len(gt_shapes), len(pred_shapes)
    ious = np.zeros((n_gt, n_pred), dtype=np.float32)
    for i, g in enumerate(gt_shapes):
        for j, p in enumerate(pred_shapes):
            if not g.intersects(p):
                continue
            inter = g.intersection(p).area
            union = g.area + p.area - inter
            if inter > 0 and union > 0:
                ious[i, j] = inter / union

    per_t: dict[float, tuple[int, int, int]] = {}
    matched_low: list[tuple[int, int, float]] = []
    for k, t in enumerate(AP_IOU_THRESHOLDS):
        matched_j: set[int] = set()
        pairs: list[tuple[int, int, float]] = []
        for i in range(n_gt):
            for j in range(n_pred):
                if j not in matched_j and ious[i, j] > t:
                    matched_j.add(j)
                    pairs.append((i, j, float(ious[i, j])))
                    break
        per_t[t] = (len(pairs), n_pred - len(matched_j), n_gt - len(pairs))
        if k == 0:
            matched_low = pairs
    return per_t, matched_low


def _boundary_pixels(mask: np.ndarray) -> np.ndarray:
    """1-pixel-thick boundary of a binary mask (pixels within 1.5 px of edge)."""
    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=bool)
    return mask.astype(bool) & (distance_transform_edt(mask) < 1.5)


def _symmetric_chamfer(pred_bd: np.ndarray, gt_bd: np.ndarray) -> float | None:
    """Mean symmetric chamfer distance (pixels) between two boundary masks."""
    if not pred_bd.any() or not gt_bd.any():
        return None
    d1 = float(distance_transform_edt(~pred_bd)[gt_bd].mean())
    d2 = float(distance_transform_edt(~gt_bd)[pred_bd].mean())
    return 0.5 * (d1 + d2)


class EvaluationAccumulator:
    """Shared FTP scoring state, updated from class maps on the GT grid.

    Training uses pixel metrics and optionally connected-component objects.
    Full evaluation additionally enables watershed and polygon metrics.
    Original FTP matching, thresholds and aggregation are reused.
    """

    def __init__(
        self, device, *, objects=True, watershed=True, polygons=True,
        h_min=2.0, iou_threshold=0.5, gsd_m=3.0, per_class=False,
    ):
        self.objects = objects
        self.watershed = watershed
        self.polygons = polygons
        self.h_min = h_min
        self.iou_threshold = iou_threshold
        self.gsd_m = gsd_m
        self.metrics = MetricCollection([
            JaccardIndex(task="multiclass", average="none", num_classes=2, ignore_index=3),
            Precision(task="multiclass", average="none", num_classes=2, ignore_index=3),
            Recall(task="multiclass", average="none", num_classes=2, ignore_index=3),
        ]).to(device)
        self.confusion = (
            torch.zeros((3, 3), dtype=torch.long, device=device) if per_class else None
        )
        self.obj_pix = [0, 0, 0]
        self.obj_ws = [0, 0, 0]
        self.counts = {t: [0, 0, 0] for t in AP_IOU_THRESHOLDS}
        self.matched_ious = []
        self.chamfer_px = []
        self.poly_deltas = []

    @torch.no_grad()
    def update(self, prediction, mask):
        """Accumulate BHW predictions and masks, including ignore label 3."""
        if mask.ndim == 4 and mask.shape[1] == 1:
            mask = mask[:, 0]
        mask = mask.long()
        prediction = prediction.long()
        mask_eval = mask.clone()
        mask_eval[mask_eval == 2] = 0
        self.metrics.update((prediction == 1).long(), mask_eval)
        if self.confusion is not None:
            valid = (mask >= 0) & (mask < 3)
            indices = 3 * mask[valid] + prediction[valid]
            self.confusion += torch.bincount(indices, minlength=9).reshape(3, 3)
        if self.objects:
            for seg_np, gt_np in zip(
                prediction.cpu().numpy().astype(np.uint8),
                mask_eval.cpu().numpy().astype(np.uint8),
            ):
                self._update_objects(seg_np, gt_np)

    def _update_objects(self, seg_np, gt_np):
        """Use the original FTP matching pipeline on one patch."""
        # Object metrics from connected components of the predicted field class.
        tps, fps, fns = get_object_level_metrics(
            gt_np, (seg_np == 1).astype(np.uint8), iou_threshold=self.iou_threshold
        )
        self.obj_pix[0] += tps
        self.obj_pix[1] += fps
        self.obj_pix[2] += fns

        if self.watershed:
            boundary = (seg_np == 2).astype(np.uint8)
            dist = distance_transform_edt(boundary == 0).astype(np.float32)
            inst = watershed_instances(seg_np, dist, h_min=self.h_min)
            pred_bin = (inst > 0).astype(np.uint8)
            tps, fps, fns = get_object_level_metrics(gt_np, pred_bin, iou_threshold=self.iou_threshold)
            self.obj_ws[0] += tps
            self.obj_ws[1] += fps
            self.obj_ws[2] += fns
        else:
            pred_bin = (seg_np == 1).astype(np.uint8)

        if not self.polygons:
            return

        # Polygon-level PQ / AP / count delta / boundary error.
        gt_shapes = _extract_shapes((gt_np == 1).astype(np.uint8))
        pred_shapes = _extract_shapes(pred_bin)
        self.poly_deltas.append(abs(len(pred_shapes) - len(gt_shapes)))
        per_t, matched_low = _match_shapes(gt_shapes, pred_shapes)
        for t, (tp, fp, fn) in per_t.items():
            self.counts[t][0] += tp
            self.counts[t][1] += fp
            self.counts[t][2] += fn
        self.matched_ious.extend(iou for _, _, iou in matched_low)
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
                self.chamfer_px.append(c)

    def compute(self):
        """Return full FTP metrics for test/evaluation CSVs."""
        return _aggregate(
            self.metrics, self.obj_pix, self.obj_ws, self.counts,
            self.matched_ious, self.chamfer_px, self.poly_deltas,
            self.gsd_m, self.watershed,
        )

    def compute_training(self):
        """Return existing training history keys using shared FTP metrics."""
        pixel = _field_pixel_scores(self.metrics)
        iou = pixel["pixel_level_iou"]
        m = self.confusion.float()
        tp = m.diag()
        union = m.sum(0) + m.sum(1) - tp
        present = union > 0
        class_iou = (tp / union.clamp_min(1)).masked_fill(~present, float("nan"))
        class_f1 = (2 * tp / (union + tp).clamp_min(1)).masked_fill(~present, float("nan"))
        out = {
            "pixel_iou": iou,
            "pixel_precision": pixel["pixel_level_precision"],
            "pixel_recall": pixel["pixel_level_recall"],
            "pixel_f1": 2 * iou / (1 + iou),
            "miou": class_iou[present].mean().item(),
            "f1": class_f1[present].mean().item(),
            "iou_per_class": class_iou.tolist(),
            "f1_per_class": class_f1.tolist(),
        }
        if self.objects:
            p, r, f = _f1(*self.obj_pix)
            out.update(object_precision=p, object_recall=r, object_f1=f)
        return out


@torch.inference_mode()
def evaluate_dataset(
    dataset, probability_fn, device, country, num_workers, watershed, h_min,
    iou_threshold=0.5, *, gsd_m=3.0,
):
    """Score any dataset and inference callback with the same FTP evaluator.

    The callback receives (batch, mask) and returns BCHW probabilities on
    the original mask grid. It owns model-specific inference/preprocessing.
    """
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True,
    )
    accumulator = EvaluationAccumulator(
        device, watershed=watershed, h_min=h_min,
        iou_threshold=iou_threshold, gsd_m=gsd_m,
    )
    for batch in tqdm(loader, desc=country, leave=False):
        mask = batch["mask"].to(device).long()
        if mask.ndim == 4 and mask.shape[1] == 1:
            mask = mask[:, 0]
        probs = probability_fn(batch, mask)
        accumulator.update(probs.argmax(dim=1), mask)
    return accumulator.compute()


def evaluate_country(
    task: torch.nn.Module,
    device: torch.device,
    country: str,
    root: str,
    split: str,
    num_workers: int,
    tta: bool,
    watershed: bool,
    h_min: float,
    min_pad_size: int,
    backend: str,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    model = cast("torch.nn.Module", task.model)
    ds, scale = _make_dataset(country, root, split, backend)
    gsd_m = GSD_M[backend]

    def probability_fn(batch, mask):
        image = batch["image"].to(device) / scale
        image, _, h, w = pad_to_min(image, mask, min_size=min_pad_size)
        probs = predict_tta(model, image) if tta else predict(model, image)
        return probs[..., :h, :w]

    return evaluate_dataset(
        ds, probability_fn, device, country, num_workers, watershed, h_min,
        iou_threshold, gsd_m=gsd_m,
    )


def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, (2 * p * r / (p + r)) if (p + r) else 0.0


def _field_pixel_scores(metrics):
    """Extract the field-interior metrics from the shared binary collection."""
    res = metrics.compute()
    return {
        "pixel_level_iou": res["MulticlassJaccardIndex"][1].item(),
        "pixel_level_precision": res["MulticlassPrecision"][1].item(),
        "pixel_level_recall": res["MulticlassRecall"][1].item(),
    }


def _aggregate(
    metrics: MetricCollection,
    obj_pix: list[int],
    obj_ws: list[int],
    counts: dict[float, list[int]],
    matched_ious: list[float],
    chamfer_px: list[float],
    poly_deltas: list[int],
    gsd_m: float,
    watershed: bool,
) -> dict[str, float]:
    tps, fps, fns = counts[AP_IOU_THRESHOLDS[0]]
    _, _, rq = _f1(tps, fps, fns)
    sq = float(np.mean(matched_ious)) if matched_ious else 0.0
    ap = float(np.mean([_f1(*counts[t])[2] for t in AP_IOU_THRESHOLDS]))
    chamfer_m = np.array(chamfer_px, dtype=np.float64) * gsd_m

    pp, pr, pf = _f1(*obj_pix)
    out = {
        "n_patches": len(poly_deltas),
        **_field_pixel_scores(metrics),
        "object_pix_precision": pp,
        "object_pix_recall": pr,
        "object_pix_f1": pf,
        "pq_sq": sq,
        "pq_rq": rq,
        "pq": sq * rq,
        "ap_5_95": ap,
        "polygon_count_delta_mean": float(np.mean(poly_deltas)) if poly_deltas else 0.0,
        "polygon_count_delta_median": float(np.median(poly_deltas)) if poly_deltas else 0.0,
        "boundary_error_m_mean": float(chamfer_m.mean()) if chamfer_m.size else float("nan"),
        "boundary_error_m_p95": float(np.percentile(chamfer_m, 95))
        if chamfer_m.size
        else float("nan"),
    }
    if watershed:
        wp, wr, wf = _f1(*obj_ws)
        out["object_ws_precision"] = wp
        out["object_ws_recall"] = wr
        out["object_ws_f1"] = wf
    return out


def evaluate_checkpoint(
    ckpt: str | Path,
    out: str | Path,
    countries: tuple[str, ...],
    *,
    root: str = "data",
    split: str = "test",
    num_workers: int = 8,
    tta: bool = True,
    watershed: bool = True,
    h_min: float = 2.0,
    min_pad_size: int = 512,
    backend: str = "planet",
    gpu: int = 0,
) -> Path:
    """Evaluate ``ckpt`` over ``countries`` and write one CSV row per country."""
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() and gpu >= 0 else "cpu")
    task = load_task(ckpt, device)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        f.write(",".join(CSV_COLUMNS) + "\n")
        for country in countries:
            print(f"=== {country} ({split}) ===")
            m = evaluate_country(
                task,
                device,
                country,
                root,
                split,
                num_workers,
                tta,
                watershed,
                h_min,
                min_pad_size,
                backend,
            )
            row = [str(ckpt), country] + [
                f"{m.get(c, float('nan')):.6f}"
                if isinstance(m.get(c), float)
                else str(m.get(c, ""))
                for c in CSV_COLUMNS[2:]
            ]
            f.write(",".join(row) + "\n")
            f.flush()
            print(
                f"  IoU={m['pixel_level_iou']:.4f} PQ={m['pq']:.4f} "
                f"obj_F1={m.get('object_ws_f1', m['object_pix_f1']):.4f}"
            )
    return out
