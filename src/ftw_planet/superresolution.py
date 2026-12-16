"""FTW: 10 m Sentinel-2, 4x SR, then alignment to the FTP footprint."""
from pathlib import Path
import numpy as np
import torch
import rasterio as rio
from rasterio.warp import reproject, Resampling

from pathlib import Path
import numpy as np
import torch
import rasterio
from ftw_planet.superresolution import process_s2, _lr_grid, _lr_crs
import matplotlib.pyplot as plt
from functools import lru_cache
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from rasterio.warp import reproject, Resampling

SEG_IGNORE_INDEX = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODELS = {
    'LDSRS2': ('RS-SR-LTDF/resolve/main/NonReference_RGBN_x4', 'ldsrs2'),
    'SEN2SRLITE': ('sen2sr/resolve/main/SEN2SRLite/NonReference_RGBN_x4', 'sen2srlite'),
    'SEN2SR': ('sen2sr/resolve/main/SEN2SR/NonReference_RGBN_x4', 'sen2sr'),
}

SR_PREPROCESSING = "ftp_s2_10m_x4_exact_extent_v7"
TARGET_GSD = 10.0
SR_FACTOR = 4

# Steps:
# 1. Resample Sentinel-2 to 10 m resolution covering FTP extent 
# 2. Super-resolve resampled Sentinel-2 images to 2.5 m
# 3. Align the 2.5 m resolution SR image with the FTP labels

def load_sr_model(model_name='LDSRS2', out_dir='models', device=DEVICE):
    import mlstac
    remote, _ = MODELS[model_name]
    path = Path(out_dir) / (model_name + '_RGBN')
    if not (path / 'mlm.json').exists():
        mlstac.download(file=f'https://huggingface.co/tacofoundation/{remote}/mlm.json', output_dir=str(path))
    return mlstac.load(str(path)).compiled_model(device=device).to(device).eval()


def make_ftp_dataset(country, split='test', root='data', s2_root=None):
    from ftw_planet.datasets import FTWPlanet, FTWPlanetFusion
    from ftw_tools.training.datasets import FTW
    planet = FTWPlanet(root=str(root), countries=[country], split=split, transforms=None, load_boundaries=True)
    s2 = FTW(root=str(s2_root or Path(root)/'ftw'), countries=[country], split=split, transforms=None, load_boundaries=True, temporal_options='stacked')
    return FTWPlanetFusion(planet=planet, s2=s2, transforms=None)


def sample_paths(fusion, index):
    pi, si = fusion.pairs[index]
    record = fusion.planet.records[pi]
    files = fusion.s2.filenames[si]
    return str(record['country']), str(record['patch_id']), {w: Path(files[w]) for w in ('window_a', 'window_b')}


def _lr_crs(src, ref):
    """Use a metric projected grid, falling back to the FTP CRS."""
    if not src.crs or not ref.crs:
        raise ValueError(f"Missing CRS: S2={src.crs}, FTP={ref.crs}")
    if src.crs.is_projected:
        return src.crs
    if ref.crs.is_projected:
        return ref.crs
    raise ValueError("Neither S2 nor FTP has a projected CRS.")


from rasterio.warp import transform_bounds, reproject, Resampling
from rasterio.transform import from_bounds


def _lr_grid(src, ref):
    """Create a 10 m grid matching the FTP extent."""
    crs = _lr_crs(src, ref)
    left, bottom, right, top = transform_bounds(
        ref.crs, crs, *ref.bounds
    )
    w = max(1, round((right - left) / TARGET_GSD))
    h = max(1, round((top - bottom) / TARGET_GSD))
    transform = from_bounds(left, bottom, right, top, w, h)

    return h, w, transform


def process_s2(path, reference_path, device=DEVICE):
    """Resample Sentinel-2 to 10 m over the FTP extent."""
    with rio.open(path) as src, rio.open(reference_path) as ref:
        h, w, transform = _lr_grid(src, ref)

        lr = np.zeros((src.count, h, w), dtype=np.float32)

        reproject(
            source=src.read().astype(np.float32),
            destination=lr,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=_lr_crs(src, ref),
            dst_nodata=0,
            resampling=Resampling.bilinear,
        )

    return torch.nan_to_num(
        torch.from_numpy(lr) / 10000.,
        nan=0., posinf=0., neginf=0.
    ).to(device)


@torch.inference_mode()
def predict_sr(model, lr, overlap=8, patch_size=128):
    """Super-resolve the LR image."""
    import sen2sr
    import torch.nn.functional as F
    c, h, w = lr.shape

    # Determine square size, rounded up to a multiple of patch_size.
    size = (
        (max(h, w) + patch_size - 1) // patch_size
    ) * patch_size

    # Pad the right and bottom edges.
    pad_h = size - h
    pad_w = size - w

    lr_padded = F.pad(
        lr.unsqueeze(0),
        (0, pad_w, 0, pad_h),
        mode="replicate",
    ).squeeze(0)

    # Super-resolution using the official inference function.
    sr = sen2sr.predict_large(
        model=model,
        X=lr_padded,
        overlap=overlap,
    )

    # Remove padding at the super-resolved resolution.
    sr = sr[:, :h * SR_FACTOR, :w * SR_FACTOR]

    return sr.detach().float().cpu()


def align_sr(sr, path, reference_path):
    """Align SR to the exact reference label grid."""
    from affine import Affine

    with rio.open(path) as src, rio.open(reference_path) as ref:
        _, _, transform = _lr_grid(src, ref)
        native_transform = transform * Affine.scale(1 / SR_FACTOR)

        data = sr.detach().float().cpu().numpy()

        aligned = np.zeros(
            (data.shape[0], ref.height, ref.width),
            dtype=np.float32,
        )

        reproject(
            source=data,
            destination=aligned,
            src_transform=native_transform,
            src_crs=_lr_crs(src, ref),
            dst_transform=ref.transform,
            dst_crs=ref.crs,
            dst_nodata=0,
            resampling=Resampling.bilinear,
        )

    return torch.from_numpy(aligned)

def save_sr_geotiff(sr, path, out, reference_path):
    """Save SR at the exact reference label extent and resolution."""
    aligned = align_sr(sr, path, reference_path)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.tif")

    with rio.open(path) as src, rio.open(reference_path) as ref:
        dn = aligned.mul(10000).numpy()

        with rio.open(
            tmp,
            "w",
            driver="GTiff",
            count=dn.shape[0],
            height=ref.height,
            width=ref.width,
            dtype="float32",
            crs=ref.crs,
            transform=ref.transform,
            compress="zstd",
            zstd_level=9,
            predictor=3,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            interleave="band",
        ) as dst:
            dst.write(dn)
            dst.descriptions = src.descriptions
            dst.update_tags(
                sr_preprocessing=SR_PREPROCESSING,
                units="digital_numbers",
                sr_input_gsd=TARGET_GSD,
                sr_factor=SR_FACTOR,
            )

    tmp.replace(out)
    return out


def run_ftp_sample(fusion, index=0, model=None, model_name='SEN2SRLITE',
                   output_root='data', save=True, device=DEVICE):
    country, patch_id, paths = sample_paths(fusion, index)
    if model is None:
        model = load_sr_model(model_name, device=device)
    result = dict(country=country, patch_id=patch_id, windows={})
    reference_path = fusion.planet.records[fusion.pairs[index][0]]["label"]
    for window, path in paths.items():
        lr = process_s2(path, reference_path, device)
        sr = predict_sr(model, lr)
        out = Path(output_root)/MODELS[model_name][1]/country/window/f'{patch_id}.tif'
        if save:
            save_sr_geotiff(sr, path, out, reference_path)
        result['windows'][window] = dict(lr=lr.cpu(), sr=sr, path=out if save else None)
    return result


def run_ftp_dataset(fusion, model=None, model_name='SEN2SRLITE', device=DEVICE,
                    output_root='data'):
    from tqdm.auto import tqdm
    if model is None:
        model = load_sr_model(model_name, device=device)
    for index in tqdm(range(len(fusion)), desc=model_name):
        run_ftp_sample(fusion, index, model, model_name, output_root, device=device)


def visualize_ftp_sample(
    result,
    brightness=3.,
    show=True,
):
    """Plot native LR and native SR before final geographic alignment."""

    import matplotlib.pyplot as plt
    import torch.nn.functional as F

    fig, axes = plt.subplots(
        2, 4,
        figsize=(16, 8),
        squeeze=False,
    )

    for row, (window, item) in enumerate(result["windows"].items()):

        lr_title = "S2 input (10 m)"
        sr_title = "Native SR (2.5 m)"

        for col, (key, title) in enumerate(
            (("lr", lr_title), ("sr", sr_title))
        ):
            x = item[key].detach().float().cpu()

            # RGB
            axes[row, col].imshow(
                (x[:3] * brightness).clamp(0, 1).permute(1, 2, 0),
                interpolation="nearest",
            )
            axes[row, col].set_title(f"{window}: {title} RGB")

            # NIR
            axes[row, col + 2].imshow(
                x[3],
                cmap="gray",
                vmin=0,
                vmax=0.6,
                interpolation="nearest",
            )
            axes[row, col + 2].set_title(f"{window}: {title} NIR")

        for ax in axes[row]:
            ax.set_aspect("auto")
            ax.set_box_aspect(1)
            ax.axis("off")

    fig.suptitle(f"{result['country']} / {result['patch_id']}")
    fig.tight_layout()

    if show:
        plt.show()

    return fig


@lru_cache(maxsize=4)
def _sr_comparison_resources(
    checkpoint_path,
    backend,
    country,
    split,
    root,
    device,
):
    """Cache the SR segmentation model and dataset."""
    from ftw_planet.datasets import FTWPlanet
    from ftw_planet.inference import load_task

    dataset = FTWPlanet(
        root=root,
        countries=[country],
        split=split,
        transforms=None,
        load_boundaries=True,
        swap_order=False,
        sr_root=backend,
        prepare_sr=False
    )

    task = load_task(
        checkpoint_path,
        torch.device(device),
    )

    model = task.model.eval()

    return model, dataset

def read_aligned_image(
    path,
    reference_path,
    scale=10000.0,
):
    """Reproject imagery onto the FTP ground-truth grid."""

    with rasterio.open(reference_path) as ref:
        with rasterio.open(path) as src:

            image = np.zeros(
                (src.count, ref.height, ref.width),
                dtype=np.float32,
            )

            reproject(
                source=rasterio.band(
                    src, list(range(1, src.count + 1))
                ),
                destination=image,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=ref.transform,
                dst_crs=ref.crs,
                resampling=Resampling.bilinear,
            )

    return torch.from_numpy(image / scale)

@torch.no_grad()
def visualize_sr_comparison(
    batch_number=0,
    checkpoint_path=None,
    backend="sen2sr",
    country="austria",
    split="test",
    root="data",
    device=DEVICE,
    batch_size=8,
    window="window_b",
    rgb_bands=(0, 1, 2),
    mask_ignored=True,
    min_pad_size=512,
    tta=True,
    reload=False,
    input_scale=10000.0,
    brightness=3.0,
    prepare_sr=False,
):
    """Visualize SR predictions and errors for a batch of FTP samples."""
    from ftw_planet.inference import pad_to_min, predict, predict_tta

    device = torch.device(device)

    if reload:
        _sr_comparison_resources.cache_clear()

    model, dataset = _sr_comparison_resources(
        str(Path(checkpoint_path).resolve()),
        backend,
        country,
        split,
        str(Path(root).resolve()),
        str(device),
    )
    

    start = batch_number * batch_size
    end = min(start + batch_size, len(dataset))

    indices = list(range(start, end))
    n_samples = len(indices)

    if prepare_sr:
        records = [dataset.records[i] for i in indices]
        dataset._prepare_sr_dataset(records=records)

    colors = [
        "#252525",  # 0: True negative
        "#4CAF50",  # 1: True positive
        "#FFB000",  # 2: Correct boundary
        "#E53935",  # 3: False positive
        "#2196F3",  # 4: False negative
        "#9E9E9E",  # 5: Boundary/background confusion
        "#FFFFFF",  # 6: Ignored pixels
    ]

    cmap = ListedColormap(colors)

    norm = BoundaryNorm(
        np.arange(-0.5, len(colors) + 0.5, 1),
        cmap.N,
    )

    def make_error_map(pred, gt):

        error_map = torch.full_like(gt, 5)
        valid = gt != SEG_IGNORE_INDEX

        error_map[
            valid & (gt == 0) & (pred == 0)
        ] = 0

        error_map[
            valid & (gt == 1) & (pred == 1)
        ] = 1

        error_map[
            valid & (gt == 2) & (pred == 2)
        ] = 2

        error_map[
            valid & (gt != 1) & (pred == 1)
        ] = 3

        error_map[
            valid & (gt == 1) & (pred != 1)
        ] = 4

        if mask_ignored:
            error_map[~valid] = 6
        else:
            error_map[~valid] = pred[~valid]

        return error_map

    titles = [
        "PlanetScope",
        "Sentinel-2 (SR input)",
        backend.upper(),
        "Ground truth",
        f"{backend.upper()} prediction errors",
    ]

    ncols = len(titles)

    fig, axes = plt.subplots(
        n_samples,
        ncols,
        figsize=(3 * ncols, 3 * n_samples),
        squeeze=False,
    )

    def to_rgb(image):
        rgb = image[list(rgb_bands)].permute(1, 2, 0).numpy()
        return np.clip(rgb * brightness, 0, 1)

    for row_index, index in enumerate(indices):

        sample = dataset[index]
        record = dataset.records[index]

        image = sample["image"].float().cpu()
        gt = sample["mask"].long().cpu()
        if image.shape[-2:] != gt.shape[-2:]:
            raise ValueError("Dataset must align native SR to the FTP label grid before segmentation.")

        x = (image / input_scale)[None].to(device)
        y = gt[None].to(device)

        x, y, h, w = pad_to_min(
            x,
            y,
            min_size=min_pad_size,
        )

        probs = (
            predict_tta(model, x)
            if tta
            else predict(model, x)
        )

        pred = (
            probs[..., :h, :w]
            .argmax(dim=1)[0]
            .cpu()
        )

        lr_path = (
            Path(root)
            / "ftw"
            / record["country"]
            / "s2_images"
            / window
            / f'{record["patch_id"]}.tif'
        )

        s2 = process_s2(lr_path, record["label"], device="cpu")
        s2_shape = s2.shape[-2:]
        with rasterio.open(lr_path) as src, rasterio.open(record["label"]) as ref:
            _, _, transform = _lr_grid(src, ref)
            display = np.zeros((s2.shape[0], ref.height, ref.width), dtype=np.float32)
            reproject(source=s2.numpy(), destination=display,
                      src_transform=transform, src_crs=_lr_crs(src, ref),
                      dst_transform=ref.transform, dst_crs=ref.crs,
                      resampling=Resampling.nearest)
        s2 = torch.from_numpy(display)
        ps = read_aligned_image(record[window], record["label"])
        with rasterio.open(dataset._sr_path(record, window)) as sr_src:
            sr = torch.from_numpy(sr_src.read().astype(np.float32) / input_scale)
        height, width = gt.shape[-2:]
        ps, s2 = (v[..., :height, :width] for v in (ps, s2))


        gt_display = gt.clone()
        gt_display[gt == SEG_IGNORE_INDEX] = 6

        error_map = make_error_map(
            pred,
            gt,
        )

        axes[row_index, 0].imshow(to_rgb(ps), interpolation="nearest")
        axes[row_index, 1].imshow(to_rgb(s2), interpolation="nearest")
        axes[row_index, 2].imshow(to_rgb(sr), interpolation="nearest")

        axes[row_index, 3].imshow(
            gt_display,
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
        )

        axes[row_index, 4].imshow(
            error_map,
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
        )

        for col_index, ax in enumerate(axes[row_index]):

            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("auto")
            ax.set_box_aspect(1)

            for spine in ax.spines.values():
                spine.set_visible(False)

            shape = s2_shape if col_index == 1 else (ps, s2, sr, gt, pred)[col_index].shape[-2:]
            ax.set_xlabel(f"{shape[0]} × {shape[1]} pixels")
            if row_index == 0:
                ax.set_title(
                    titles[col_index],
                    fontsize=12,
                    fontweight="bold",
                )

        axes[row_index, 0].set_ylabel(
            f"Sample {index}",
            fontsize=11,
            fontweight="bold",
        )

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
        f"{country.capitalize()} | "
        f"{backend.upper()} | "
        f"{split.capitalize()} batch {batch_number} "
        f"({n_samples} samples)",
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