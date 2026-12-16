"""FTW-Planet dataset: paired PlanetScope SR windows + FTW 3-class label.

Reads the GeoParquet index at ``<root>/planet/index.parquet`` and derives
train/val/test splits by joining ``patch_id`` against FTW's
``chips_<country>.parquet``.
"""

import os
from collections.abc import Callable, Sequence
from typing import Any

from tqdm import tqdm
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
import torch
from torchgeo.datasets import NonGeoDataset

from torch.utils.data import Dataset
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

PLANET_CHANNELS = 8
PLANET_SR_SCALE = 10000.0  # PlanetScope SR DN -> reflectance
S2_SCALE = 3000.0
    

class FTWPlanet(NonGeoDataset):
    """PlanetScope variant of the FTW dataset."""

    valid_splits = ("train", "val", "test")

    def __init__(
        self,
        root: str = "data",
        countries: Sequence[str] | str | None = None,
        split: str = "train",
        transforms: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        load_boundaries: bool = True,
        usable_only: bool = True,
        swap_order: bool = False,
        sr_root: str = None,
        prepare_sr: bool = True
    ) -> None:
        if countries is None:
            raise ValueError("Specify countries to load")
        if isinstance(countries, str):
            countries = [countries]
        countries = [c.lower() for c in countries]
        assert split in self.valid_splits, f"bad split {split}"

        self.root = root
        self.split = split
        self.transforms = transforms
        self.load_boundaries = load_boundaries
        self.swap_order = swap_order

        planet_root = os.path.join(root, "planet")
        ftw_root = os.path.join(root, "ftw")

        self.sr_root = None
        self.sr_model_name = None

        if sr_root:
            self.sr_model_name = sr_root.upper()
            self.sr_root = Path(root) / sr_root.lower()

        idx = gpd.read_parquet(os.path.join(planet_root, "index.parquet"))
        idx = idx[idx["country"].isin(countries)].copy()
        if usable_only:
            idx = idx[idx["usable_pair"] == True]  # noqa: E712
        idx["patch_id"] = idx["patch_id"].astype(str)

        # Join split assignment from the official FTW chips parquet. aoi_id is
        # int for some countries and str for others, so coerce both sides.
        frames = []
        for country in countries:
            chips = gpd.read_parquet(os.path.join(ftw_root, country, f"chips_{country}.parquet"))
            chips = chips[chips["split"] == split][["aoi_id"]].rename(
                columns={"aoi_id": "patch_id"}
            )
            chips["patch_id"] = chips["patch_id"].astype(str)
            chips["country"] = country
            frames.append(idx.merge(chips, on=["country", "patch_id"], how="inner"))
        merged = pd.concat(frames, ignore_index=True) if frames else idx.iloc[0:0]

        records = merged.to_dict(orient="records")

        for r in records:
            for path in ["image_a_path", "image_b_path", "label_path"]:
                components = r[path].split("/")
                window_name = components.pop(-2)
                window_name = window_name[:-1] if window_name.endswith("labels") else window_name
                components[-1] = f"{components[-1].split('.')[0]}.{window_name}.tif"
                r[path] = "/".join(components)

        self.records: list[dict[str, str]] = [
            {
                "country": r["country"],
                "patch_id": r["patch_id"],
                "window_a": os.path.join(planet_root, r["image_a_path"]),
                "window_b": os.path.join(planet_root, r["image_b_path"]),
                "label": os.path.join(planet_root, r["label_path"]),
            }
            for r in records
        ]

        #self.records = self.records[:8]  # Existing test subset; remove for full dataset.
        if self.sr_root is not None and prepare_sr:
            self._prepare_sr_dataset()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        r = self.records[index]

        if self.sr_root is None:
            with rasterio.open(r["window_a"]) as src:
                a = src.read().astype(np.float32)
            with rasterio.open(r["window_b"]) as src:
                b = src.read().astype(np.float32)

        else:
            # Super-resolved Sentinel-2 digital numbers (same scale as PlanetScope).
            a = self._read_sr_image(r, "window_a")
            b = self._read_sr_image(r, "window_b")  

        with rasterio.open(r["label"]) as src:
            lbl = src.read(1).astype(np.int64)   

        # Source tifs occasionally differ by 1 px in H/W from reprojection
        # rounding; clip to the common min so the stack lines up.
        h = min(a.shape[1], b.shape[1], lbl.shape[0])
        w = min(a.shape[2], b.shape[2], lbl.shape[1])
        a, b, lbl = a[:, :h, :w], b[:, :h, :w], lbl[:h, :w] 
        
        # Window B first then A, matching the stock FTW channel order. With
        # swap_order, use [A, B] instead per-sample (p=0.5).
        if self.swap_order and np.random.rand() < 0.5:
            image = np.concatenate([a, b], axis=0)
        else:
            image = np.concatenate([b, a], axis=0)

        sample: dict[str, Any] = {
            "image": torch.from_numpy(image),
            "mask": torch.from_numpy(lbl if self.load_boundaries else (lbl > 0).astype(np.int64)),
            "country": r["country"],
        }
        if self.transforms is not None:
            sample = self.transforms(sample)
        return sample

    def _read_sr_image(self, record, window):
        """Read cached FTP-aligned SR digital numbers directly."""
        with rasterio.open(self._sr_path(record, window)) as src:
            return src.read().astype(np.float32)

    def _sr_path(self, record, window):
        """Return the FTP-aligned SR GeoTIFF path."""
        return (self.sr_root / record["country"] / window / f'{record["patch_id"]}.tif')

    def _prepare_sr_dataset(self, records=None):
        """Generate and save SR files for the selected records."""
        from ftw_planet.superresolution import (
            DEVICE,
            load_sr_model,
            process_s2,
            predict_sr,
            save_sr_geotiff,
            SR_PREPROCESSING,
        )
        if records is None:
            records = self.records

        model = None
        for record in tqdm(records, desc=f"Preparing {self.sr_model_name}",):
            for window in ("window_a", "window_b"):
                out = self._sr_path(record, window)

                if out.is_file():
                    continue
                    
                if model is None:
                    model = load_sr_model(
                        model_name=self.sr_model_name,
                        device=DEVICE,
                    )

                lr_path = (
                    Path(self.root)
                    / "ftw"
                    / record["country"]
                    / "s2_images"
                    / window
                    / out.name
                )

                lr = process_s2(
                    lr_path,
                    reference_path=record["label"],
                    device=DEVICE,
                )
                sr = predict_sr(model, lr)
                save_sr_geotiff(
                    sr,
                    lr_path,
                    out,
                    record["label"],
                )



class FTWPlanetFusion(Dataset):
    """Fusion of existing PlanetScope and FTW S2 datasets."""

    def __init__(
        self,
        planet: FTWPlanet,
        s2: Any,
        transforms=None
    ):
        self.planet = planet
        self.s2 = s2
        self.transforms = transforms
        self.split = self.planet.split

        self.s2_index = {
            self._s2_key(filename): s2_key
            for s2_key, filename in enumerate(s2.filenames)
        }

        self.pairs = []
        for i, record in enumerate(planet.records):
            key = (record["country"], record["patch_id"])
            if key in self.s2_index:
                self.pairs.append((i, self.s2_index[key]))

        #self.pairs = self.pairs[: 500]  # Limit to 10000 pairs for testing; remove this line for full dataset

    def __len__(self):
        return len(self.pairs)

    def _s2_key(self, filename: dict) -> tuple[str, str]:
        """Return (country, patch_id) for an FTW S2 sample."""
        path = Path(filename["window_a"])
        parts = path.parts

        # Expected layout: .../ftw/<country>/s2_images/window_b/<id>.tif
        ftw_idx = parts.index("ftw")
        country = parts[ftw_idx + 1]
        patch_id = path.stem
        return country, patch_id

    def __getitem__(self, index, stats: bool = False):
        planet_idx, s2_idx = self.pairs[index]
        
        ps = self.planet[planet_idx]
        s2 = self.s2[s2_idx]

        ps_image = ps["image"].float() / PLANET_SR_SCALE
        s2_image = s2["image"].float() / S2_SCALE
        s2_image = torch.flip(s2_image, dims=[-2])

        s2_image = F.interpolate(
            s2_image.unsqueeze(0),
            size=ps["mask"].shape,
            mode="bilinear",
            align_corners=True,
        ).squeeze(0)

        #image = torch.cat([ps_image, s2_image], dim=0)
        sample = {
            "ps_image": ps_image,
            "s2_image": s2_image,
            "mask": ps["mask"],
            "country": ps["country"]
        }
        
        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample

def visualize_dataset(
    dataset_class=None,
    dataset_kwargs=None,
    dataset=None,
    batch_number=0,
    batch_size=4,
    window="window_b",
    rgb_bands=(0, 1, 2),
    brightness=3.0,
    alpha=0.4,
    image_scale=None,
    ignore_index=3,
):
    """Instantiate and visualize a dataset with ground-truth overlays.

    Supports samples containing:
        - image, mask
        - ps_image, s2_image, mask

    Returns:
        dataset, fig
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch

    dataset_kwargs = dict(dataset_kwargs or {})

    if dataset is None:
        if dataset_class is FTWPlanet:
            dataset_kwargs["prepare_sr"] = False

        dataset = dataset_class(**dataset_kwargs)

    start = batch_number * batch_size
    end = min(start + batch_size, len(dataset))

    indices = list(range(start, end))

    print(
        f"{type(dataset).__name__} | "
        f"Batch {batch_number} | "
        f"Samples {start}–{end - 1}"
    )

    if isinstance(dataset, FTWPlanet):
        if dataset.sr_root is not None:
            dataset._prepare_sr_dataset(
                records=[dataset.records[i] for i in indices]
            )

    elif isinstance(dataset, FTWPlanetFusion):
        if dataset.planet.sr_root is not None:
            records = [
                dataset.planet.records[dataset.pairs[i][0]]
                for i in indices
            ]
            dataset.planet._prepare_sr_dataset(records=records)

    colors = [
        "#252525",  # Background
        "#4CAF50",  # Field interior
        "#FFB000",  # Field boundary
        "#FFFFFF",  # Ignored
    ]

    cmap = ListedColormap(colors)
    norm = BoundaryNorm(
        [-0.5, 0.5, 1.5, 2.5, 3.5],
        cmap.N,
    )

    def get_images(sample):
        images = []

        if "ps_image" in sample:
            images.append(
                ("PlanetScope", sample["ps_image"], 1.0)
            )

        if "s2_image" in sample:
            images.append(
                ("Sentinel-2", sample["s2_image"], 1.0)
            )

        if not images and "image" in sample:
            if isinstance(dataset, FTWPlanet):
                name = dataset.sr_model_name or "PlanetScope"
                scale = PLANET_SR_SCALE
            else:
                name = "Image"
                scale = S2_SCALE

            if image_scale is not None:
                scale = image_scale

            images.append((name, sample["image"], scale))

        if not images:
            raise KeyError("No supported image keys found.")

        outputs = []

        for name, image, scale in images:
            image = torch.as_tensor(image).detach().float().cpu()
            image = image / scale

            if image.shape[0] == 8:
                # Temporal channel order: B followed by A.
                if window in ("window_b", "both"):
                    outputs.append(
                        (f"{name} B", image[:4])
                    )

                if window in ("window_a", "both"):
                    outputs.append(
                        (f"{name} A", image[4:8])
                    )
            else:
                outputs.append((name, image))

        return outputs

    def to_rgb(image):
        rgb = image[list(rgb_bands)]
        rgb = rgb.permute(1, 2, 0).numpy()
        return np.clip(rgb * brightness, 0, 1)

    samples = [dataset[i] for i in indices]

    n_samples = len(samples)
    n_images = len(get_images(samples[0]))
    ncols = 2 * n_images + 1

    fig, axes = plt.subplots(
        n_samples,
        ncols,
        figsize=(3.5 * ncols, 3.5 * n_samples),
        squeeze=False,
    )

    for row_index, (index, sample) in enumerate(
        zip(indices, samples)
    ):
        images = get_images(sample)
        mask = torch.as_tensor(sample["mask"]).long().cpu()

        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask.squeeze(0)

        mask_display = mask.clone()
        mask_display[mask == ignore_index] = 3

        overlay = np.ma.masked_where(
            (mask.numpy() == 0)
            | (mask.numpy() == ignore_index),
            mask.numpy(),
        )

        for col_index, (name, image) in enumerate(images):
            rgb = to_rgb(image)

            axes[row_index, col_index].imshow(
                rgb,
                interpolation="nearest",
            )

            axes[row_index, col_index].set_xlabel(
                f"{image.shape[-2]} × "
                f"{image.shape[-1]} pixels"
            )

            if row_index == 0:
                axes[row_index, col_index].set_title(
                    name,
                    fontweight="bold",
                )

            overlay_col = n_images + 1 + col_index

            # Resize only for visualization when grids differ.
            if image.shape[-2:] != mask.shape[-2:]:
                aligned = F.interpolate(
                    image.unsqueeze(0),
                    size=mask.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            else:
                aligned = image

            axes[row_index, overlay_col].imshow(
                to_rgb(aligned),
                interpolation="nearest",
            )

            axes[row_index, overlay_col].imshow(
                overlay,
                cmap=cmap,
                norm=norm,
                alpha=alpha,
                interpolation="nearest",
            )

            if row_index == 0:
                axes[row_index, overlay_col].set_title(
                    f"{name} + GT",
                    fontweight="bold",
                )

        axes[row_index, n_images].imshow(
            mask_display.numpy(),
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
        )

        axes[row_index, n_images].set_xlabel(
            f"{mask.shape[-2]} × "
            f"{mask.shape[-1]} pixels"
        )

        if row_index == 0:
            axes[row_index, n_images].set_title(
                "Ground truth",
                fontweight="bold",
            )

        country = sample.get("country", "")

        axes[row_index, 0].set_ylabel(
            f"Sample {index}\n{country}",
            fontweight="bold",
        )

        for ax in axes[row_index]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("auto")
            ax.set_box_aspect(1)

            for spine in ax.spines.values():
                spine.set_visible(False)

    handles = [
        Patch(facecolor=colors[0], label="Background"),
        Patch(facecolor=colors[1], label="Field interior"),
        Patch(facecolor=colors[2], label="Field boundary"),
        Patch(
            facecolor=colors[3],
            edgecolor="gray",
            label="Ignored",
        ),
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
    )

    fig.suptitle(
        f"{type(dataset).__name__} | "
        f"Batch {batch_number} | "
        f"{n_samples} samples",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout(
        pad=0.5,
        h_pad=1.0,
        w_pad=0.5,
        rect=[0, 0.05, 1, 0.96],
    )

    plt.show()

    return dataset, fig