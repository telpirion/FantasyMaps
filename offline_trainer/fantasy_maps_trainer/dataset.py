"""Dataset preparation and PyTorch Dataset for Fantasy Maps grid-cell detection."""

from dataclasses import dataclass
import json
import os
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from fantasy_maps.image import extract, shards
from fantasy_maps.image.image_metadata import ImageMetadata

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
DIMS_PATTERN = re.compile(r"\.(\d+)[xX](\d+)\.")
SHARD_PATTERN = re.compile(r"\.\d+_\d+\.\d+[xX]\d+\.")

ID2LABEL = {0: "cell"}
LABEL2ID = {"cell": 0}


@dataclass
class PreparedSample:
    """A single (possibly sharded) map image with COCO-format cell bounding boxes."""

    image_id: int
    image_path: str
    parent_key: str
    width: int
    height: int
    columns: int
    rows: int
    bboxes_coco: List[List[float]]  # [[x, y, w, h], ...] in pixels
    areas: List[float]
    category_ids: List[int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_id": self.image_id,
            "image_path": self.image_path,
            "parent_key": self.parent_key,
            "width": self.width,
            "height": self.height,
            "columns": self.columns,
            "rows": self.rows,
            "bboxes_coco": self.bboxes_coco,
            "areas": self.areas,
            "category_ids": self.category_ids,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PreparedSample":
        return cls(**data)


def parse_grid_dims_from_filename(filename: str) -> Optional[Tuple[int, int]]:
    """Extracts ``(cols, rows)`` from ``<name>.<cols>x<rows>.<ext>``."""
    matches = DIMS_PATTERN.findall(filename)
    if not matches:
        return None
    cols_str, rows_str = matches[-1]
    cols, rows = int(cols_str), int(rows_str)
    if cols <= 0 or rows <= 0:
        return None
    return (cols, rows)


def _metadata_to_coco_boxes(
    meta: ImageMetadata,
    *,
    include_edges: bool = True,
    border_px: int = 1,
) -> Tuple[List[List[float]], List[float], List[int]]:
    """Converts normalized ``ImageMetadata`` bboxes into pixel COCO ``[x, y, w, h]``."""
    norm_bboxes = extract.compute_bboxes(
        img_metadata=meta, include_edges=include_edges, border_px=border_px
    )
    coco_boxes: List[List[float]] = []
    areas: List[float] = []
    categories: List[int] = []

    for b in norm_bboxes:
        x1 = max(0.0, b.x_min * meta.width)
        y1 = max(0.0, b.y_min * meta.height)
        x2 = min(float(meta.width), b.x_max * meta.width)
        y2 = min(float(meta.height), b.y_max * meta.height)
        bw = x2 - x1
        bh = y2 - y1
        if bw < 2.0 or bh < 2.0:
            continue
        coco_boxes.append([round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)])
        areas.append(round(bw * bh, 2))
        categories.append(0)

    return coco_boxes, areas, categories


def prepare_dataset_manifest(
    *,
    images_dir: str,
    shards_dir: str,
    manifest_path: str,
    shard_cols: int = 10,
    shard_rows: int = 10,
    max_shards_per_image: int = 4,
    sharding_mode: str = "grid",
    include_edges: bool = True,
    max_images: int = 0,
    seed: int = 42,
    skip_existing_shards: bool = True,
) -> List[PreparedSample]:
    """Scans local Fantasy Maps images, shards large maps cleanly, and writes a JSON manifest.

    Uses ``shard_cols x shard_rows`` (default 10x10 = 100 cells) so each
    training sample stays within DETR / RT-DETR's object query budget.
    """
    os.makedirs(shards_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)

    filenames = sorted(
        f
        for f in os.listdir(images_dir)
        if f.lower().endswith(IMAGE_EXTENSIONS) and not f.startswith(".")
    )

    samples: List[PreparedSample] = []
    image_id = 0
    processed_parents = 0

    for fname in filenames:
        if skip_existing_shards and SHARD_PATTERN.search(fname):
            # Avoid double-counting pre-sharded files when parent maps exist
            continue

        dims = parse_grid_dims_from_filename(fname)
        if dims is None:
            continue

        full_path = os.path.join(images_dir, fname)
        width, height = extract.get_image_width_and_height(full_path)
        if width <= 0 or height <= 0:
            continue

        cols, rows = extract.infer_grid_orientation(width, height, dims[0], dims[1])
        parent_key = os.path.splitext(fname)[0]

        parent_meta = ImageMetadata(
            url="",
            rid=parent_key,
            title=parent_key,
            path=full_path,
            width=width,
            height=height,
            columns=cols,
            rows=rows,
            uid=parent_key,
        )

        # Shard if the map exceeds shard_cols or shard_rows
        shard_coords = shards.compute_shard_coordinates(
            img_metadata=parent_meta,
            num_shards=max_shards_per_image,
            shard_cols=shard_cols,
            shard_rows=shard_rows,
            mode=sharding_mode,
            seed=seed + processed_parents,
            overlap_edges=True,
        )

        if shard_coords:
            for x_min, y_min, x_max, y_max, s_cols, s_rows in shard_coords:
                shard_meta = shards.create_shard(
                    x_min=x_min,
                    y_min=y_min,
                    x_max=x_max,
                    y_max=y_max,
                    cols=s_cols,
                    rows=s_rows,
                    parent_img=parent_meta,
                    output_dir=shards_dir,
                )
                if shard_meta is None:
                    continue
                boxes, areas, cats = _metadata_to_coco_boxes(
                    shard_meta, include_edges=include_edges
                )
                if not boxes:
                    continue
                samples.append(
                    PreparedSample(
                        image_id=image_id,
                        image_path=shard_meta.path,
                        parent_key=parent_key,
                        width=shard_meta.width,
                        height=shard_meta.height,
                        columns=shard_meta.columns,
                        rows=shard_meta.rows,
                        bboxes_coco=boxes,
                        areas=areas,
                        category_ids=cats,
                    )
                )
                image_id += 1
        else:
            boxes, areas, cats = _metadata_to_coco_boxes(
                parent_meta, include_edges=include_edges
            )
            if boxes:
                samples.append(
                    PreparedSample(
                        image_id=image_id,
                        image_path=full_path,
                        parent_key=parent_key,
                        width=width,
                        height=height,
                        columns=cols,
                        rows=rows,
                        bboxes_coco=boxes,
                        areas=areas,
                        category_ids=cats,
                    )
                )
                image_id += 1

        processed_parents += 1
        if max_images > 0 and processed_parents >= max_images:
            break

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump([s.to_dict() for s in samples], f, indent=2)

    return samples


def load_manifest(manifest_path: str) -> List[PreparedSample]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [PreparedSample.from_dict(item) for item in raw]


def split_by_parent(
    samples: Sequence[PreparedSample],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[List[PreparedSample], List[PreparedSample]]:
    """Splits samples into train/val grouped by ``parent_key`` to prevent leakage."""
    parent_keys = sorted({s.parent_key for s in samples})
    rng = random.Random(seed)
    rng.shuffle(parent_keys)

    if len(parent_keys) <= 1:
        return list(samples), list(samples)

    val_count = max(1, int(round(len(parent_keys) * val_fraction)))
    val_count = min(val_count, len(parent_keys) - 1)
    val_parents = set(parent_keys[:val_count])

    train_samples = [s for s in samples if s.parent_key not in val_parents]
    val_samples = [s for s in samples if s.parent_key in val_parents]
    return train_samples, val_samples


def build_transforms(image_size: int = 640, is_train: bool = True):
    """Builds Albumentations transforms with COCO bounding-box handling."""
    import albumentations as A

    ops = [A.LongestMaxSize(max_size=image_size)]
    if is_train:
        ops.extend(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.4),
            ]
        )
    return A.Compose(
        ops,
        bbox_params=A.BboxParams(
            format="coco",
            label_fields=["category"],
            min_area=4.0,
            min_visibility=0.3,
            clip=True,
        ),
    )


class FantasyMapsDetectionDataset(Dataset):
    """PyTorch Dataset yielding Hugging Face DETR / RT-DETR formatted batches."""

    def __init__(
        self,
        samples: Sequence[PreparedSample],
        image_processor: Any,
        transform: Optional[Callable] = None,
    ):
        self.samples = list(samples)
        self.image_processor = image_processor
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        with Image.open(sample.image_path) as img:
            rgb = np.array(img.convert("RGB"))

        bboxes = sample.bboxes_coco
        categories = sample.category_ids

        if self.transform is not None:
            transformed = self.transform(
                image=rgb, bboxes=bboxes, category=categories
            )
            rgb = transformed["image"]
            bboxes = [list(b) for b in transformed["bboxes"]]
            categories = list(transformed["category"])

        annotations = [
            {
                "image_id": sample.image_id,
                "category_id": int(cat),
                "iscrowd": 0,
                "area": float(box[2] * box[3]),
                "bbox": [float(v) for v in box],
            }
            for box, cat in zip(bboxes, categories)
            if box[2] > 1.0 and box[3] > 1.0
        ]

        target = {"image_id": sample.image_id, "annotations": annotations}
        encoding = self.image_processor(
            images=rgb, annotations=target, return_tensors="pt"
        )

        item = {
            "pixel_values": encoding["pixel_values"].squeeze(0),
            "labels": encoding["labels"][0],
        }
        if "pixel_mask" in encoding:
            item["pixel_mask"] = encoding["pixel_mask"].squeeze(0)
        return item


def make_collate_fn(image_processor: Any):
    """Creates a batch collator supporting both DETR (pixel_mask) and RT-DETR."""

    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        pixel_values = [item["pixel_values"] for item in batch]
        labels = [item["labels"] for item in batch]
        if batch and "pixel_mask" in batch[0] and hasattr(image_processor, "pad"):
            encoding = image_processor.pad(pixel_values, return_tensors="pt")
            out: Dict[str, Any] = {
                "pixel_values": encoding["pixel_values"],
                "labels": labels,
            }
            if "pixel_mask" in encoding:
                out["pixel_mask"] = encoding["pixel_mask"]
            return out

        return {
            "pixel_values": torch.stack(pixel_values),
            "labels": labels,
        }

    return collate_fn
