# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from PIL import Image
from typing import List, Optional, Tuple, Union
import math
import os
import random
import re

from fantasy_maps.image.extract import convert_image_to_hash
from fantasy_maps.image.image_metadata import ImageMetadata


def compute_shard_coordinates(
    *,
    img_metadata: ImageMetadata,
    num_shards: int = 0,
    shard_cols: int = 20,
    shard_rows: int = 20,
    mode: str = "random",
    seed: Optional[int] = None,
    min_remainder_cells: int = 4,
    overlap_edges: bool = False,
) -> Union[List[Tuple[int, int, int, int, int, int]], None]:
    """Computes grid-aligned crop coordinates (shards) for an image.

    Uses exact floating-point cell dimensions and honors ``cell_offset_x`` /
    ``cell_offset_y`` so shards align accurately with gridlines even when
    ``width / columns`` or ``height / rows`` is non-integer.

    Arguments:
        img_metadata: the metadata of the source image
        num_shards: maximum number of shards to create in ``"random"`` mode
            (optional cap in ``"grid"`` mode when ``num_shards > 0``)
        shard_cols: target number of columns in each shard
        shard_rows: target number of rows in each shard
        mode: ``"random"`` for deduplicated random grid-aligned crops, or
            ``"grid"`` for deterministic full-image tiling
        seed: optional RNG seed for reproducible ``"random"`` sampling
        min_remainder_cells: in ``"grid"`` mode (when ``overlap_edges=False``),
            minimum remainder columns/rows required to emit an edge shard
        overlap_edges: in ``"grid"`` mode, shift remainder edge tiles inward so
            they keep full ``shard_cols x shard_rows`` size instead of smaller
            remainder tiles

    Returns:
        List of tuples of (x_min, y_min, x_max, y_max, columns, rows), or None
        if the image is invalid or already fits within a single shard.
    """
    columns = img_metadata.columns
    rows = img_metadata.rows
    width = img_metadata.width
    height = img_metadata.height

    if columns <= 0 or rows <= 0 or width <= 0 or height <= 0:
        return None
    if shard_cols <= 0 or shard_rows <= 0:
        return None
    if mode not in ("random", "grid"):
        raise ValueError(f"Unsupported sharding mode: {mode!r}")

    # If the entire image already fits inside a single shard, no sharding needed.
    if columns <= shard_cols and rows <= shard_rows:
        return None

    effective_cols = min(columns, shard_cols)
    effective_rows = min(rows, shard_rows)

    cell_w = img_metadata.exact_cell_width
    cell_h = img_metadata.exact_cell_height
    if cell_w <= 0 or cell_h <= 0:
        return None

    offset_x = img_metadata.cell_offset_x
    offset_y = img_metadata.cell_offset_y

    def _make_box(
        start_col: int, start_row: int, s_cols: int, s_rows: int
    ) -> Optional[Tuple[int, int, int, int, int, int]]:
        x_min = max(0, min(width, round(offset_x + start_col * cell_w)))
        y_min = max(0, min(height, round(offset_y + start_row * cell_h)))
        x_max = max(x_min, min(width, round(offset_x + (start_col + s_cols) * cell_w)))
        y_max = max(y_min, min(height, round(offset_y + (start_row + s_rows) * cell_h)))
        if x_max <= x_min or y_max <= y_min:
            return None
        return (x_min, y_min, x_max, y_max, s_cols, s_rows)

    shards: List[Tuple[int, int, int, int, int, int]] = []

    if mode == "grid":
        col_slices: List[Tuple[int, int]] = []
        col = 0
        while col + effective_cols <= columns:
            col_slices.append((col, effective_cols))
            col += effective_cols
        col_rem = columns - col
        if col_rem > 0:
            if overlap_edges and columns >= effective_cols:
                start_c = columns - effective_cols
                if (start_c, effective_cols) not in col_slices:
                    col_slices.append((start_c, effective_cols))
            elif col_rem >= min_remainder_cells:
                col_slices.append((col, col_rem))

        row_slices: List[Tuple[int, int]] = []
        row = 0
        while row + effective_rows <= rows:
            row_slices.append((row, effective_rows))
            row += effective_rows
        row_rem = rows - row
        if row_rem > 0:
            if overlap_edges and rows >= effective_rows:
                start_r = rows - effective_rows
                if (start_r, effective_rows) not in row_slices:
                    row_slices.append((start_r, effective_rows))
            elif row_rem >= min_remainder_cells:
                row_slices.append((row, row_rem))

        for start_row, s_rows in row_slices:
            for start_col, s_cols in col_slices:
                box = _make_box(start_col, start_row, s_cols, s_rows)
                if box is not None:
                    shards.append(box)

        if num_shards > 0:
            shards = shards[:num_shards]
        return shards or None

    # Random mode: sample unique (start_col, start_row) positions without replacement.
    if num_shards <= 0:
        return None

    max_start_col = columns - effective_cols
    max_start_row = rows - effective_rows
    total_positions = (max_start_col + 1) * (max_start_row + 1)
    k = min(num_shards, total_positions)

    rng = random.Random(seed)
    if total_positions <= 10000:
        all_positions = [
            (c, r)
            for c in range(max_start_col + 1)
            for r in range(max_start_row + 1)
        ]
        chosen_positions = rng.sample(all_positions, k)
    else:
        seen = set()
        chosen_positions = []
        while len(chosen_positions) < k:
            pos = (rng.randint(0, max_start_col), rng.randint(0, max_start_row))
            if pos not in seen:
                seen.add(pos)
                chosen_positions.append(pos)

    for start_col, start_row in chosen_positions:
        box = _make_box(start_col, start_row, effective_cols, effective_rows)
        if box is not None:
            shards.append(box)

    return shards or None


def create_shard(
    *,
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
    cols: int,
    rows: int,
    parent_img: ImageMetadata,
    output_dir: Optional[str] = None,
) -> Union[ImageMetadata, None]:
    """Crops and saves an image shard aligned to gridlines.

    Arguments:
        x_min (int): the left-most point to crop, relative to the parent image
        y_min (int): the top-most point to crop, relative to the parent image
        x_max (int): the right-most point to crop, relative to the parent image
        y_max (int): the bottom-most point to crop, relative to the parent image
        cols (int): the grid columns in this shard
        rows (int): the grid rows in this shard
        parent_img (ImageMetadata): metadata of the parent image
        output_dir (str, optional): directory to save the shard into; defaults
            to the parent image's directory

    Returns:
        ImageMetadata object representing the new image shard, or None on error
    """
    ix_min, iy_min = int(round(x_min)), int(round(y_min))
    ix_max, iy_max = int(round(x_max)), int(round(y_max))
    if ix_max <= ix_min or iy_max <= iy_min or cols <= 0 or rows <= 0:
        return None

    try:
        with Image.open(parent_img.path) as img:
            img_w, img_h = img.size
            ix_min = max(0, min(img_w, ix_min))
            iy_min = max(0, min(img_h, iy_min))
            ix_max = max(ix_min, min(img_w, ix_max))
            iy_max = max(iy_min, min(img_h, iy_max))
            if ix_max <= ix_min or iy_max <= iy_min:
                return None

            shard = img.crop((ix_min, iy_min, ix_max, iy_max))

            s_path = create_shard_path(
                path=parent_img.path,
                x_min=ix_min,
                y_min=iy_min,
                cols=cols,
                rows=rows,
                output_dir=output_dir,
            )

            ext = os.path.splitext(s_path)[1].lower()
            if ext in (".jpg", ".jpeg") and shard.mode not in ("RGB", "L"):
                shard = shard.convert("RGB")

            os.makedirs(os.path.dirname(os.path.abspath(s_path)), exist_ok=True)
            shard.save(s_path)

            with open(s_path, "rb") as saved_file:
                uid = convert_image_to_hash(saved_file.read())

            return ImageMetadata(
                rid=parent_img.rid,
                title=parent_img.title,
                url=parent_img.url,
                width=shard.width,
                height=shard.height,
                columns=cols,
                rows=rows,
                uid=uid,
                path=s_path,
                is_shard=True,
                parent_uid=parent_img.uid,
            )

    except (SystemError, OSError, ValueError) as exc:
        print(
            f"Error creating shard for {parent_img.path} "
            f"({ix_min},{iy_min},{ix_max},{iy_max}): {exc}"
        )
        return None


def create_shard_path(
    *,
    path: str,
    x_min: int,
    y_min: int,
    cols: int,
    rows: int,
    output_dir: Optional[str] = None,
) -> str:
    """Convert an image path string to a shard path string.

    Replaces any trailing ``.<cols>x<rows>`` grid dimension suffix on the parent
    filename (handling filenames that contain extra dots) so the resulting shard
    path always has the canonical format:
        ``<folder>/<name>.<x_min>_<y_min>.<cols>x<rows><ext>``

    Arguments:
        path (str): parent image path
        x_min (int): left crop offset in pixels
        y_min (int): top crop offset in pixels
        cols (int): grid columns in shard
        rows (int): grid rows in shard
        output_dir (str, optional): override output directory

    Returns:
        New image path as str
    """
    parent_dir = output_dir if output_dir is not None else os.path.dirname(path)
    filename = os.path.basename(path)
    stem, ext = os.path.splitext(filename)

    # Strip existing parent dimensions suffix (e.g. ".32x44") if present
    stem = re.sub(r"\.\d+[xX]\d+$", "", stem)

    metadata = f"{math.floor(x_min)}_{math.floor(y_min)}.{cols}x{rows}"
    shard_filename = f"{stem}.{metadata}{ext}"
    if parent_dir:
        return os.path.join(parent_dir, shard_filename)
    return shard_filename
