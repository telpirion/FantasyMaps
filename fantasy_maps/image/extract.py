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
from PIL.Image import DecompressionBombError, DecompressionBombWarning

import hashlib
import math
import requests

from .image_metadata import ImageMetadata, BBox


def convert_image_to_hash(content: str) -> str:
    """Convert image data to hash value (str).

    Arguments:
        content (byte array): the image

    Return:
        Bool. Indicates whether the process was success.
    """

    sha1 = hashlib.sha1()
    sha1.update(content)
    jpg_hash = sha1.hexdigest()

    return jpg_hash


def download_image_local(*, url: str, path: str) -> str:
    """Download an image from the internet to local file system.

    Arguments:
        url (str): the image to download
        path (str): the local path to save the image.

    Returns:
        Hash value (str) of image file
    """

    r = requests.get(url, stream=True)
    if r.status_code == 200:
        r.raw.decode_content = True
        uid = convert_image_to_hash(r.content)

        with open(path, "wb") as f:
            f.write(r.content)

        return uid

    return ""


def get_image_width_and_height(path):
    """Open the image and get the image's height and width in pixels.

    Arguments:
        path (str):

    Returns:
        Tuple of width, height
    """
    try:
        with Image.open(path) as img:
            w, h = img.size

    except (DecompressionBombError, OSError):
        print(f"Image unreadable or too large: {path}")
        return (0, 0)

    return (math.floor(w), math.floor(h))


def infer_grid_orientation(
    width: int, height: int, columns: int, rows: int
) -> tuple[int, int]:
    """Detects and corrects swapped (rows, cols) grid dimensions.

    Battlemap filenames from Reddit sometimes specify ``RxC`` instead of
    ``CxR``. When swapping ``(columns, rows)`` produces substantially more
    square grid cells (aspect ratio much closer to 1.0), returns the corrected
    ``(columns, rows)`` tuple.
    """
    if width <= 0 or height <= 0 or columns <= 0 or rows <= 0:
        return (columns, rows)

    orig_cw = width / columns
    orig_ch = height / rows
    orig_ratio = max(orig_cw / orig_ch, orig_ch / orig_cw)

    swap_cw = width / rows
    swap_ch = height / columns
    swap_ratio = max(swap_cw / swap_ch, swap_ch / swap_cw)

    if orig_ratio > 1.35 and swap_ratio < 1.2 and swap_ratio < orig_ratio:
        return (rows, columns)
    return (columns, rows)


def compute_bboxes(
    *,
    img_metadata: ImageMetadata,
    include_edges: bool = False,
    border_px: int = 1,
):
    """Determines normalized bounding boxes for image object detection.

    Uses exact floating-point cell dimensions and honors ``cell_offset_x`` /
    ``cell_offset_y`` to prevent cumulative gridline drift across large maps.

    Arguments:
        img_metadata: ImageMetadata instance with width, height, columns, rows
        include_edges: if False (default), omits the outermost 1-cell border
            ring (matching Vertex AI training data convention); if True, emits
            bounding boxes for every cell in the grid
        border_px: pixel padding around each cell box (default 1)

    Returns:
        List of BBox objects with normalized coordinates in [0.0, 1.0].
    """
    bboxes = []
    try:
        if not img_metadata:
            return bboxes

        width = img_metadata.width
        height = img_metadata.height
        columns = img_metadata.columns
        rows = img_metadata.rows
        cell_width = img_metadata.exact_cell_width
        cell_height = img_metadata.exact_cell_height
        offset_x = img_metadata.cell_offset_x
        offset_y = img_metadata.cell_offset_y

        if width <= 0 or height <= 0 or columns <= 0 or rows <= 0:
            return bboxes
        if cell_width <= 0 or cell_height <= 0:
            return bboxes

        LABEL = "cell"

        col_start = 0 if include_edges else 1
        col_end = columns if include_edges else columns - 1
        row_start = 0 if include_edges else 1
        row_end = rows if include_edges else rows - 1

        if col_end <= col_start or row_end <= row_start:
            return bboxes

        x_coords = []
        for col in range(col_start, col_end):
            x_min = max(0.0, (offset_x + col * cell_width - border_px) / width)
            x_max = min(1.0, (offset_x + (col + 1) * cell_width + border_px) / width)
            if x_max > x_min:
                x_coords.append({"xMin": x_min, "xMax": x_max})

        for row in range(row_start, row_end):
            y_min = max(0.0, (offset_y + row * cell_height - border_px) / height)
            y_max = min(1.0, (offset_y + (row + 1) * cell_height + border_px) / height)
            if y_max <= y_min:
                continue
            for x in x_coords:
                bboxes.append(
                    BBox(
                        x_max=x["xMax"],
                        x_min=x["xMin"],
                        y_max=y_max,
                        y_min=y_min,
                        label=LABEL,
                    )
                )

    except Exception as e:
        print(f"Error: {e}\n{img_metadata}:")

    return bboxes
