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
import json

from dataclasses import dataclass, field
from typing import Mapping, Union, Sequence


@dataclass
class BBox:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    label: str = "cell"

    def to_dict(self) -> Mapping[str, Union[float, str]]:
        return {
            "xMin": self.x_min,
            "xMax": self.x_max,
            "yMin": self.y_min,
            "yMax": self.y_max,
            "displayName": self.label,
        }

    def __str__(self):
        return str(self.to_dict())


class ImageMetadata:
    """Dataclass-like container for storing information about a FantasyMap."""

    _columns: int = 1
    _rows: int = 1
    _width: int = 0
    _height: int = 0

    url: str
    rid: str
    title: str

    # Set default values
    path: str = ""
    gcs_uri: str = ""
    uid: str = ""
    parent_uid: str = ""
    is_shard: bool = False
    bboxes: Sequence[BBox] = field(default_factory=list)
    cell_width: int = 0
    cell_height: int = 0
    cell_offset_x: int = 0
    cell_offset_y: int = 0
    is_usable: bool = True

    def __init__(self, url: str, rid: str, title: str, **kwargs):
        self.url = url
        self.rid = rid
        self.title = title
        self.bboxes = []
        self._explicit_cell_width = False
        self._explicit_cell_height = False

        # Apply dimensional properties first, then explicit cell overrides last
        # so kwargs ordering does not accidentally clobber explicit cell sizes.
        explicit_cw = kwargs.pop("cell_width", None)
        explicit_ch = kwargs.pop("cell_height", None)

        for k, v in kwargs.items():
            setattr(self, k, v)

        if explicit_cw is not None:
            self.cell_width = explicit_cw
            self._explicit_cell_width = explicit_cw > 0
        if explicit_ch is not None:
            self.cell_height = explicit_ch
            self._explicit_cell_height = explicit_ch > 0

    def to_dict(self) -> Mapping[str, Union[str, int, float, bool, list, dict, None]]:
        bb = [b.to_dict() if isinstance(b, BBox) else dict(b) for b in self.bboxes]
        vtt = self.to_vtt()
        return {
            "url": self.url,
            "rid": self.rid,
            "title": self.title,
            "path": self.path,
            "gcs_uri": self.gcs_uri,
            "uid": self.uid,
            "parent_uid": self.parent_uid,
            "is_shard": self.is_shard,
            "width": self._width,
            "height": self._height,
            "columns": self._columns,
            "rows": self._rows,
            "cell_width": self.cell_width,
            "cell_height": self.cell_height,
            "cell_offset_x": self.cell_offset_x,
            "cell_offset_y": self.cell_offset_y,
            "is_usable": self.is_usable,
            "bboxes": bb,
            "vtt": vtt,
        }

    def __str__(self):
        return json.dumps(self.to_dict())

    def to_vtt(self):
        if self.columns > 0 and self.cell_width == 0 and self.width > 0:
            self.cell_width = int(round(self.exact_cell_width))

        if self.rows > 0 and self.cell_height == 0 and self.height > 0:
            self.cell_height = int(round(self.exact_cell_height))

        return {
            "imageHeight": int(self.height),
            "imageWidth": int(self.width),
            "cellHeight": int(self.cell_height),
            "cellWidth": int(self.cell_width),
            "cellsOffsetX": int(self.cell_offset_x),
            "cellsOffsetY": int(self.cell_offset_y),
        }

    @property
    def exact_cell_width(self) -> float:
        """Exact floating-point cell width to avoid integer truncation drift."""
        if self._explicit_cell_width and self.cell_width > 0:
            return float(self.cell_width)
        if self._width > 0 and self._columns > 0:
            return (self._width - self.cell_offset_x) / self._columns
        return float(self.cell_width)

    @property
    def exact_cell_height(self) -> float:
        """Exact floating-point cell height to avoid integer truncation drift."""
        if self._explicit_cell_height and self.cell_height > 0:
            return float(self.cell_height)
        if self._height > 0 and self._rows > 0:
            return (self._height - self.cell_offset_y) / self._rows
        return float(self.cell_height)

    def _calculate_cell_dimensions(self):
        if not (self._width and self._height and self._rows and self._columns):
            return

        if not self._explicit_cell_width:
            self.cell_width = int(round((self._width - self.cell_offset_x) / self._columns))
        if not self._explicit_cell_height:
            self.cell_height = int(round((self._height - self.cell_offset_y) / self._rows))

    @property
    def num_bboxes(self) -> int:
        return len(self.bboxes)

    @property
    def width(self):
        return self._width

    @width.setter
    def width(self, w):
        self._width = w
        self._calculate_cell_dimensions()

    @property
    def height(self):
        return self._height

    @height.setter
    def height(self, h):
        self._height = h
        self._calculate_cell_dimensions()

    @property
    def columns(self):
        return self._columns

    @columns.setter
    def columns(self, c):
        self._columns = c
        self._calculate_cell_dimensions()

    @property
    def rows(self):
        return self._rows

    @rows.setter
    def rows(self, r):
        self._rows = r
        self._calculate_cell_dimensions()
