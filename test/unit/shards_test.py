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
import os
import pathlib
import pytest

from fantasy_maps.image import shards
from fantasy_maps.image.image_metadata import ImageMetadata


@pytest.fixture
def img() -> ImageMetadata:
    test_image_dir = os.path.join(
        pathlib.Path(__file__).parent.resolve(), "../resources/"
    )
    test_image_url = os.path.join(test_image_dir, "gridded-ruined-keep.jpg")
    return ImageMetadata(
        title="Gridded Ruined Keep",
        rid="dummyID",
        url="dummy-url",
        path=test_image_url,
        width=640,
        height=640,
        cell_width=32,
        cell_height=32,
        columns=20,
        rows=20,
    )


def test_compute_shard_coordinates(img):
    actual_shard_coords = shards.compute_shard_coordinates(
        img_metadata=img, num_shards=2, shard_cols=10, shard_rows=10
    )
    assert actual_shard_coords
    assert len(actual_shard_coords) == 2

    actual_first_shard = actual_shard_coords[0]
    print(actual_first_shard[1])
    assert actual_first_shard
    assert len(actual_first_shard) == 6
    assert actual_first_shard[0] >= 0


def test_create_shard(img):
    actual_shard_metadata = shards.create_shard(
        x_min=0,
        x_max=320,
        y_min=0,
        y_max=320,
        cols=10,
        rows=10,
        parent_img=img,
    )
    assert actual_shard_metadata
    actual_shard_url = actual_shard_metadata.path
    assert os.path.exists(actual_shard_url)

    # clean up
    os.remove(actual_shard_url)


def test_create_shard_path(img):
    actual_str = shards.create_shard_path(
        path=img.path, x_min=0, y_min=0, cols=10, rows=10
    )
    assert actual_str != ""
    assert actual_str.index(".jpg") != -1


def test_create_shard_path_replaces_parent_dims_and_handles_dots():
    p1 = shards.create_shard_path(
        path="/tmp/maps/city_ambush.32x44.jpg", x_min=0, y_min=2112, cols=22, rows=22
    )
    assert p1 == "/tmp/maps/city_ambush.0_2112.22x22.jpg"

    p2 = shards.create_shard_path(
        path="/tmp/maps/vallaki_church_st._andral.32x18.jpg",
        x_min=100,
        y_min=200,
        cols=15,
        rows=15,
    )
    assert p2 == "/tmp/maps/vallaki_church_st._andral.100_200.15x15.jpg"


def test_compute_shard_coordinates_rectangular_and_small():
    # Rectangular map where total_cells (350) < 20*20 (400), but cols > 20
    rect_img = ImageMetadata(
        title="Wide Map",
        rid="r1",
        url="u1",
        width=3500,
        height=1000,
        columns=35,
        rows=10,
    )
    coords = shards.compute_shard_coordinates(
        img_metadata=rect_img, num_shards=3, shard_cols=20, shard_rows=20, seed=42
    )
    assert coords is not None
    assert len(coords) == 3
    for x_min, y_min, x_max, y_max, c, r in coords:
        assert c == 20
        assert r == 10
        assert x_max - x_min == 2000
        assert y_max - y_min == 1000

    # Small map already fits inside a single 20x20 shard
    small_img = ImageMetadata(
        title="Small Map",
        rid="r2",
        url="u2",
        width=1000,
        height=1000,
        columns=15,
        rows=15,
    )
    assert (
        shards.compute_shard_coordinates(
            img_metadata=small_img, num_shards=3, shard_cols=20, shard_rows=20
        )
        is None
    )


def test_compute_shard_coordinates_non_integer_cells_and_offset():
    # 2500 / 35 = 71.42857... (non-integer) with 10px border offset
    img_meta = ImageMetadata(
        title="Drift Test",
        rid="r3",
        url="u3",
        width=2510,
        height=1510,
        columns=35,
        rows=21,
        cell_offset_x=10,
        cell_offset_y=10,
    )
    coords = shards.compute_shard_coordinates(
        img_metadata=img_meta, shard_cols=20, shard_rows=20, mode="grid"
    )
    assert coords is not None
    # First tile covers cols [0, 20) -> x_min=10, x_max=round(10 + 20 * 2500/35)=1439
    x_min, y_min, x_max, y_max, c, r = coords[0]
    assert x_min == 10
    assert y_min == 10
    assert x_max == round(10 + 20 * (2500 / 35))
    assert y_max == round(10 + 20 * (1500 / 21))
    assert (c, r) == (20, 20)
    # Remainder tile on right covers 15 cols (20..35) -> reaches width=2510
    assert coords[1][0] == x_max
    assert coords[1][2] == 2510
    assert coords[1][4] == 15


def test_compute_shard_coordinates_deduplicated_random():
    img_meta = ImageMetadata(
        title="Dedup Test",
        rid="r4",
        url="u4",
        width=2200,
        height=2000,
        columns=22,
        rows=20,
    )
    # Only 3 unique start_col positions (0, 1, 2) and 1 start_row (0)
    coords = shards.compute_shard_coordinates(
        img_metadata=img_meta, num_shards=10, shard_cols=20, shard_rows=20, seed=7
    )
    assert coords is not None
    assert len(coords) == 3
    assert len(set(coords)) == 3


def test_create_shard_with_output_dir(img, tmp_path):
    shard_meta = shards.create_shard(
        x_min=0,
        y_min=0,
        x_max=320,
        y_max=320,
        cols=10,
        rows=10,
        parent_img=img,
        output_dir=str(tmp_path),
    )
    assert shard_meta is not None
    assert os.path.exists(shard_meta.path)
    assert shard_meta.width == 320
    assert shard_meta.height == 320
    assert shard_meta.columns == 10
    assert shard_meta.rows == 10
    assert shard_meta.is_shard is True
