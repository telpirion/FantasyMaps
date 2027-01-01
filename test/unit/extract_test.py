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
import math
import pathlib
import pytest

from fantasy_maps.image import extract, ImageMetadata

IMG_URL = "https://i.redd.it/tnwu13fdki171.jpg"


@pytest.fixture
def img_resource_dir():
    test_image_dir = os.path.join(
        pathlib.Path(__file__).parent.resolve(), "../resources/"
    )
    return test_image_dir


@pytest.fixture
def img(img_resource_dir):
    test_image_url = os.path.join(img_resource_dir, "small_cemetary.17x22.jpg")
    # img_path, width, height, columns, rows
    return ImageMetadata(
        url="dummy-url",
        title="small cemetary [17x22]",
        rid="dummyId",
        path=test_image_url,
        width=564,
        height=729,
    )


@pytest.fixture
def img_content_bytes(img):
    with open(img.path, "rb") as file:
        test_image = file.read()
    return test_image


@pytest.fixture
def img_metadata():
    return ImageMetadata(
        url="https://i.redd.it/85fbl81s57od1.jpeg",
        rid="1fecohw",
        title="""Canal Street [14x20] - 5 variations: canal, rain, festival,
        cat town, floating market""",
        width=560,
        height=800,
        columns=14,
        rows=20,
        uid="9cfae11a756703b5c752f89611e08ddaee123149",
        cell_height=40,
        cell_width=40,
    )


def test_convert_image_to_hash(img_content_bytes):
    actual_hash = extract.convert_image_to_hash(img_content_bytes)
    assert actual_hash


def test_download_image_local(img_resource_dir):
    path = os.path.join(img_resource_dir, "tmp.jpg")
    actual_uid = extract.download_image_local(url=IMG_URL, path=path)
    assert actual_uid


def test_get_image_width_and_height(img):
    width, height = extract.get_image_width_and_height(img.path)
    assert width == img.width
    assert height == img.height


def test_compute_vtt_data(img_metadata):
    actual_vtt = img_metadata.to_vtt()
    assert len(actual_vtt.keys()) == 6
    assert actual_vtt["cellsOffsetX"] == 0
    assert actual_vtt["cellsOffsetY"] == 0
    assert actual_vtt["imageWidth"] == img_metadata.width
    assert actual_vtt["imageHeight"] == img_metadata.height
    assert actual_vtt["cellWidth"] == img_metadata.cell_width
    assert actual_vtt["cellHeight"] == img_metadata.cell_height


def test_compute_bboxes(img_metadata):
    actual_bboxes = extract.compute_bboxes(img_metadata=img_metadata)
    assert len(actual_bboxes) != 0

    actual_first_bbox = actual_bboxes[0]
    expected_x_max = 0.14464285714285716
    expected_y_max = 0.10125
    expected_x_min = 0.06964285714285715
    expected_y_min = 0.04875
    assert math.isclose(actual_first_bbox.x_max, expected_x_max)
    assert math.isclose(actual_first_bbox.y_max, expected_y_max)
    assert math.isclose(actual_first_bbox.x_min, expected_x_min)
    assert math.isclose(actual_first_bbox.y_min, expected_y_min)

    actual_last_bbox = actual_bboxes[-1]
    expected_x_max = 0.9303571428571429
    expected_x_min = 0.8553571428571428
    expected_y_min = 0.89875
    expected_y_max = 0.95125
    assert math.isclose(actual_last_bbox.x_max, expected_x_max)
    assert math.isclose(actual_last_bbox.y_max, expected_y_max)
    assert math.isclose(actual_last_bbox.x_min, expected_x_min)
    assert math.isclose(actual_last_bbox.y_min, expected_y_min)


def test_image_metadata_to_dict_idempotent(img_metadata):
    img_metadata.bboxes = extract.compute_bboxes(img_metadata=img_metadata)
    first = img_metadata.to_dict()
    second = img_metadata.to_dict()
    assert first == second
    assert "_width" not in first
    assert first["width"] == img_metadata.width
    assert len(first["bboxes"]) == len(img_metadata.bboxes)


def test_infer_grid_orientation():
    # Swapped 80x25 on 1600x5120 -> 25x80 (64x64 cells)
    assert extract.infer_grid_orientation(1600, 5120, 80, 25) == (25, 80)
    # Already correct 32x56 on 4800x8400 -> unchanged
    assert extract.infer_grid_orientation(4800, 8400, 32, 56) == (32, 56)


def test_compute_bboxes_include_edges(img_metadata):
    all_bboxes = extract.compute_bboxes(img_metadata=img_metadata, include_edges=True)
    assert len(all_bboxes) == img_metadata.columns * img_metadata.rows
    for b in all_bboxes:
        assert 0.0 <= b.x_min < b.x_max <= 1.0
        assert 0.0 <= b.y_min < b.y_max <= 1.0
