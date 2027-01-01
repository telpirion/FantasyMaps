"""Tests for the Apple Silicon offline trainer, dataset preparation, predictor, and HTTP server."""

import base64
import json
import os
import threading
import urllib.request

from PIL import Image, ImageDraw
import pytest

from fantasy_maps_trainer.dataset import (
    parse_grid_dims_from_filename,
    prepare_dataset_manifest,
    split_by_parent,
)
from fantasy_maps_trainer.device import device_summary, select_device
from fantasy_maps_trainer.predict import OfflineGridPredictor, _estimate_grid_from_boxes, detect_grid_cv
from fantasy_maps_trainer.server import create_server


def _create_synthetic_gridded_map(path: str, cols: int, rows: int, cell_px: int = 40) -> None:
    w, h = cols * cell_px, rows * cell_px
    img = Image.new("RGB", (w, h), (220, 210, 190))
    draw = ImageDraw.Draw(img)
    for c in range(cols + 1):
        x = min(w - 1, c * cell_px)
        draw.line([(x, 0), (x, h)], fill=(30, 30, 30), width=2)
    for r in range(rows + 1):
        y = min(h - 1, r * cell_px)
        draw.line([(0, y), (w, y)], fill=(30, 30, 30), width=2)
    img.save(path, format="JPEG", quality=95)


def test_select_device_non_cuda():
    dev = select_device("auto")
    assert dev.type in ("mps", "cpu")
    summary = device_summary(dev)
    assert summary["mps_fallback_enabled"] is True


def test_parse_grid_dims_from_filename():
    assert parse_grid_dims_from_filename("city_ambush.32x44.jpg") == (32, 44)
    assert parse_grid_dims_from_filename("vallaki_st._andral.18X22.png") == (18, 22)
    assert parse_grid_dims_from_filename("gridded-desert-ground.jpg") is None


def test_prepare_manifest_and_parent_split(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    _create_synthetic_gridded_map(str(img_dir / "dungeon_a.24x16.jpg"), 24, 16, 30)
    _create_synthetic_gridded_map(str(img_dir / "forest_b.8x8.jpg"), 8, 8, 40)

    shards_dir = tmp_path / "shards"
    manifest = tmp_path / "manifest.json"
    samples = prepare_dataset_manifest(
        images_dir=str(img_dir),
        shards_dir=str(shards_dir),
        manifest_path=str(manifest),
        shard_cols=10,
        shard_rows=10,
        max_shards_per_image=4,
    )
    assert len(samples) >= 2
    assert os.path.exists(manifest)

    train_s, val_s = split_by_parent(samples, val_fraction=0.5, seed=42)
    train_parents = {s.parent_key for s in train_s}
    val_parents = {s.parent_key for s in val_s}
    assert train_parents.isdisjoint(val_parents)


def test_cv_grid_detector_and_vtt_estimation(tmp_path):
    map_path = str(tmp_path / "grid_test.12x10.jpg")
    _create_synthetic_gridded_map(map_path, cols=12, rows=10, cell_px=50)

    with Image.open(map_path) as im:
        result = detect_grid_cv(im)

    vtt = result["vtt"]
    assert vtt["imageWidth"] == 600
    assert vtt["imageHeight"] == 500
    assert abs(vtt["cellWidth"] - 50) <= 2
    assert abs(vtt["cellHeight"] - 50) <= 2
    assert len(result["bboxes"]) > 0


def test_estimate_grid_from_boxes():
    # 10x10 grid of 60px cells on a 600x600 map
    bboxes = [
        [c * 60 / 600, (c + 1) * 60 / 600, r * 60 / 600, (r + 1) * 60 / 600]
        for c in range(1, 5)
        for r in range(1, 5)
    ]
    confs = [0.95] * len(bboxes)
    vtt = _estimate_grid_from_boxes(600, 600, bboxes, confs)
    assert vtt["cellWidth"] == 60
    assert vtt["cellHeight"] == 60
    assert vtt["columns"] == 10
    assert vtt["rows"] == 10


def test_offline_http_server(tmp_path):
    map_path = str(tmp_path / "server_test.10x10.jpg")
    _create_synthetic_gridded_map(map_path, cols=10, rows=10, cell_px=45)

    server = create_server(host="127.0.0.1", port=0, checkpoint_dir=None, device="cpu")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["status"] == "ok"

        with open(map_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/predict",
            data=json.dumps({"content": b64}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            pred = json.loads(resp.read().decode("utf-8"))
        assert abs(pred["vtt"]["cellWidth"] - 45) <= 2
        assert len(pred["bboxes"]) > 0
    finally:
        server.shutdown()
        server.server_close()
