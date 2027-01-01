"""Tests for KFP v2 Vertex AI pipeline compilation, online payload sizing, and notebook hygiene."""

import base64
import glob
import json
import os
import sys

from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from vertex_ai.pipelines.ingest_pipeline import compile_ingest_pipeline
from vertex_ai.pipelines.training_pipeline import compile_training_pipeline
from vertex_ai.predict import MAX_ONLINE_IMAGE_BYTES, prepare_image_for_online_predict


def test_compile_both_pipelines(tmp_path):
    ingest_yaml = str(tmp_path / "ingest.yaml")
    train_yaml = str(tmp_path / "train.yaml")

    compile_ingest_pipeline(ingest_yaml)
    compile_training_pipeline(train_yaml)

    assert os.path.exists(ingest_yaml) and os.path.getsize(ingest_yaml) > 1000
    assert os.path.exists(train_yaml) and os.path.getsize(train_yaml) > 1000


def test_prepare_image_for_online_predict_respects_size_limit(tmp_path):
    # Create a noisy high-res image that exceeds 1.1 MB
    img = Image.effect_noise((2200, 2200), 80).convert("RGB")
    big_path = str(tmp_path / "big_map.png")
    img.save(big_path, format="PNG")
    assert os.path.getsize(big_path) > MAX_ONLINE_IMAGE_BYTES

    b64, mime, orig_size = prepare_image_for_online_predict(big_path)
    raw = base64.b64decode(b64)
    assert len(raw) <= MAX_ONLINE_IMAGE_BYTES
    assert mime == "image/jpeg"
    assert orig_size == (2200, 2200)


def test_all_notebooks_valid_json_and_no_hardcoded_secrets():
    nb_paths = glob.glob(os.path.join(REPO_ROOT, "notebooks", "**", "*.ipynb"), recursive=True)
    assert len(nb_paths) == 6
    for path in nb_paths:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        assert "hf_" not in text, f"Found hardcoded Hugging Face token in {path}"
        nb = json.loads(text)
        assert "cells" in nb and len(nb["cells"]) > 0
