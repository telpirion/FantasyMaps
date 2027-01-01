import json
import os
import pathlib

from fantasy_maps.image.processed_grid_image import (
    ProcessedGridImage,
    analyze_annotation_results,
)


def test_prepare_data_for_training_bbox_order_and_unsorted_confidences():
    pgi = ProcessedGridImage(
        width=1000,
        height=1000,
        bboxes=[
            [0.10, 0.20, 0.30, 0.40],
            [0.50, 0.60, 0.70, 0.80],
        ],
        confidences=[0.40, 0.90],
    )
    row = pgi._prepare_data_for_training(
        {
            "imageGcsUri": "gs://bucket/map.jpg",
            "boundingBoxAnnotations": pgi.bboxes,
        }
    )
    annotations = row["boundingBoxAnnotations"]
    assert len(annotations) == 1
    ann = annotations[0]
    assert ann["xMin"] == 0.50
    assert ann["xMax"] == 0.60
    assert ann["yMin"] == 0.70
    assert ann["yMax"] == 0.80
    assert ann["displayName"] == "cell"


def test_empty_predictions_do_not_crash():
    pgi = ProcessedGridImage(width=800, height=600, bboxes=[], confidences=[])
    assert pgi.cell_width == 0
    assert pgi.cell_height == 0
    assert pgi.grid_cells_width == 0
    assert pgi.grid_cells_height == 0
    vtt = json.loads(pgi.get_normalized_json_dnd())
    assert vtt["imageWidth"] == 800
    assert vtt["imageHeight"] == 600


def test_large_drift_amount_does_not_hang():
    pgi = ProcessedGridImage(
        width=100,
        height=100,
        bboxes=[[0.0, 0.05, 0.0, 0.05]],
        confidences=[0.95],
        drift_amount=20,
    )
    assert len(pgi.normalized_bboxes) > 0


def test_render_overlay_and_analyze_results(tmp_path):
    res_dir = os.path.join(pathlib.Path(__file__).parent.resolve(), "../resources")
    img_path = os.path.join(res_dir, "gridded-ruined-keep.jpg")
    result = {
        "prediction": {
            "bboxes": [
                [0.05, 0.10, 0.05, 0.10],
                [0.10, 0.15, 0.05, 0.10],
            ],
            "confidences": [0.92, 0.88],
        }
    }
    pgi = analyze_annotation_results(result, local_file_uri=img_path)
    out_path = str(tmp_path / "overlay.png")
    canvas = pgi.render_overlay(output_path=out_path)
    assert os.path.exists(out_path)
    assert canvas.size == (pgi.width, pgi.height)
