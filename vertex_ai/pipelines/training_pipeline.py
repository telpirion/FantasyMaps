"""KFP v2 + GCPC v2 pipeline: Firestore manifest -> Vertex AI ImageDataset -> AutoML training -> Endpoint deploy."""

from kfp import compiler, dsl
from kfp.dsl import component
from google_cloud_pipeline_components.v1.automl.training_job import (
    AutoMLImageTrainingJobRunOp,
)
from google_cloud_pipeline_components.v1.dataset import ImageDatasetCreateOp
from google_cloud_pipeline_components.v1.endpoint import (
    EndpointCreateOp,
    ModelDeployOp,
)

BASE_IMAGE = "python:3.11"
IOD_SCHEMA_URI = (
    "gs://google-cloud-aiplatform/schema/dataset/ioformat/"
    "image_bounding_box_io_format_1.0.0.yaml"
)


@component(
    base_image=BASE_IMAGE,
    packages_to_install=[
        "google-cloud-storage>=2.16.0",
        "google-cloud-firestore>=2.16.0",
    ],
)
def export_training_manifest_op(
    project_id: str,
    collection_name: str,
    bucket_name: str,
    timestamp_str: str,
    annotation_mode: str = "cell",
    max_bboxes_per_image: int = 500,
) -> str:
    """Exports usable Firestore map records into a valid Vertex AI JSONL training manifest.

    Fixes legacy bugs:
    - Uses ``json.dumps`` (valid double-quoted JSONL, not Python ``str(dict)``).
    - Supports both ``cell`` bounding boxes (default) and ``lines`` (``vline``/``hline``).
    - Clamps all normalized coordinates strictly to ``[0.0, 1.0]`` and caps per-image boxes at 500.
    """
    import json
    from google.cloud import firestore, storage

    def vtt_to_line_bboxes(vtt: dict) -> list:
        offset_x = float(vtt.get("cellOffsetX", vtt.get("cellsOffsetX", 0)))
        offset_y = float(vtt.get("cellOffsetY", vtt.get("cellsOffsetY", 0)))
        cell_w = float(vtt.get("cellWidth", 0))
        cell_h = float(vtt.get("cellHeight", 0))
        img_w = float(vtt.get("imageWidth", 0))
        img_h = float(vtt.get("imageHeight", 0))
        if cell_w <= 0 or cell_h <= 0 or img_w <= 0 or img_h <= 0:
            return []

        bboxes = []
        curr_x = offset_x + cell_w
        while curr_x < img_w - 1:
            bboxes.append(
                {
                    "displayName": "vline",
                    "xMin": max(0.0, (curr_x - 1.0) / img_w),
                    "xMax": min(1.0, (curr_x + 1.0) / img_w),
                    "yMin": 0.0,
                    "yMax": 1.0,
                }
            )
            curr_x += cell_w

        curr_y = offset_y + cell_h
        while curr_y < img_h - 1:
            bboxes.append(
                {
                    "displayName": "hline",
                    "xMin": 0.0,
                    "xMax": 1.0,
                    "yMin": max(0.0, (curr_y - 1.0) / img_h),
                    "yMax": min(1.0, (curr_y + 1.0) / img_h),
                }
            )
            curr_y += cell_h

        return bboxes

    def vtt_to_cell_bboxes(vtt: dict) -> list:
        offset_x = float(vtt.get("cellOffsetX", vtt.get("cellsOffsetX", 0)))
        offset_y = float(vtt.get("cellOffsetY", vtt.get("cellsOffsetY", 0)))
        cell_w = float(vtt.get("cellWidth", 0))
        cell_h = float(vtt.get("cellHeight", 0))
        img_w = float(vtt.get("imageWidth", 0))
        img_h = float(vtt.get("imageHeight", 0))
        if cell_w <= 0 or cell_h <= 0 or img_w <= 0 or img_h <= 0:
            return []

        cols = int(round((img_w - offset_x) / cell_w))
        rows = int(round((img_h - offset_y) / cell_h))
        if cols <= 2 or rows <= 2:
            return []

        bboxes = []
        for r in range(1, rows - 1):
            y_min = max(0.0, (offset_y + r * cell_h - 1.0) / img_h)
            y_max = min(1.0, (offset_y + (r + 1) * cell_h + 1.0) / img_h)
            for c in range(1, cols - 1):
                x_min = max(0.0, (offset_x + c * cell_w - 1.0) / img_w)
                x_max = min(1.0, (offset_x + (c + 1) * cell_w + 1.0) / img_w)
                if x_max > x_min and y_max > y_min:
                    bboxes.append(
                        {
                            "displayName": "cell",
                            "xMin": x_min,
                            "xMax": x_max,
                            "yMin": y_min,
                            "yMax": y_max,
                        }
                    )
        return bboxes

    firestore_client = firestore.Client(project=project_id)
    collection_ref = firestore_client.collection(collection_name)

    rows_jsonl = []
    for snap in collection_ref.where("is_usable", "==", True).stream():
        doc = snap.to_dict()
        gcs_uri = doc.get("gcs_uri") or doc.get("gcsURI") or ""
        if not gcs_uri:
            continue

        if annotation_mode == "lines":
            vtt = doc.get("vtt") or doc.get("VTT") or {}
            annotations = vtt_to_line_bboxes(vtt)
        else:
            stored_bboxes = doc.get("bboxes") or doc.get("BBoxes") or []
            if stored_bboxes:
                annotations = [
                    {
                        "displayName": b.get("displayName", "cell"),
                        "xMin": max(0.0, min(1.0, float(b["xMin"]))),
                        "xMax": max(0.0, min(1.0, float(b["xMax"]))),
                        "yMin": max(0.0, min(1.0, float(b["yMin"]))),
                        "yMax": max(0.0, min(1.0, float(b["yMax"]))),
                    }
                    for b in stored_bboxes
                    if float(b["xMax"]) > float(b["xMin"]) and float(b["yMax"]) > float(b["yMin"])
                ]
            else:
                vtt = doc.get("vtt") or doc.get("VTT") or {}
                annotations = vtt_to_cell_bboxes(vtt)

        if not annotations or len(annotations) > max_bboxes_per_image:
            continue

        rows_jsonl.append(
            json.dumps(
                {
                    "imageGcsUri": gcs_uri,
                    "boundingBoxAnnotations": annotations,
                }
            )
        )

    if not rows_jsonl:
        raise ValueError(
            f"No usable training records with <= {max_bboxes_per_image} bboxes found in "
            f"Firestore collection {collection_name!r}."
        )

    manifest_blob_path = f"Manifests/map_training_{annotation_mode}_{timestamp_str}.jsonl"
    storage_client = storage.Client(project=project_id)
    bucket = storage_client.bucket(bucket_name)
    bucket.blob(manifest_blob_path).upload_from_string(
        "\n".join(rows_jsonl) + "\n", content_type="application/jsonl"
    )
    return f"gs://{bucket_name}/{manifest_blob_path}"


@dsl.pipeline(
    name="fantasy-maps-training-and-deployment",
    description="Exports Firestore labels to JSONL, builds a Vertex AI ImageDataset, trains cloud + edge AutoML models, and deploys the cloud model to an Endpoint.",
)
def fantasy_maps_training_pipeline(
    project_id: str,
    location: str = "us-central1",
    collection_name: str = "FantasyMaps",
    bucket_name: str = "fantasy-maps",
    timestamp_str: str = "latest",
    annotation_mode: str = "cell",
    cloud_budget_milli_node_hours: int = 20000,
    edge_budget_milli_node_hours: int = 20000,
    machine_type: str = "n1-standard-4",
):
    manifest_op = export_training_manifest_op(
        project_id=project_id,
        collection_name=collection_name,
        bucket_name=bucket_name,
        timestamp_str=timestamp_str,
        annotation_mode=annotation_mode,
    )
    manifest_op.set_caching_options(False)

    dataset_op = ImageDatasetCreateOp(
        project=project_id,
        location=location,
        display_name=f"fantasy-maps-{annotation_mode}-{timestamp_str}",
        gcs_source=manifest_op.output,
        import_schema_uri=IOD_SCHEMA_URI,
    )

    cloud_train_op = AutoMLImageTrainingJobRunOp(
        project=project_id,
        location=location,
        display_name=f"train-fantasy-maps-online-{timestamp_str}",
        prediction_type="object_detection",
        model_type="CLOUD_HIGH_ACCURACY_1",
        dataset=dataset_op.outputs["dataset"],
        model_display_name=f"fantasy-maps-online-{timestamp_str}",
        training_fraction_split=0.7,
        validation_fraction_split=0.2,
        test_fraction_split=0.1,
        budget_milli_node_hours=cloud_budget_milli_node_hours,
    )

    AutoMLImageTrainingJobRunOp(
        project=project_id,
        location=location,
        display_name=f"train-fantasy-maps-edge-{timestamp_str}",
        prediction_type="object_detection",
        model_type="MOBILE_TF_HIGH_ACCURACY_1",
        dataset=dataset_op.outputs["dataset"],
        model_display_name=f"fantasy-maps-edge-{timestamp_str}",
        training_fraction_split=0.7,
        validation_fraction_split=0.2,
        test_fraction_split=0.1,
        budget_milli_node_hours=edge_budget_milli_node_hours,
    )

    endpoint_op = EndpointCreateOp(
        project=project_id,
        location=location,
        display_name=f"fantasy-maps-endpoint-{timestamp_str}",
    )

    ModelDeployOp(
        model=cloud_train_op.outputs["model"],
        endpoint=endpoint_op.outputs["endpoint"],
        deployed_model_display_name=f"fantasy-maps-online-{timestamp_str}",
        dedicated_resources_machine_type=machine_type,
        dedicated_resources_min_replica_count=1,
        dedicated_resources_max_replica_count=1,
    )


def compile_training_pipeline(output_path: str) -> str:
    compiler.Compiler().compile(
        pipeline_func=fantasy_maps_training_pipeline,
        package_path=output_path,
    )
    return output_path
