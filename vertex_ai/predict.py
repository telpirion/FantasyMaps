"""Vertex AI online & batch prediction helpers for Fantasy Maps."""

import base64
from io import BytesIO
import os
from typing import Any, Dict, Optional

from PIL import Image
from google.cloud import aiplatform

from fantasy_maps.image.processed_grid_image import ProcessedGridImage

# Vertex AI online prediction payloads must remain under ~1.5 MB base64-encoded.
MAX_ONLINE_IMAGE_BYTES = 1_100_000


def prepare_image_for_online_predict(
    local_image_path: str,
    max_bytes: int = MAX_ONLINE_IMAGE_BYTES,
) -> tuple[str, str, tuple[int, int]]:
    """Reads and (if needed) downscales an image so it fits Vertex AI's 1.5 MB online limit.

    Returns:
        Tuple of ``(base64_content, mime_type, (orig_width, orig_height))``.
    """
    with Image.open(local_image_path) as im:
        orig_size = im.size
        rgb = im.convert("RGB")

    with open(local_image_path, "rb") as f:
        raw_bytes = f.read()

    ext = os.path.splitext(local_image_path)[1].lower()
    if len(raw_bytes) <= max_bytes and ext in (".jpg", ".jpeg", ".png"):
        mime = "image/png" if ext == ".png" else "image/jpeg"
        return (base64.b64encode(raw_bytes).decode("utf-8"), mime, orig_size)

    # Progressively re-encode / resize until under max_bytes
    scale = 1.0
    quality = 85
    while True:
        w = max(256, int(round(orig_size[0] * scale)))
        h = max(256, int(round(orig_size[1] * scale)))
        resized = rgb if scale == 1.0 else rgb.resize((w, h), Image.Resampling.LANCZOS)
        buf = BytesIO()
        resized.save(buf, format="JPEG", quality=quality, optimize=True)
        encoded_bytes = buf.getvalue()
        if len(encoded_bytes) <= max_bytes or (w <= 512 and quality <= 60):
            return (
                base64.b64encode(encoded_bytes).decode("utf-8"),
                "image/jpeg",
                orig_size,
            )
        if quality > 65:
            quality -= 10
        else:
            scale *= 0.8


def predict_online(
    *,
    project_id: str,
    location: str,
    endpoint_id: str,
    local_image_path: str,
    confidence_threshold: float = 0.5,
    max_predictions: int = 50,
) -> ProcessedGridImage:
    """Sends an online prediction request to a deployed Vertex AI Endpoint."""
    aiplatform.init(project=project_id, location=location)
    endpoint_name = f"projects/{project_id}/locations/{location}/endpoints/{endpoint_id}"
    endpoint = aiplatform.Endpoint(endpoint_name)

    encoded_content, mime_type, (orig_w, orig_h) = prepare_image_for_online_predict(
        local_image_path
    )
    response = endpoint.predict(
        instances=[{"content": encoded_content, "mimeType": mime_type}],
        parameters={
            "confidenceThreshold": confidence_threshold,
            "maxPredictions": max_predictions,
        },
    )

    if not response.predictions:
        return ProcessedGridImage(
            width=orig_w,
            height=orig_h,
            bboxes=[],
            confidences=[],
            local_file_uri=local_image_path,
        )

    pred = response.predictions[0]
    return ProcessedGridImage(
        width=orig_w,
        height=orig_h,
        bboxes=pred.get("bboxes", []),
        confidences=pred.get("confidences", []),
        local_file_uri=local_image_path,
    )


def submit_pipeline_job(
    *,
    project_id: str,
    location: str,
    display_name: str,
    template_path: str,
    pipeline_root: str,
    parameter_values: Optional[Dict[str, Any]] = None,
    enable_caching: bool = False,
) -> aiplatform.PipelineJob:
    """Submits a compiled KFP v2 YAML pipeline to Vertex AI Pipelines."""
    aiplatform.init(project=project_id, location=location)
    job = aiplatform.PipelineJob(
        display_name=display_name,
        template_path=template_path,
        pipeline_root=pipeline_root,
        parameter_values=parameter_values or {},
        enable_caching=enable_caching,
    )
    job.submit()
    return job
