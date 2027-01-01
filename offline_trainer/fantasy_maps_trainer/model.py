"""Hugging Face DETR / RT-DETR model loading and ONNX export helpers."""

import os
from typing import Tuple

import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from .dataset import ID2LABEL, LABEL2ID

DEFAULT_CHECKPOINT = "PekingU/rtdetr_r18vd"


def load_processor_and_model(
    checkpoint: str = DEFAULT_CHECKPOINT,
    *,
    local_files_only: bool = False,
) -> Tuple[AutoImageProcessor, AutoModelForObjectDetection]:
    """Loads an image processor and object detection model for single-class ``cell`` detection.

    Supports both Hugging Face Hub model IDs (e.g. ``PekingU/rtdetr_r18vd``,
    ``facebook/detr-resnet-50``) and local directories for completely offline use.
    """
    is_local_dir = os.path.isdir(checkpoint)
    offline = local_files_only or is_local_dir
    token = os.environ.get("HF_TOKEN") or False

    image_processor = AutoImageProcessor.from_pretrained(
        checkpoint,
        local_files_only=offline,
        token=token,
    )
    model = AutoModelForObjectDetection.from_pretrained(
        checkpoint,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
        local_files_only=offline,
        token=token,
    )
    return image_processor, model


def export_model_to_onnx(
    checkpoint_dir: str,
    onnx_output_path: str,
    *,
    image_size: int = 640,
    opset_version: int = 17,
) -> str:
    """Exports a fine-tuned DETR / RT-DETR checkpoint to an offline ONNX file."""
    _, model = load_processor_and_model(checkpoint_dir, local_files_only=True)
    model.eval()
    model.to("cpu")

    dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    os.makedirs(os.path.dirname(os.path.abspath(onnx_output_path)), exist_ok=True)
    torch.onnx.export(
        model,
        (dummy_input,),
        onnx_output_path,
        input_names=["pixel_values"],
        output_names=["logits", "pred_boxes"],
        dynamic_axes={
            "pixel_values": {0: "batch_size"},
            "logits": {0: "batch_size"},
            "pred_boxes": {0: "batch_size"},
        },
        opset_version=opset_version,
    )
    return onnx_output_path
