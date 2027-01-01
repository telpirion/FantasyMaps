"""Offline Apple Silicon (MPS/CPU) training pipeline using Hugging Face Transformers."""

from dataclasses import asdict, dataclass
import inspect
import json
import os
from typing import Dict, Any

import torch
from transformers import Trainer, TrainingArguments

from .dataset import (
    FantasyMapsDetectionDataset,
    build_transforms,
    load_manifest,
    make_collate_fn,
    prepare_dataset_manifest,
    split_by_parent,
)
from .device import configure_apple_silicon_env, device_summary, select_device
from .model import DEFAULT_CHECKPOINT, export_model_to_onnx, load_processor_and_model


@dataclass
class TrainConfig:
    images_dir: str
    output_dir: str
    shards_dir: str = ""
    manifest_path: str = ""
    checkpoint: str = DEFAULT_CHECKPOINT
    device: str = "auto"
    epochs: int = 10
    batch_size: int = 4
    grad_accum_steps: int = 2
    learning_rate: float = 5e-5
    weight_decay: float = 1e-4
    image_size: int = 640
    shard_cols: int = 10
    shard_rows: int = 10
    max_shards_per_image: int = 4
    max_images: int = 0
    val_fraction: float = 0.2
    seed: int = 42
    max_steps: int = -1
    local_files_only: bool = False
    export_onnx: bool = False


def run_training(config: TrainConfig) -> Dict[str, Any]:
    """Prepares data, fine-tunes a DETR/RT-DETR model on MPS or CPU, and saves offline artifacts."""
    configure_apple_silicon_env()
    device = select_device(config.device)

    os.makedirs(config.output_dir, exist_ok=True)
    shards_dir = config.shards_dir or os.path.join(config.output_dir, "shards")
    manifest_path = config.manifest_path or os.path.join(
        config.output_dir, "dataset_manifest.json"
    )

    if os.path.exists(manifest_path):
        samples = load_manifest(manifest_path)
    else:
        samples = prepare_dataset_manifest(
            images_dir=config.images_dir,
            shards_dir=shards_dir,
            manifest_path=manifest_path,
            shard_cols=config.shard_cols,
            shard_rows=config.shard_rows,
            max_shards_per_image=config.max_shards_per_image,
            max_images=config.max_images,
            seed=config.seed,
        )

    if not samples:
        raise ValueError(
            f"No valid training samples found in {config.images_dir!r}. "
            "Ensure filenames include grid dimensions such as 'map_name.20x30.jpg'."
        )

    train_samples, val_samples = split_by_parent(
        samples, val_fraction=config.val_fraction, seed=config.seed
    )

    image_processor, model = load_processor_and_model(
        config.checkpoint, local_files_only=config.local_files_only
    )

    train_ds = FantasyMapsDetectionDataset(
        train_samples,
        image_processor=image_processor,
        transform=build_transforms(config.image_size, is_train=True),
    )
    val_ds = FantasyMapsDetectionDataset(
        val_samples,
        image_processor=image_processor,
        transform=build_transforms(config.image_size, is_train=False),
    )

    use_cpu = device.type == "cpu"

    # Build TrainingArguments compatible across transformers 4.x and 5.x without CUDA.
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: Dict[str, Any] = {
        "output_dir": os.path.join(config.output_dir, "checkpoints"),
        "per_device_train_batch_size": config.batch_size,
        "per_device_eval_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.grad_accum_steps,
        "num_train_epochs": config.epochs,
        "max_steps": config.max_steps,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "logging_steps": 10,
        "save_total_limit": 2,
        "remove_unused_columns": False,
        "dataloader_pin_memory": False,  # Avoids Apple Silicon MPS warning
        "fp16": False,  # fp16 requires CUDA; use fp32 on MPS/CPU
        "bf16": False,
        "use_cpu": use_cpu,
        "seed": config.seed,
        "report_to": [],
        "push_to_hub": False,
    }
    if "eval_strategy" in ta_sig:
        ta_kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in ta_sig:
        ta_kwargs["evaluation_strategy"] = "epoch"

    if "save_strategy" in ta_sig:
        ta_kwargs["save_strategy"] = "epoch"

    training_args = TrainingArguments(**ta_kwargs)

    trainer_sig = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "data_collator": make_collate_fn(image_processor),
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = image_processor
    else:
        trainer_kwargs["tokenizer"] = image_processor

    trainer = Trainer(**trainer_kwargs)
    train_result = trainer.train()

    final_model_dir = os.path.join(config.output_dir, "model")
    os.makedirs(final_model_dir, exist_ok=True)
    trainer.save_model(final_model_dir)
    image_processor.save_pretrained(final_model_dir)

    onnx_path = ""
    if config.export_onnx:
        onnx_path = export_model_to_onnx(
            final_model_dir,
            os.path.join(config.output_dir, "fantasy_maps_detector.onnx"),
            image_size=config.image_size,
        )

    summary = {
        "device": device_summary(device),
        "config": asdict(config),
        "num_total_samples": len(samples),
        "num_train_samples": len(train_samples),
        "num_val_samples": len(val_samples),
        "train_metrics": train_result.metrics,
        "model_dir": final_model_dir,
        "onnx_path": onnx_path,
    }

    summary_path = os.path.join(config.output_dir, "training_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
