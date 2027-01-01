#!/usr/bin/env python3
"""Unified CLI for the Fantasy Maps Apple Silicon offline trainer & predictor.

Subcommands:
    prepare     Shard local map images and build a COCO-format training manifest.
    train       Fine-tune a Hugging Face DETR / RT-DETR model on MPS (or CPU).
    predict     Run offline gridline detection on a map image and emit VTT JSON.
    serve       Start a local HTTP inference server for FantasyWeb.
    export-onnx Export a fine-tuned local checkpoint to ONNX format.
"""

import argparse
import json
import os
import sys

# Ensure sibling package is importable when run directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fantasy_maps_trainer.dataset import prepare_dataset_manifest
from fantasy_maps_trainer.model import DEFAULT_CHECKPOINT, export_model_to_onnx
from fantasy_maps_trainer.predict import OfflineGridPredictor
from fantasy_maps_trainer.server import run_server
from fantasy_maps_trainer.train import TrainConfig, run_training


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="fantasy-maps-trainer",
        description="Offline Apple Silicon (MPS/CPU) object detection trainer & predictor for Fantasy Maps.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prep = sub.add_parser("prepare", help="Shard images and write dataset manifest")
    p_prep.add_argument("--images-dir", default="../images", help="Directory of raw map images")
    p_prep.add_argument("--shards-dir", default="./work/shards", help="Directory to save sharded images")
    p_prep.add_argument("--manifest", default="./work/dataset_manifest.json", help="Output JSON manifest path")
    p_prep.add_argument("--shard-cols", type=int, default=10)
    p_prep.add_argument("--shard-rows", type=int, default=10)
    p_prep.add_argument("--max-shards-per-image", type=int, default=4)
    p_prep.add_argument("--max-images", type=int, default=0)
    p_prep.add_argument("--seed", type=int, default=42)

    # train
    p_train = sub.add_parser("train", help="Fine-tune DETR / RT-DETR on Apple Silicon MPS or CPU")
    p_train.add_argument("--images-dir", default="../images")
    p_train.add_argument("--output-dir", default="./work/run")
    p_train.add_argument("--shards-dir", default="")
    p_train.add_argument("--manifest", default="")
    p_train.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p_train.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    p_train.add_argument("--epochs", type=int, default=10)
    p_train.add_argument("--batch-size", type=int, default=4)
    p_train.add_argument("--grad-accum-steps", type=int, default=2)
    p_train.add_argument("--lr", type=float, default=5e-5)
    p_train.add_argument("--image-size", type=int, default=640)
    p_train.add_argument("--shard-cols", type=int, default=10)
    p_train.add_argument("--shard-rows", type=int, default=10)
    p_train.add_argument("--max-shards-per-image", type=int, default=4)
    p_train.add_argument("--max-images", type=int, default=0)
    p_train.add_argument("--max-steps", type=int, default=-1)
    p_train.add_argument("--offline", action="store_true", help="Load checkpoint strictly from local disk/cache")
    p_train.add_argument("--export-onnx", action="store_true")

    # predict
    p_pred = sub.add_parser("predict", help="Predict gridlines and VTT JSON for a map image")
    p_pred.add_argument("image", help="Path to map image")
    p_pred.add_argument("--model-dir", default="", help="Fine-tuned model directory (uses CV fallback if empty)")
    p_pred.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    p_pred.add_argument("--threshold", type=float, default=0.35)
    p_pred.add_argument("--output-json", default="", help="Optional path to save prediction JSON")

    # serve
    p_serve = sub.add_parser("serve", help="Run local HTTP prediction server for FantasyWeb")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8081)
    p_serve.add_argument("--model-dir", default="")
    p_serve.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    p_serve.add_argument("--threshold", type=float, default=0.35)

    # export-onnx
    p_onnx = sub.add_parser("export-onnx", help="Export a fine-tuned model directory to ONNX")
    p_onnx.add_argument("--model-dir", required=True)
    p_onnx.add_argument("--output", default="./work/fantasy_maps_detector.onnx")
    p_onnx.add_argument("--image-size", type=int, default=640)

    args = parser.parse_args()

    if args.command == "prepare":
        samples = prepare_dataset_manifest(
            images_dir=args.images_dir,
            shards_dir=args.shards_dir,
            manifest_path=args.manifest,
            shard_cols=args.shard_cols,
            shard_rows=args.shard_rows,
            max_shards_per_image=args.max_shards_per_image,
            max_images=args.max_images,
            seed=args.seed,
        )
        print(f"Prepared {len(samples)} training samples -> {args.manifest}")
        return 0

    if args.command == "train":
        cfg = TrainConfig(
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            shards_dir=args.shards_dir,
            manifest_path=args.manifest,
            checkpoint=args.checkpoint,
            device=args.device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            learning_rate=args.lr,
            image_size=args.image_size,
            shard_cols=args.shard_cols,
            shard_rows=args.shard_rows,
            max_shards_per_image=args.max_shards_per_image,
            max_images=args.max_images,
            max_steps=args.max_steps,
            local_files_only=args.offline,
            export_onnx=args.export_onnx,
        )
        summary = run_training(cfg)
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "predict":
        predictor = OfflineGridPredictor(
            checkpoint_dir=args.model_dir or None,
            device=args.device,
            confidence_threshold=args.threshold,
        )
        result = predictor.predict_image(args.image)
        output_text = json.dumps(result, indent=2)
        if args.output_json:
            with open(args.output_json, "w", encoding="utf-8") as f:
                f.write(output_text)
        print(output_text)
        return 0

    if args.command == "serve":
        run_server(
            host=args.host,
            port=args.port,
            checkpoint_dir=args.model_dir or None,
            device=args.device,
            confidence_threshold=args.threshold,
        )
        return 0

    if args.command == "export-onnx":
        out = export_model_to_onnx(
            args.model_dir, args.output, image_size=args.image_size
        )
        print(f"Exported ONNX model -> {out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
