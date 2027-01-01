# Fantasy Maps Offline Trainer (Apple Silicon MPS / CPU)

Offline object-detection training, inference, ONNX export, and local HTTP serving for Fantasy Maps gridline detection, built with **PyTorch + Hugging Face Transformers (RT-DETR / DETR)** without requiring CUDA.

## Features

- **Apple Silicon native**: Automatically runs on Metal Performance Shaders (`mps`) with `PYTORCH_ENABLE_MPS_FALLBACK=1` and safe CPU fallback (no CUDA or `fp16` dependency).
- **Grid-accurate sharding**: Uses `fantasy-maps-lib` to automatically fix swapped `RxC`/`CxR` dimensions and tile large maps into query-budget-friendly shards (default `10x10 = 100` cells) without integer truncation drift.
- **Leak-free splits**: Splits train/validation sets by parent map so shards from the same map never appear in both splits.
- **Fully offline inference + HTTP server**: Runs locally against saved checkpoints (with a built-in gradient-autocorrelation CV fallback when no checkpoint is loaded) and exposes `POST /predict` for `FantasyWeb`.

## Usage

For a separate experiment with the v1.0.0 checkpoint, see the [multiscale grid pilot](grid_pilot/README.md). It includes labels for 107 maps in Git history, a fixed split, and a paired spacing benchmark.

```bash
# 1. Prepare sharded COCO dataset from local images
python cli.py prepare --images-dir ../images --shards-dir ./work/shards --manifest ./work/dataset_manifest.json

# 2. Fine-tune RT-DETR (or facebook/detr-resnet-50) on Apple Silicon MPS
python cli.py train \
  --images-dir ../images \
  --output-dir ./work/rtdetr_run \
  --checkpoint PekingU/rtdetr_r18vd \
  --epochs 10 \
  --batch-size 4

# 3. Predict gridlines & VTT metadata offline
python cli.py predict ../images/gridded-desert-ground.jpg --model-dir ./work/rtdetr_run/model

# 4. Run local HTTP prediction server for FantasyWeb
python cli.py serve --host 127.0.0.1 --port 8081 --model-dir ./work/rtdetr_run/model
```
