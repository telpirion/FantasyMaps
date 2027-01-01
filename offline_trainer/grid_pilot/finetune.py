"""Fine-tune the released RT-DETR on differently scaled and shifted tiles."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from crops import SEED, boxes, load_training, tile
from transformers import AutoModelForObjectDetection


def train(folder, checkpoint, output, steps):
    torch.manual_seed(SEED)
    torch.set_num_threads(6)
    data = load_training(folder)
    model = AutoModelForObjectDetection.from_pretrained(
        checkpoint, local_files_only=True
    )
    model.train()
    model.model.backbone.requires_grad_(False).eval()
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=5e-5, weight_decay=1e-4
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-6)
    start = time.perf_counter()
    for i in range(steps):
        images, labels = [], []
        for j in range(4):
            im, edges = tile(data, i * 4 + j)
            target = boxes(edges)
            images.append(im)
            labels.append(
                dict(
                    class_labels=torch.zeros(len(target), dtype=torch.long),
                    boxes=torch.from_numpy(target),
                )
            )
        inputs = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255.0
        opt.zero_grad(set_to_none=True)
        loss = model(pixel_values=inputs, labels=labels).loss
        if not torch.isfinite(loss):
            raise ValueError(i)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        opt.step()
        schedule.step()
        if i < 3 or (i + 1) % 10 == 0:
            print(
                i + 1,
                float(loss.detach()),
                round(time.perf_counter() - start, 2),
                flush=True,
            )
        if (i + 1) % 100 == 0 or i + 1 == steps:
            model.save_pretrained(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    if args.output.exists() or args.steps < 1:
        parser.error("Use a new output directory and a positive step count")
    train(args.folder, args.checkpoint, args.output, args.steps)
