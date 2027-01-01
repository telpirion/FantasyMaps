"""Compare local RT-DETR checkpoints on the same held-out maps and decoder."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForObjectDetection

from crops import maps


def raster(path):
    with Image.open(path) as image:
        width, height = image.size
        while width * height > 40_000_000 or max(width, height) > 12_000:
            width, height = width // 2, height // 2
        if (width, height) != image.size:
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        return image.convert("RGB")


def views(im):
    short = min(im.size)
    for side in sorted({min(short, side) for side in (480, 896, 1536)}):
        slack = np.array(im.size) - side
        xy = np.rint(slack[:, None] * [0.18, 0.79]).astype(int)
        for origin in xy.T:
            patch = im.crop(tuple(np.r_[origin, origin + side])).resize((256, 256))
            yield np.asarray(patch), origin, side


def detect(model, image):
    tiles = list(views(image))
    x = (
        torch.from_numpy(np.stack([t[0] for t in tiles])).permute(0, 3, 1, 2).float()
        / 255
    )
    out = model(pixel_values=x)
    prob = out.logits[:, :, 0].sigmoid().numpy()
    boxes = out.pred_boxes.numpy()
    fits = []
    for i in range(0, len(tiles), 2):
        waves = []
        side = tiles[i][2]
        pitch = side / np.linspace(4, 16, 601)
        for j in (i, i + 1):
            b = boxes[j]
            ok = (prob[j] >= 0.30) & (b[:, :2] > 0.03).all(1) & (b[:, :2] < 0.97).all(1)
            centers = b[ok, :2] * side + tiles[j][1]
            if len(centers) < 9 or min(np.ptp(centers, axis=0)) < side * 0.4:
                break
            w = prob[j, ok]
            angles = 2j * np.pi * centers[None, :, :] / pitch[:, None, None]
            waves.append((np.exp(angles) * w[None, :, None]).sum(1) / w.sum())
        if len(waves) != 2:
            continue
        phase = np.mean(waves, 0)
        # Avoid half-pitch solutions that leave alternating rows empty.
        occupancy = (
            np.sqrt(sum((prob[j] >= 0.30).sum() for j in (i, i + 1)) / 2) * pitch / side
        )
        scores = abs(phase).min(1) * np.minimum(1, occupancy * 1.3)
        best = scores.argmax()
        step = pitch[best]
        fits.append((float(scores[best]), float(step)))
    if fits:
        return max(fits)[1]


def hit(step, dx, dy):
    return step is not None and max(abs(step - dx), abs(step - dy)) <= 1


@torch.inference_mode()
def compare(folder, stock, tuned, output):
    torch.set_num_threads(2)
    models = [
        AutoModelForObjectDetection.from_pretrained(path, local_files_only=True).eval()
        for path in (stock, tuned)
    ]
    results = []
    for blob, columns, rows in maps("held"):
        image = raster(folder / blob)
        steps = [detect(model, image) for model in models]
        dx, dy = image.width / columns, image.height / rows
        hits = [int(hit(step, dx, dy)) for step in steps]
        results.append([blob, dx, dy, *steps, *hits])
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["blob", "dx", "dy", "stock", "tuned", "stock_hit", "tuned_hit"])
        writer.writerows(results)
    for name, index in (("stock", -2), ("tuned", -1)):
        print(f"{name}: {sum(row[index] for row in results)}/{len(results)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("stock", type=Path)
    parser.add_argument("tuned", type=Path)
    parser.add_argument("output", type=Path)
    compare(**vars(parser.parse_args()))
