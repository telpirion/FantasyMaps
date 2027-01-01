"""Read the map split and sample complete grid cells for RT-DETR."""
import csv
import io
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

SEED = 731
HERE = Path(__file__).resolve().parent


def maps(split):
    with (HERE / "maps.csv").open(encoding="utf-8", newline="") as stream:
        seen = set()
        for row in csv.DictReader(stream):
            blob = row["blob"]
            if not re.fullmatch("[0-9a-f]{40}", blob) or blob in seen:
                raise ValueError(f"Invalid or duplicate blob {blob}")
            seen.add(blob)
            if row["split"] not in ("train", "held"):
                raise ValueError(row)
            if row["split"] == split:
                yield blob, int(row["columns"]), int(row["rows"])


def extract(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for split in ("train", "held"):
        for blob, _, _ in maps(split):
            data = subprocess.check_output(["git", "cat-file", "blob", blob], cwd=HERE)
            (folder / blob).write_bytes(data)


def load_training(folder):
    data = []
    for blob, cols, rows in maps("train"):
        with Image.open(folder / blob) as image:
            image.draft("RGB", (1024, 1024))
            rgb = image.convert("RGB")
            rgb.thumbnail((2048, 2048))
        data.append((rgb, rgb.width / cols, rgb.height / rows))
    return data


def tile(data, index, size=256):
    rng = np.random.default_rng(SEED + index)
    image, dx, dy = data[rng.integers(len(data))]
    side = min(*image.size, round(rng.uniform(4.5, 15) * min(dx, dy)))
    x, y = [rng.integers(dim - side + 1) for dim in image.size]
    img = image.crop((x, y, x + side, y + side)).resize((size, size))
    edges = []
    for start, pitch, flip in [(x, dx, ImageOps.mirror), (y, dy, ImageOps.flip)]:
        a = np.arange(-start % pitch, side + 1e-8, pitch).clip(0, side) / side
        if rng.random() < 0.5:
            img = flip(img)
            a = 1 - a[::-1]
        edges.append(a)
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.55, 1.35))
    if rng.random() < 0.30:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(rng.integers(50, 96)))
        img = Image.open(buf)
    return np.asarray(img), edges


def boxes(edges):
    # Supervise complete cells only. No one-pixel expansion.
    a, b = edges
    return np.array(
        [
            [(x + x2) / 2, (y + y2) / 2, x2 - x, y2 - y]
            for x, x2 in zip(a, a[1:])
            for y, y2 in zip(b, b[1:])
        ],
        dtype=np.float32,
    ).reshape(-1, 4)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract labeled Git blobs from a full clone")
    parser.add_argument("folder", type=Path)
    extract(parser.parse_args().folder)
