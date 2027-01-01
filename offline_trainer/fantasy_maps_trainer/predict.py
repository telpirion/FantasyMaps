"""Offline inference for Fantasy Maps gridline detection (HF DETR/RT-DETR + CV fallback)."""

from io import BytesIO
import math
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch

from .device import configure_apple_silicon_env, select_device
from .model import load_processor_and_model


def _estimate_grid_from_boxes(
    width: int,
    height: int,
    bboxes_norm: List[List[float]],
    confidences: List[float],
) -> Dict[str, Any]:
    """Converts normalized cell boxes ``[xMin, xMax, yMin, yMax]`` into VTT grid params."""
    if not bboxes_norm or width <= 0 or height <= 0:
        return {
            "imageWidth": width,
            "imageHeight": height,
            "cellWidth": 0,
            "cellHeight": 0,
            "cellOffsetX": 0,
            "cellOffsetY": 0,
            "columns": 0,
            "rows": 0,
        }

    paired = sorted(zip(confidences, bboxes_norm), key=lambda p: p[0], reverse=True)
    top = paired[: min(40, len(paired))]

    cell_widths = sorted(
        (b[1] - b[0]) * width for _, b in top if b[1] > b[0]
    )
    cell_heights = sorted(
        (b[3] - b[2]) * height for _, b in top if b[3] > b[2]
    )
    if not cell_widths or not cell_heights:
        return {
            "imageWidth": width,
            "imageHeight": height,
            "cellWidth": 0,
            "cellHeight": 0,
            "cellOffsetX": 0,
            "cellOffsetY": 0,
            "columns": 0,
            "rows": 0,
        }

    cw = max(4.0, float(cell_widths[len(cell_widths) // 2]))
    ch = max(4.0, float(cell_heights[len(cell_heights) // 2]))

    # Circular median for offset modulo cell size (avoids wraparound bias near 0 / cw)
    x_angles = [2.0 * math.pi * ((b[0] * width) % cw) / cw for _, b in top]
    y_angles = [2.0 * math.pi * ((b[2] * height) % ch) / ch for _, b in top]
    mean_x_angle = math.atan2(
        sum(math.sin(a) for a in x_angles), sum(math.cos(a) for a in x_angles)
    )
    mean_y_angle = math.atan2(
        sum(math.sin(a) for a in y_angles), sum(math.cos(a) for a in y_angles)
    )
    if mean_x_angle < 0:
        mean_x_angle += 2.0 * math.pi
    if mean_y_angle < 0:
        mean_y_angle += 2.0 * math.pi

    offset_x = int(round((mean_x_angle / (2.0 * math.pi)) * cw)) % max(1, round(cw))
    offset_y = int(round((mean_y_angle / (2.0 * math.pi)) * ch)) % max(1, round(ch))

    cell_width_int = max(1, int(round(cw)))
    cell_height_int = max(1, int(round(ch)))
    columns = max(1, int(round((width - offset_x) / cw)))
    rows = max(1, int(round((height - offset_y) / ch)))

    return {
        "imageWidth": int(width),
        "imageHeight": int(height),
        "cellWidth": cell_width_int,
        "cellHeight": cell_height_int,
        "cellOffsetX": int(offset_x),
        "cellOffsetY": int(offset_y),
        "columns": columns,
        "rows": rows,
    }


def detect_grid_cv(image: Image.Image) -> Dict[str, Any]:
    """Classical periodic-line grid detector (zero-model fallback using 1D gradient autocorrelation).

    Analyzes vertical and horizontal edge profiles to estimate periodic grid
    spacing and phase offset when no fine-tuned DETR checkpoint is loaded.
    """
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size

    # Downscale very large images for fast, stable autocorrelation
    max_dim = 1400
    scale = min(1.0, max_dim / max(orig_w, orig_h))
    work_w = max(64, int(round(orig_w * scale)))
    work_h = max(64, int(round(orig_h * scale)))
    gray = np.asarray(rgb.resize((work_w, work_h), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)

    # Vertical gridlines have strong horizontal intensity gradient |dI/dx| averaged down columns
    gx = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    gy = np.abs(np.diff(gray, axis=0)).mean(axis=1)

    def _find_period_and_offset(profile: np.ndarray, min_lag: int, max_lag: int) -> Tuple[float, float, float]:
        sig = profile - np.mean(profile)
        norm = float(np.dot(sig, sig))
        if norm <= 1e-6 or max_lag <= min_lag:
            return (0.0, 0.0, 0.0)

        # Autocorrelation via FFT
        n = 1 << (len(sig) * 2 - 1).bit_length()
        fft_val = np.fft.rfft(sig, n=n)
        ac = np.fft.irfft(fft_val * np.conj(fft_val), n=n)[: len(sig)]
        ac /= norm

        upper = min(max_lag, len(ac) - 1)
        if upper <= min_lag:
            return (0.0, 0.0, 0.0)

        window = ac[min_lag : upper + 1]
        best_idx = int(np.argmax(window))
        period = float(min_lag + best_idx)
        score = float(max(0.0, min(1.0, window[best_idx])))

        # Refine phase offset by folding profile modulo period
        p_int = max(1, int(round(period)))
        folded = np.zeros(p_int, dtype=np.float32)
        counts = np.zeros(p_int, dtype=np.float32)
        for idx, val in enumerate(profile):
            b = idx % p_int
            folded[b] += val
            counts[b] += 1.0
        folded /= np.maximum(counts, 1.0)
        offset = float(int(np.argmax(folded)))
        return (period, offset, score)

    min_cell_work = max(14, int(min(work_w, work_h) / 90))
    max_cell_work = max(min_cell_work + 4, int(min(work_w, work_h) / 5))

    px, ox, sx = _find_period_and_offset(gx, min_cell_work, max_cell_work)
    py, oy, sy = _find_period_and_offset(gy, min_cell_work, max_cell_work)

    if px <= 0 or py <= 0:
        # Sensible square default if no clear grid detected
        default_cell = max(16, int(round(min(orig_w, orig_h) / 20)))
        px = default_cell * scale
        py = default_cell * scale
        ox = oy = 0.0
        sx = sy = 0.15

    # Prefer square grid cells if one axis is much stronger and periods are close
    if abs(px - py) / max(px, py) < 0.12:
        avg_p = (px + py) / 2.0
        px = py = avg_p

    cell_w = max(8, int(round(px / scale)))
    cell_h = max(8, int(round(py / scale)))
    off_x = int(round(ox / scale)) % cell_w
    off_y = int(round(oy / scale)) % cell_h
    cols = max(1, int(round((orig_w - off_x) / cell_w)))
    rows = max(1, int(round((orig_h - off_y) / cell_h)))
    confidence = round(float(max(0.0, min(1.0, (sx + sy) / 2.0))), 4)

    # Synthesize representative normalized bboxes in Vertex AI [xMin, xMax, yMin, yMax] format
    bboxes: List[List[float]] = []
    confidences: List[float] = []
    display_names: List[str] = []
    ids: List[str] = []

    step_c = max(1, cols // 15)
    step_r = max(1, rows // 15)
    idx = 0
    for r in range(0, rows, step_r):
        y1 = (off_y + r * cell_h) / orig_h
        y2 = min(1.0, (off_y + (r + 1) * cell_h) / orig_h)
        if y2 <= y1:
            continue
        for c in range(0, cols, step_c):
            x1 = (off_x + c * cell_w) / orig_w
            x2 = min(1.0, (off_x + (c + 1) * cell_w) / orig_w)
            if x2 <= x1:
                continue
            bboxes.append([round(x1, 6), round(x2, 6), round(y1, 6), round(y2, 6)])
            confidences.append(confidence)
            display_names.append("cell")
            ids.append(str(idx))
            idx += 1

    return {
        "backend": "cv-autocorr",
        "bboxes": bboxes,
        "confidences": confidences,
        "displayNames": display_names,
        "ids": ids,
        "vtt": {
            "imageWidth": orig_w,
            "imageHeight": orig_h,
            "cellWidth": cell_w,
            "cellHeight": cell_h,
            "cellOffsetX": off_x,
            "cellOffsetY": off_y,
            "columns": cols,
            "rows": rows,
        },
    }


class OfflineGridPredictor:
    """Runs offline grid-cell detection using a fine-tuned HF DETR / RT-DETR model on MPS/CPU."""

    def __init__(
        self,
        checkpoint_dir: Optional[str] = None,
        *,
        device: str = "auto",
        confidence_threshold: float = 0.35,
    ):
        configure_apple_silicon_env()
        self.checkpoint_dir = checkpoint_dir
        self.confidence_threshold = confidence_threshold
        self.device = select_device(device)
        self.image_processor = None
        self.model = None

        if checkpoint_dir and os.path.isdir(checkpoint_dir):
            self.image_processor, self.model = load_processor_and_model(
                checkpoint_dir, local_files_only=True
            )
            self.model.to(self.device)
            self.model.eval()

    @property
    def has_model(self) -> bool:
        return self.model is not None and self.image_processor is not None

    def predict_image(
        self,
        image_source: Union[str, bytes, Image.Image],
        *,
        confidence_threshold: Optional[float] = None,
        tile_size: int = 1024,
    ) -> Dict[str, Any]:
        """Predicts grid cell bounding boxes and VTT grid metadata for a map image."""
        if isinstance(image_source, str):
            with Image.open(image_source) as im:
                image = im.convert("RGB")
        elif isinstance(image_source, (bytes, bytearray)):
            with Image.open(BytesIO(image_source)) as im:
                image = im.convert("RGB")
        else:
            image = image_source.convert("RGB")

        if not self.has_model:
            return detect_grid_cv(image)

        thresh = (
            self.confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        width, height = image.size

        # Tile very large maps into crops so small cells stay visible to DETR/RT-DETR
        windows: List[Tuple[int, int, int, int]] = []
        if max(width, height) <= tile_size * 1.5:
            windows.append((0, 0, width, height))
        else:
            step = max(256, tile_size)
            for y in range(0, height, step):
                for x in range(0, width, step):
                    x2 = min(width, x + tile_size)
                    y2 = min(height, y + tile_size)
                    if x2 - x >= 128 and y2 - y >= 128:
                        windows.append((x, y, x2, y2))
            # Cap windows for fast interactive latency
            windows = windows[:9]

        bboxes_norm: List[List[float]] = []
        confidences: List[float] = []
        display_names: List[str] = []
        ids: List[str] = []

        with torch.no_grad():
            for wx1, wy1, wx2, wy2 in windows:
                crop = image.crop((wx1, wy1, wx2, wy2))
                inputs = self.image_processor(images=crop, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)

                target_sizes = torch.tensor(
                    [[crop.height, crop.width]], device=self.device
                )
                results = self.image_processor.post_process_object_detection(
                    outputs, threshold=thresh, target_sizes=target_sizes
                )[0]

                for score, label_id, box in zip(
                    results["scores"].cpu().tolist(),
                    results["labels"].cpu().tolist(),
                    results["boxes"].cpu().tolist(),
                ):
                    bx1, by1, bx2, by2 = box
                    # Project crop pixel coordinates back to full image normalized [xMin, xMax, yMin, yMax]
                    gx1 = max(0.0, min(1.0, (wx1 + bx1) / width))
                    gy1 = max(0.0, min(1.0, (wy1 + by1) / height))
                    gx2 = max(0.0, min(1.0, (wx1 + bx2) / width))
                    gy2 = max(0.0, min(1.0, (wy1 + by2) / height))
                    if gx2 <= gx1 or gy2 <= gy1:
                        continue
                    bboxes_norm.append(
                        [round(gx1, 6), round(gx2, 6), round(gy1, 6), round(gy2, 6)]
                    )
                    confidences.append(round(float(score), 4))
                    display_names.append(self.model.config.id2label.get(int(label_id), "cell"))
                    ids.append(str(len(ids)))

        if not bboxes_norm:
            # Fall back to CV estimator if model produced 0 boxes above threshold
            cv_res = detect_grid_cv(image)
            cv_res["backend"] = "hf-detr-fallback-cv"
            return cv_res

        vtt = _estimate_grid_from_boxes(width, height, bboxes_norm, confidences)
        return {
            "backend": f"hf-detr ({self.device})",
            "bboxes": bboxes_norm,
            "confidences": confidences,
            "displayNames": display_names,
            "ids": ids,
            "vtt": vtt,
        }
