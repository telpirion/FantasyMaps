from dataclasses import dataclass
import json
import math
import os
from typing import List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw
from google.cloud import storage


@dataclass
class PixelBox:
    """Simple pixel-coordinate bounding box (replaces unmaintained imgaug)."""

    x1: float
    y1: float
    x2: float
    y2: float


class ProcessedGridImage:
    """A wrapper that combines image plotting and bounding boxes.

    Uses Pillow directly (compatible with NumPy 2.x and Apple Silicon) and
    extracts VTT grid dimensions and Vertex AI training rows from object
    detection predictions.
    """

    CONFIDENCE_THRESHOLD = 0.7
    CELL_LABEL = "cell"

    def __init__(
        self,
        width: int,
        height: int,
        bboxes: Sequence[Sequence[float]],
        confidences: Sequence[float],
        *,
        drift_amount: int = 0,
        local_file_uri: str = "",
        gcs_file_uri: str = "",
    ):
        """Instantiates the ProcessedGridImage class.

        Args:
          width: the width of the image in pixels
          height: the height of the image in pixels
          bboxes: predicted bounding boxes in Vertex AI format
            ``[xMin, xMax, yMin, yMax]`` (normalized to [0, 1])
          confidences: confidence scores corresponding to ``bboxes``
          drift_amount: optional pixel adjustment for normalizing bounding boxes
          local_file_uri: local filepath to the image file
          gcs_file_uri: Cloud Storage URI (gs://) to the image file
        """
        self.width = width
        self.height = height
        self.bboxes = list(bboxes)
        self.confidences = list(confidences)
        self.drift_amount = drift_amount
        self.local_file_uri = local_file_uri
        self.gcs_file_uri = gcs_file_uri
        self.bboxes_on_image: List[PixelBox] = []
        self.normalized_bboxes: List[PixelBox] = []
        self.cell_width = 0
        self.cell_height = 0
        self.cell_width_percent = 0.0
        self.cell_height_percent = 0.0
        self.cell_offset_x = 0
        self.cell_offset_y = 0

        self._compute_actual_bboxes()
        self._compute_normalized_bboxes()

        self.grid_cells_width = (
            math.ceil(self.width / self.cell_width) if self.cell_width > 0 else 0
        )
        self.grid_cells_height = (
            math.ceil(self.height / self.cell_height) if self.cell_height > 0 else 0
        )

    def __str__(self):
        return str(self.get_normalized_json_dnd())

    def render_overlay(
        self,
        bboxes: Optional[Sequence[PixelBox]] = None,
        *,
        color: Tuple[int, int, int] = (0, 255, 128),
        line_width: int = 2,
        output_path: Optional[str] = None,
    ) -> Image.Image:
        """Draws bounding boxes on the image using Pillow and returns the PIL Image."""
        if bboxes is None:
            if not self.bboxes_on_image:
                self._compute_actual_bboxes()
            bboxes = self.bboxes_on_image

        with Image.open(self.local_file_uri) as src:
            canvas = src.convert("RGB")

        draw = ImageDraw.Draw(canvas)
        for box in bboxes:
            draw.rectangle(
                [box.x1, box.y1, box.x2, box.y2],
                outline=color,
                width=line_width,
            )

        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            canvas.save(output_path)

        return canvas

    def show(self):
        """Shows the predicted bounding boxes overlaid on the original image."""
        if len(self.bboxes_on_image) == 0:
            self._compute_actual_bboxes()

        self._show(self.bboxes_on_image)

    def show_normalized_results(self, *, is_grid_based: bool = False):
        """Shows normalized values for bounding boxes, based upon predictions."""
        if not is_grid_based:
            if len(self.normalized_bboxes) == 0:
                self._compute_normalized_bboxes()
            self._show(self.normalized_bboxes)
        else:
            grid_based_boxes = self._compute_grid_based_boxes()
            self._show(grid_based_boxes)

    def get_normalized_json_dnd(self) -> str:
        """Generates VTT-friendly version of this processed image as JSON."""
        if len(self.normalized_bboxes) == 0 and len(self.bboxes) > 0:
            self._compute_normalized_bboxes()

        dnd_json_as_dict = {
            "imageWidth": self.width,
            "imageHeight": self.height,
            "cellOffsetX": self.cell_offset_x,
            "cellOffsetY": self.cell_offset_y,
            "cellWidth": self.cell_width,
            "cellHeight": self.cell_height,
            "path": self.local_file_uri,
        }

        return json.dumps(dnd_json_as_dict)

    def print_prediction_scores(self):
        """Prints the bounding boxes and confidence scores to console."""
        for count, confidence in enumerate(self.confidences):
            print(f"Confidence: {confidence}")
            print(f"Bounding boxes: {self.bboxes[count]}\n\n")

    def store_image_as_dataset_row(
        self,
        gcs_bucket: str,
        gcs_prefix: str,
        *,
        training_data_file: Optional[str] = None,
        use_prediction_results: bool = True,
    ):
        """Saves image and bounding boxes as a Vertex AI training data row."""
        storage_client = storage.Client()
        bucket = storage_client.bucket(gcs_bucket)

        if not self.local_file_uri and not self.gcs_file_uri:
            raise AttributeError("Neither local nor GCS URI set")

        if not self.gcs_file_uri:
            self.upload_local_image_to_gcs(gcs_bucket, gcs_prefix)

        if not training_data_file:
            training_data_file = f"{gcs_prefix.strip('/')}/index.jsonl"

        training_data_in_bucket = bucket.blob(training_data_file)

        training_data = ""
        if training_data_in_bucket.exists():
            training_data = training_data_in_bucket.download_as_bytes().decode("utf-8")
            if training_data and not training_data.endswith("\n"):
                training_data += "\n"

        if use_prediction_results:
            data_row = {
                "imageGcsUri": self.gcs_file_uri,
                "boundingBoxAnnotations": self.bboxes,
            }
            data_row = self._prepare_data_for_training(data_row=data_row)
        else:
            normalized_annotations = []
            for box in self.normalized_bboxes:
                if self.width > 0 and self.height > 0:
                    normalized_annotations.append(
                        {
                            "displayName": self.CELL_LABEL,
                            "xMin": max(0.0, min(1.0, box.x1 / self.width)),
                            "xMax": max(0.0, min(1.0, box.x2 / self.width)),
                            "yMin": max(0.0, min(1.0, box.y1 / self.height)),
                            "yMax": max(0.0, min(1.0, box.y2 / self.height)),
                        }
                    )
            data_row = {
                "imageGcsUri": self.gcs_file_uri,
                "boundingBoxAnnotations": normalized_annotations,
            }

        training_data = training_data + json.dumps(data_row) + "\n"
        training_data_in_bucket.upload_from_string(
            training_data, content_type="application/jsonl"
        )

    def upload_local_image_to_gcs(self, gcs_bucket: str, gcs_prefix: str):
        """Saves a copy of this file to Google Cloud Storage."""
        storage_client = storage.Client()
        file_name = os.path.basename(self.local_file_uri)
        clean_prefix = gcs_prefix.strip("/")
        blob_path = f"{clean_prefix}/{file_name}" if clean_prefix else file_name
        bucket = storage_client.bucket(gcs_bucket)
        blob = bucket.blob(blob_path)

        if not blob.exists():
            blob.upload_from_filename(self.local_file_uri)

        self.gcs_file_uri = f"gs://{gcs_bucket}/{blob_path}"

    def download_gcs_image_to_local(self, target_dir: str = "tmp"):
        """Saves an image from Cloud Storage to the local environment."""
        if not self.gcs_file_uri.startswith("gs://"):
            raise ValueError(f"Invalid GCS URI: {self.gcs_file_uri!r}")

        without_scheme = self.gcs_file_uri[len("gs://") :]
        parts = without_scheme.split("/", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Invalid GCS URI: {self.gcs_file_uri!r}")

        bucket_name, blob_path = parts[0], parts[1]
        file_name = os.path.basename(blob_path)

        storage_client = storage.Client()
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        if not blob.exists():
            raise FileNotFoundError(f"GCS object not found: {self.gcs_file_uri}")

        os.makedirs(target_dir, exist_ok=True)
        self.local_file_uri = os.path.join(target_dir, file_name)
        blob.download_to_filename(self.local_file_uri)

    def _prepare_data_for_training(self, data_row: dict) -> dict:
        """Converts Vertex AI prediction bboxes ``[xMin, xMax, yMin, yMax]`` into
        Vertex AI training manifest format, filtering by ``CONFIDENCE_THRESHOLD``.
        """
        training_bbox_data = []
        for count, bbox in enumerate(data_row["boundingBoxAnnotations"]):
            if count >= len(self.confidences):
                break
            confidence = self.confidences[count]
            if confidence < self.CONFIDENCE_THRESHOLD:
                continue

            training_bbox_data.append(
                {
                    "displayName": self.CELL_LABEL,
                    "xMin": bbox[0],
                    "xMax": bbox[1],
                    "yMin": bbox[2],
                    "yMax": bbox[3],
                }
            )

        data_row["boundingBoxAnnotations"] = training_bbox_data
        return data_row

    def _show(self, bboxes: Sequence[PixelBox]):
        """PRIVATE. Renders the image with bounding boxes overlaid on top."""
        canvas = self.render_overlay(bboxes)
        canvas.show()

    def _compute_grid_based_boxes(self) -> List[PixelBox]:
        """PRIVATE. Calculates grid boxes based upon inferred grid cell counts."""
        grid_based_boxes: List[PixelBox] = []
        if self.grid_cells_width <= 0 or self.grid_cells_height <= 0:
            return grid_based_boxes

        grid_cell_width = self.width / self.grid_cells_width
        grid_cell_height = self.height / self.grid_cells_height
        if grid_cell_width <= 0 or grid_cell_height <= 0:
            return grid_based_boxes

        for col in range(self.grid_cells_width):
            x_min = self.cell_offset_x + col * grid_cell_width
            x_max = min(self.width, x_min + grid_cell_width)
            for row in range(self.grid_cells_height):
                y_min = self.cell_offset_y + row * grid_cell_height
                y_max = min(self.height, y_min + grid_cell_height)
                grid_based_boxes.append(PixelBox(x1=x_min, y1=y_min, x2=x_max, y2=y_max))

        return grid_based_boxes

    def _compute_normalized_bboxes(self):
        """PRIVATE. Estimates uniform grid cell size and offset from top predictions."""
        self.normalized_bboxes = []
        if not self.bboxes or not self.confidences or self.width <= 0 or self.height <= 0:
            return

        if not self.bboxes_on_image:
            self._compute_actual_bboxes()

        paired = sorted(
            zip(self.confidences, self.bboxes),
            key=lambda item: item[0],
            reverse=True,
        )
        top_pairs = paired[: min(25, len(paired))]

        widths = [
            max(0.0, bbox[1] - bbox[0])
            for _, bbox in top_pairs
            if len(bbox) >= 4 and bbox[1] > bbox[0]
        ]
        heights = [
            max(0.0, bbox[3] - bbox[2])
            for _, bbox in top_pairs
            if len(bbox) >= 4 and bbox[3] > bbox[2]
        ]
        if not widths or not heights:
            return

        widths.sort()
        heights.sort()
        median_width = widths[len(widths) // 2]
        median_height = heights[len(heights) // 2]

        self.cell_width_percent = median_width
        self.cell_height_percent = median_height

        self.cell_width = max(1, round(self.cell_width_percent * self.width))
        self.cell_height = max(1, round(self.cell_height_percent * self.height))

        step_x = max(1, self.cell_width - self.drift_amount)
        step_y = max(1, self.cell_height - self.drift_amount)

        # Estimate grid offset modulo cell size from top predictions
        x_offsets = sorted(
            round((bbox[0] * self.width) % step_x)
            for _, bbox in top_pairs
            if len(bbox) >= 4
        )
        y_offsets = sorted(
            round((bbox[2] * self.height) % step_y)
            for _, bbox in top_pairs
            if len(bbox) >= 4
        )
        if x_offsets:
            self.cell_offset_x = int(x_offsets[len(x_offsets) // 2]) % step_x
        if y_offsets:
            self.cell_offset_y = int(y_offsets[len(y_offsets) // 2]) % step_y

        current_x = self.cell_offset_x
        while current_x < self.width:
            current_y = self.cell_offset_y
            while current_y < self.height:
                x_min = current_x
                x_max = min(self.width, current_x + step_x)
                y_min = current_y
                y_max = min(self.height, current_y + step_y)
                self.normalized_bboxes.append(
                    PixelBox(x1=x_min, y1=y_min, x2=x_max, y2=y_max)
                )
                current_y += step_y
            current_x += step_x

    def _compute_actual_bboxes(self):
        """PRIVATE. Converts normalized Vertex AI boxes to pixel coordinates."""
        self.bboxes_on_image = []

        for bbox in self.bboxes:
            if len(bbox) < 4:
                continue
            x_min = bbox[0] * self.width
            x_max = bbox[1] * self.width
            y_min = bbox[2] * self.height
            y_max = bbox[3] * self.height

            self.bboxes_on_image.append(
                PixelBox(x1=x_min, y1=y_min, x2=x_max, y2=y_max)
            )


def analyze_annotation_results(result: dict, *, local_file_uri: str) -> ProcessedGridImage:
    """Converts Vertex AI image object detection prediction to ProcessedGridImage.

    Args:
      result: dict containing ``{"prediction": {"bboxes": [...], "confidences": [...]}}``
      local_file_uri: filepath to a local copy of the image.

    Returns:
      ProcessedGridImage
    """
    bboxes = result["prediction"]["bboxes"]
    confidences = result["prediction"]["confidences"]

    with Image.open(local_file_uri) as image:
        width, height = image.size

    return ProcessedGridImage(
        width=width,
        height=height,
        local_file_uri=local_file_uri,
        bboxes=bboxes,
        confidences=confidences,
    )
