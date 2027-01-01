#!/usr/bin/env python3
"""Compiles all Fantasy Maps KFP v2 Vertex AI pipelines into YAML specs."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vertex_ai.pipelines.ingest_pipeline import compile_ingest_pipeline
from vertex_ai.pipelines.training_pipeline import compile_training_pipeline


def main() -> int:
    artifacts_dir = os.path.join(ROOT, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    ingest_yaml = os.path.join(artifacts_dir, "reddit_scraper_pipeline_job.yaml")
    train_yaml = os.path.join(artifacts_dir, "dnd_maps_training_pipeline.yaml")

    compile_ingest_pipeline(ingest_yaml)
    print(f"Compiled ingest pipeline -> {ingest_yaml}")

    compile_training_pipeline(train_yaml)
    print(f"Compiled training pipeline -> {train_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
