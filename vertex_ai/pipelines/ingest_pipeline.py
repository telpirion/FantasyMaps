"""KFP v2 pipeline: scrape Reddit battlemaps -> GCS -> batch predict -> Firestore -> shard large maps."""

from typing import NamedTuple

from kfp import compiler, dsl
from kfp.dsl import component

BASE_IMAGE = "python:3.11"


@component(
    base_image=BASE_IMAGE,
    packages_to_install=[
        "praw>=7.7.0",
        "google-cloud-secret-manager>=2.18.0",
        "google-cloud-storage>=2.16.0",
        "pandas>=2.2.0",
    ],
)
def scrape_reddit_op(
    secret_name: str,
    subreddit_name: str,
    gcs_bucket_name: str,
    gcs_prefix_name: str,
    project_id: str,
    limit: int,
) -> str:
    """Fetches recent battlemap posts with NxM dimensions from Reddit and writes a CSV to GCS."""
    from datetime import datetime, timezone
    import json
    import pandas as pd
    import praw
    from google.cloud import secretmanager, storage

    secret_client = secretmanager.SecretManagerServiceClient()
    secret_resource_name = f"projects/{project_id}/secrets/{secret_name}/versions/latest"
    response = secret_client.access_secret_version(request={"name": secret_resource_name})
    creds = json.loads(response.payload.data.decode("utf-8"))

    reddit = praw.Reddit(
        client_id=creds["client_id"],
        client_secret=creds["secret"],
        user_agent=creds["user_agent"],
    )

    rows = [
        {"Title": s.title, "Post": s.selftext, "ID": s.id, "URL": s.url}
        for s in reddit.subreddit(subreddit_name).hot(limit=limit)
    ]
    df = pd.DataFrame(rows, columns=["Title", "Post", "ID", "URL"])
    if not df.empty:
        has_image = df["URL"].str.contains(r"\.(?:jpg|jpeg|png)(?:\?|$)", case=False, regex=True, na=False)
        has_dims = df["Title"].str.contains(r"\d+[xX]\d+", regex=True, na=False)
        df = df[has_image & has_dims].reset_index(drop=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    prefix = gcs_prefix_name.strip("/")
    csv_blob_path = f"{prefix}/_reddit-scraped-{subreddit_name}-{timestamp}.csv"

    storage_client = storage.Client(project=project_id)
    bucket = storage_client.bucket(gcs_bucket_name)
    bucket.blob(csv_blob_path).upload_from_string(df.to_csv(index=False), content_type="text/csv")
    return csv_blob_path


@component(
    base_image=BASE_IMAGE,
    packages_to_install=[
        "google-cloud-firestore>=2.16.0",
        "google-cloud-storage>=2.16.0",
        "pandas>=2.2.0",
        "requests>=2.31.0",
    ],
)
def stage_images_op(
    project_id: str,
    gcs_bucket_name: str,
    gcs_prefix_name: str,
    collection_name: str,
    csv_input_file: str,
) -> NamedTuple(
    "StageOutputs",
    [
        ("batch_predict_file_uri", str),
        ("posts_csv_file", str),
        ("new_images_count", int),
    ],
):
    """Downloads new Reddit map images, deduplicates via SHA-1 against Firestore, and stages to GCS."""
    from datetime import datetime, timezone
    import hashlib
    from io import BytesIO
    import json
    import os
    import re

    import pandas as pd
    import requests
    from google.cloud import firestore, storage

    def make_safe_filename(title: str, url: str) -> str:
        dims_match = re.findall(r"\d+[xX]\d+", title)
        if not dims_match:
            return ""
        cols, rows = re.split(r"[xX]", dims_match[0])
        words = re.findall(r"[a-zA-Z0-9]+", title.lower())[:6]
        stem = "_".join(words) or "map"
        ext = os.path.splitext(url.split("?")[0])[1].lower()
        if ext not in (".jpg", ".jpeg", ".png"):
            ext = ".jpg"
        return f"{stem}.{cols}x{rows}{ext}"

    storage_client = storage.Client(project=project_id)
    bucket = storage_client.bucket(gcs_bucket_name)
    firestore_client = firestore.Client(project=project_id)
    collection_ref = firestore_client.collection(collection_name)

    csv_bytes = bucket.blob(csv_input_file).download_as_bytes()
    jpg_df = pd.read_csv(BytesIO(csv_bytes))

    prefix = gcs_prefix_name.strip("/")
    batch_inputs = []
    staged_rows = []
    seen_hashes = set()

    for _, row in jpg_df.iterrows():
        url = str(row.get("URL", ""))
        title = str(row.get("Title", ""))
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code != 200 or not resp.content:
                continue
        except requests.RequestException:
            continue

        content = resp.content
        uid = hashlib.sha1(content).hexdigest()
        if uid in seen_hashes:
            continue
        if collection_ref.document(uid).get().exists:
            continue
        seen_hashes.add(uid)

        file_name = make_safe_filename(title, url)
        if not file_name:
            continue

        mime = "image/png" if file_name.endswith(".png") else "image/jpeg"
        blob_name = f"{prefix}/{file_name}"
        img_gcs_uri = f"gs://{gcs_bucket_name}/{blob_name}"

        bucket.blob(blob_name).upload_from_string(content, content_type=mime)

        row_dict = row.to_dict()
        row_dict["URI"] = img_gcs_uri
        row_dict["UID"] = uid
        row_dict["Filename"] = file_name
        staged_rows.append(row_dict)
        batch_inputs.append({"content": img_gcs_uri, "mimeType": mime})

    staged_df = pd.DataFrame(staged_rows)
    bucket.blob(csv_input_file).upload_from_string(
        staged_df.to_csv(index=False), content_type="text/csv"
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    bpi_blob_path = f"{prefix}/_batch_prediction_input_{timestamp}.jsonl"
    bpi_text = "\n".join(json.dumps(item) for item in batch_inputs)
    bucket.blob(bpi_blob_path).upload_from_string(bpi_text, content_type="application/jsonl")

    return (f"gs://{gcs_bucket_name}/{bpi_blob_path}", csv_input_file, len(batch_inputs))


@component(
    base_image=BASE_IMAGE,
    packages_to_install=["google-cloud-aiplatform>=1.60.0"],
)
def batch_predict_op(
    project_id: str,
    location: str,
    model_resource_name: str,
    job_display_name: str,
    gcs_input_file: str,
    gcs_output_dir: str,
    new_images_count: int,
) -> str:
    """Runs a Vertex AI batch prediction job to validate gridlines on newly staged maps."""
    from google.cloud import aiplatform

    if new_images_count <= 0:
        return ""

    aiplatform.init(project=project_id, location=location)
    model = aiplatform.Model(model_resource_name)
    job = model.batch_predict(
        job_display_name=job_display_name,
        gcs_source=gcs_input_file,
        gcs_destination_prefix=gcs_output_dir,
        sync=True,
    )
    job.wait()
    return job.output_info.gcs_output_directory


@component(
    base_image=BASE_IMAGE,
    packages_to_install=[
        "Pillow>=10.0.0",
        "google-cloud-firestore>=2.16.0",
        "google-cloud-storage>=2.16.0",
        "pandas>=2.2.0",
    ],
)
def ingest_to_firestore_op(
    project_id: str,
    collection_name: str,
    gcs_bucket_name: str,
    csv_input_file: str,
    batch_prediction_uri: str,
    threshold: float,
    percentage: float,
) -> NamedTuple(
    "FirestoreOutputs",
    [
        ("usable_count", int),
        ("unusable_count", int),
        ("stored_count", int),
    ],
):
    """Filters batch prediction results and upserts validated map metadata & bboxes into Firestore."""
    from io import BytesIO
    import json
    import re

    import pandas as pd
    from PIL import Image
    from google.cloud import firestore, storage

    if not batch_prediction_uri:
        return (0, 0, 0)

    storage_client = storage.Client(project=project_id)
    bucket = storage_client.bucket(gcs_bucket_name)
    firestore_client = firestore.Client(project=project_id)
    collection_ref = firestore_client.collection(collection_name)

    bp_prefix = batch_prediction_uri.replace(f"gs://{gcs_bucket_name}/", "").lstrip("/")
    usable_uris = set()
    unusable_uris = set()

    for blob in bucket.list_blobs(prefix=bp_prefix):
        if not blob.name.endswith(".jsonl"):
            continue
        lines = blob.download_as_bytes().decode("utf-8").splitlines()
        for line in lines:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            image_uri = obj.get("instance", {}).get("content", "")
            confs = sorted(obj.get("prediction", {}).get("confidences", []), reverse=True)
            if not image_uri:
                continue
            if not confs:
                unusable_uris.add(image_uri)
                continue
            idx = min(len(confs) - 1, max(0, int(len(confs) * percentage)))
            if confs[idx] >= threshold:
                usable_uris.add(image_uri)
            else:
                unusable_uris.add(image_uri)

    csv_bytes = bucket.blob(csv_input_file).download_as_bytes()
    if not csv_bytes.strip():
        return (len(usable_uris), len(unusable_uris), 0)
    jpg_df = pd.read_csv(BytesIO(csv_bytes))

    stored = 0
    for _, row in jpg_df.iterrows():
        gcs_uri = str(row.get("URI", ""))
        uid = str(row.get("UID", ""))
        filename = str(row.get("Filename", ""))
        if not gcs_uri or not uid or gcs_uri in unusable_uris:
            continue

        blob_path = gcs_uri.replace(f"gs://{gcs_bucket_name}/", "").lstrip("/")
        img_bytes = bucket.blob(blob_path).download_as_bytes()
        with Image.open(BytesIO(img_bytes)) as img:
            w, h = img.size

        dims_match = re.findall(r"\.(\d+)[xX](\d+)\.", filename)
        if not dims_match:
            continue
        cols, rows = int(dims_match[-1][0]), int(dims_match[-1][1])
        if cols <= 0 or rows <= 0 or w <= 0 or h <= 0:
            continue

        # Fix swapped RxC vs CxR titles automatically
        orig_ratio = max((w / cols) / (h / rows), (h / rows) / (w / cols))
        swap_ratio = max((w / rows) / (h / cols), (h / cols) / (w / rows))
        if orig_ratio > 1.35 and swap_ratio < 1.2 and swap_ratio < orig_ratio:
            cols, rows = rows, cols

        exact_cw = w / cols
        exact_ch = h / rows
        vtt = {
            "cellsOffsetX": 0,
            "cellsOffsetY": 0,
            "cellOffsetX": 0,
            "cellOffsetY": 0,
            "imageWidth": int(w),
            "imageHeight": int(h),
            "cellWidth": int(round(exact_cw)),
            "cellHeight": int(round(exact_ch)),
        }

        needs_sharding = (cols * rows) > 500
        bboxes = []
        if not needs_sharding and cols > 2 and rows > 2:
            for r in range(1, rows - 1):
                y_min = max(0.0, (r * exact_ch - 1) / h)
                y_max = min(1.0, ((r + 1) * exact_ch + 1) / h)
                for c in range(1, cols - 1):
                    x_min = max(0.0, (c * exact_cw - 1) / w)
                    x_max = min(1.0, ((c + 1) * exact_cw + 1) / w)
                    bboxes.append(
                        {
                            "xMin": x_min,
                            "xMax": x_max,
                            "yMin": y_min,
                            "yMax": y_max,
                            "displayName": "cell",
                        }
                    )

        doc = {
            "uid": uid,
            "rid": str(row.get("ID", "")),
            "title": str(row.get("Title", "")),
            "url": str(row.get("URL", "")),
            "gcs_uri": gcs_uri,
            "filename": filename,
            "width": int(w),
            "height": int(h),
            "columns": cols,
            "rows": rows,
            "cell_width": int(round(exact_cw)),
            "cell_height": int(round(exact_ch)),
            "cell_offset_x": 0,
            "cell_offset_y": 0,
            "vtt": vtt,
            "bboxes": bboxes,
            "is_shard": False,
            "parent_uid": "",
            "needs_sharding": needs_sharding,
            "is_usable": gcs_uri in usable_uris,
            "source": "ScrapedData",
        }
        collection_ref.document(uid).set(doc)
        stored += 1

    return (len(usable_uris), len(unusable_uris), stored)


@component(
    base_image=BASE_IMAGE,
    packages_to_install=[
        "Pillow>=10.0.0",
        "google-cloud-firestore>=2.16.0",
        "google-cloud-storage>=2.16.0",
    ],
)
def shard_large_maps_op(
    project_id: str,
    collection_name: str,
    gcs_bucket_name: str,
    gcs_prefix_name: str,
    shard_cols: int = 20,
    shard_rows: int = 20,
    min_remainder_cells: int = 4,
) -> int:
    """Shards large maps (>500 cells) using exact floating-point grid alignment."""
    import hashlib
    from io import BytesIO
    import os
    import re

    from PIL import Image
    from google.cloud import firestore, storage

    storage_client = storage.Client(project=project_id)
    bucket = storage_client.bucket(gcs_bucket_name)
    firestore_client = firestore.Client(project=project_id)
    collection_ref = firestore_client.collection(collection_name)

    prefix = gcs_prefix_name.strip("/")
    docs = collection_ref.where("needs_sharding", "==", True).where("is_usable", "==", True).stream()

    shards_created = 0
    for snap in docs:
        parent = snap.to_dict()
        parent_uid = snap.id
        gcs_uri = parent.get("gcs_uri", "")
        filename = parent.get("filename", "")
        cols = int(parent.get("columns", 0))
        rows = int(parent.get("rows", 0))
        w = int(parent.get("width", 0))
        h = int(parent.get("height", 0))
        if not gcs_uri or cols <= 0 or rows <= 0 or w <= 0 or h <= 0:
            continue

        blob_path = gcs_uri.replace(f"gs://{gcs_bucket_name}/", "").lstrip("/")
        img_bytes = bucket.blob(blob_path).download_as_bytes()

        eff_cols = min(cols, shard_cols)
        eff_rows = min(rows, shard_rows)
        cell_w = w / cols
        cell_h = h / rows

        col_slices = []
        c = 0
        while c + eff_cols <= cols:
            col_slices.append((c, eff_cols))
            c += eff_cols
        if cols - c >= min_remainder_cells:
            col_slices.append((c, cols - c))

        row_slices = []
        r = 0
        while r + eff_rows <= rows:
            row_slices.append((r, eff_rows))
            r += eff_rows
        if rows - r >= min_remainder_cells:
            row_slices.append((r, rows - r))

        stem, ext = os.path.splitext(filename)
        stem = re.sub(r"\.\d+[xX]\d+$", "", stem)
        ext = ext or ".jpg"

        with Image.open(BytesIO(img_bytes)) as img:
            for start_r, s_rows in row_slices:
                for start_c, s_cols in col_slices:
                    x_min = max(0, min(w, round(start_c * cell_w)))
                    y_min = max(0, min(h, round(start_r * cell_h)))
                    x_max = max(x_min, min(w, round((start_c + s_cols) * cell_w)))
                    y_max = max(y_min, min(h, round((start_r + s_rows) * cell_h)))
                    if x_max <= x_min or y_max <= y_min:
                        continue

                    shard_img = img.crop((x_min, y_min, x_max, y_max))
                    if ext.lower() in (".jpg", ".jpeg") and shard_img.mode not in ("RGB", "L"):
                        shard_img = shard_img.convert("RGB")

                    buf = BytesIO()
                    fmt = "PNG" if ext.lower() == ".png" else "JPEG"
                    shard_img.save(buf, format=fmt)
                    shard_bytes = buf.getvalue()
                    shard_uid = hashlib.sha1(shard_bytes).hexdigest()

                    shard_name = f"{stem}.{x_min}_{y_min}.{s_cols}x{s_rows}{ext}"
                    shard_blob_path = f"{prefix}/shards/{shard_name}"
                    shard_gcs_uri = f"gs://{gcs_bucket_name}/{shard_blob_path}"
                    mime = "image/png" if fmt == "PNG" else "image/jpeg"
                    bucket.blob(shard_blob_path).upload_from_string(shard_bytes, content_type=mime)

                    sw, sh = shard_img.size
                    scw = sw / s_cols
                    sch = sh / s_rows
                    bboxes = []
                    if s_cols > 2 and s_rows > 2:
                        for sr in range(1, s_rows - 1):
                            by1 = max(0.0, (sr * sch - 1) / sh)
                            by2 = min(1.0, ((sr + 1) * sch + 1) / sh)
                            for sc in range(1, s_cols - 1):
                                bx1 = max(0.0, (sc * scw - 1) / sw)
                                bx2 = min(1.0, ((sc + 1) * scw + 1) / sw)
                                bboxes.append(
                                    {
                                        "xMin": bx1,
                                        "xMax": bx2,
                                        "yMin": by1,
                                        "yMax": by2,
                                        "displayName": "cell",
                                    }
                                )

                    shard_doc = {
                        "uid": shard_uid,
                        "rid": parent.get("rid", ""),
                        "title": parent.get("title", ""),
                        "url": parent.get("url", ""),
                        "gcs_uri": shard_gcs_uri,
                        "filename": shard_name,
                        "width": sw,
                        "height": sh,
                        "columns": s_cols,
                        "rows": s_rows,
                        "cell_width": int(round(scw)),
                        "cell_height": int(round(sch)),
                        "cell_offset_x": 0,
                        "cell_offset_y": 0,
                        "vtt": {
                            "cellsOffsetX": 0,
                            "cellsOffsetY": 0,
                            "cellOffsetX": 0,
                            "cellOffsetY": 0,
                            "imageWidth": sw,
                            "imageHeight": sh,
                            "cellWidth": int(round(scw)),
                            "cellHeight": int(round(sch)),
                        },
                        "bboxes": bboxes,
                        "is_shard": True,
                        "parent_uid": parent_uid,
                        "needs_sharding": False,
                        "is_usable": True,
                        "source": "TrainingData",
                    }
                    collection_ref.document(shard_uid).set(shard_doc)
                    shards_created += 1

        collection_ref.document(parent_uid).update({"needs_sharding": False})

    return shards_created


@dsl.pipeline(
    name="fantasy-maps-ingest-pipeline",
    description="Scrapes battlemaps from Reddit, validates gridlines via batch prediction, stores metadata in Firestore, and shards large maps.",
)
def fantasy_maps_ingest_pipeline(
    project_id: str,
    location: str = "us-central1",
    gcs_bucket: str = "fantasy-maps",
    gcs_prefix: str = "ScrapedData",
    collection_name: str = "FantasyMaps",
    secret_name: str = "reddit-api-key",
    subreddit_name: str = "battlemaps",
    limit: int = 100,
    model_resource_name: str = "",
    gcs_bp_output: str = "gs://fantasy-maps/BatchPredictionOutput",
    threshold: float = 0.3,
    percentage: float = 0.1,
    shard_cols: int = 20,
    shard_rows: int = 20,
):
    scrape_task = scrape_reddit_op(
        secret_name=secret_name,
        subreddit_name=subreddit_name,
        gcs_bucket_name=gcs_bucket,
        gcs_prefix_name=gcs_prefix,
        project_id=project_id,
        limit=limit,
    )
    scrape_task.set_caching_options(False)

    stage_task = stage_images_op(
        project_id=project_id,
        gcs_bucket_name=gcs_bucket,
        gcs_prefix_name=gcs_prefix,
        collection_name=collection_name,
        csv_input_file=scrape_task.output,
    )
    stage_task.set_caching_options(False)

    bp_task = batch_predict_op(
        project_id=project_id,
        location=location,
        model_resource_name=model_resource_name,
        job_display_name="fantasy-maps-validate-scraped",
        gcs_input_file=stage_task.outputs["batch_predict_file_uri"],
        gcs_output_dir=gcs_bp_output,
        new_images_count=stage_task.outputs["new_images_count"],
    )

    fs_task = ingest_to_firestore_op(
        project_id=project_id,
        collection_name=collection_name,
        gcs_bucket_name=gcs_bucket,
        csv_input_file=stage_task.outputs["posts_csv_file"],
        batch_prediction_uri=bp_task.output,
        threshold=threshold,
        percentage=percentage,
    )

    shard_task = shard_large_maps_op(
        project_id=project_id,
        collection_name=collection_name,
        gcs_bucket_name=gcs_bucket,
        gcs_prefix_name=gcs_prefix,
        shard_cols=shard_cols,
        shard_rows=shard_rows,
    )
    shard_task.after(fs_task)


def compile_ingest_pipeline(output_path: str) -> str:
    compiler.Compiler().compile(
        pipeline_func=fantasy_maps_ingest_pipeline,
        package_path=output_path,
    )
    return output_path
