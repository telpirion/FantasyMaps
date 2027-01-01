import os

from google.cloud import storage

from fantasy_maps.image import ImageMetadata


def store_image_gcs(
    *,
    project_id: str,
    img_metadata: ImageMetadata,
    bucket_name: str,
    prefix: str,
):
    """Copies a local image to Google Cloud Storage.

    Arguments:
        project_id (str): the Google Cloud Project ID to use
        img_metadata (ImageMetadata): Metadata of the file to save
        bucket_name (str): the Cloud Storage bucket to use
        prefix (str): the prefix or "folder" to use in the bucket

    Returns:
        String. The Cloud Storage URI of the image.
    """

    storage_client = storage.Client(project=project_id)
    bucket = storage_client.bucket(bucket_name)

    local_path = img_metadata.path
    file_name = os.path.basename(local_path)
    clean_prefix = prefix.strip("/")
    blob_name = f"{clean_prefix}/{file_name}" if clean_prefix else file_name
    img_gcs_uri = f"gs://{bucket_name}/{blob_name}"

    file_blob = bucket.blob(blob_name)
    file_blob.upload_from_filename(local_path)

    return img_gcs_uri
