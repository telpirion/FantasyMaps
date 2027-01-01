import os

from google.cloud import firestore

from fantasy_maps.image.image_metadata import ImageMetadata


def store_metadata_fs(
    *,
    project_id: str,
    img_metadata: ImageMetadata,
    collection_name: str,
):
    """Upserts image metadata into a Firestore collection.

    Arguments:
        project_id (str): the Google Cloud project to store these in
        img_metadata (ImageMetadata): the image's metadata
        collection_name (str): the Firestore collection to store the data in
    """

    client = firestore.Client(project=project_id)

    img_dict = dict(img_metadata.to_dict())

    # clean up the data a little bit before upserting
    file_name = os.path.basename(img_metadata.path)
    img_dict.pop("path", None)
    img_dict["filename"] = file_name
    uid = img_metadata.uid

    # upsert the dict directly into Firestore!
    client.collection(collection_name).document(uid).set(img_dict)

