import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

from PIL import Image

import json
import os

DATASETS = {
    "nchu": ("NCHU_D5", {"train": 1080, "val": 308, "test": 154}, 5),
    "downy": ("DownyPowdery_2022", {"train": 710, "val": 347, "test": 347}, 2),
}

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        while block := stream.read(4 * 1024**2):
            digest.update(block)
        return digest.hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


ROOT = Path(__file__).resolve().parents[1] / "data"
SOURCE = ROOT / "clean_v2"
CACHE = ROOT / "train_cache_1280"
LONG_EDGE = 1280
ANNOTATION_FILE = "annotations/instances_train.json"


def prepare_image(source, stage, record):
    original_file = record["file_name"]
    image_path = source / original_file
    name = original_file + ".bmp"
    width, height = record["width"], record["height"]
    factor = min(1, LONG_EDGE / max(width, height))
    resized = (max(1, round(width * factor)), max(1, round(height * factor)))
    destination = stage / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        if rgb.size != (width, height):
            raise ValueError(f"COCO image dimensions differ from {image_path}")
        if rgb.size != resized:
            rgb = rgb.resize(resized, Image.Resampling.LANCZOS)
        rgb.save(destination)
    return record | {"file_name": name, "width": resized[0], "height": resized[1]}


def build(key, workers):
    dataset, splits, count = DATASETS[key]
    source = SOURCE / dataset
    destination = CACHE / dataset
    stage = CACHE / f"{dataset}.building"
    coco = read_json(source / ANNOTATION_FILE)
    annotation_digest = sha256(source / ANNOTATION_FILE)
    if destination.is_dir():
        status = read_json(destination / "cache.json")
        if status["source_annotations_sha256"] != annotation_digest:
            raise ValueError(f"Existing cache is from another COCO release: {destination}")
        return status
    if len(coco["images"]) != splits["train"] or len(coco["categories"]) != count:
        raise ValueError(f"Unexpected training release: {source}")

    (stage / "images/train").mkdir(parents=True, exist_ok=True)
    (stage / "annotations").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        images = list(pool.map(lambda image: prepare_image(source, stage, image), coco["images"]))
    scale = {}
    for old, new in zip(coco["images"], images, strict=True):
        scale[old["id"]] = new["width"] / old["width"], new["height"] / old["height"]

    annotations = []
    for original in coco["annotations"]:
        row = original.copy()
        sx, sy = scale[row["image_id"]]
        x, y, width, height = row["bbox"]
        row["bbox"] = [x * sx, y * sy, width * sx, height * sy]
        row["area"] *= sx * sy
        if row.get("segmentation"):
            if not isinstance(row["segmentation"], list):
                raise ValueError("The expected COCO release has bounding boxes or polygons")
            row["segmentation"] = [
                [value * (sy if index % 2 else sx) for index, value in enumerate(polygon)]
                for polygon in row["segmentation"]
            ]
        annotations.append(row)

    atomic_json(stage / ANNOTATION_FILE, coco | {"images": images, "annotations": annotations})
    source_ids = "\n".join(str(image["id"]) for image in images).encode()
    status = {
        "long_edge": LONG_EDGE,
        "resampling": "Pillow Lanczos",
        "storage": "lossless RGB BMP",
        "source_annotations_sha256": annotation_digest,
        "image_ids_sha256": hashlib.sha256(source_ids).hexdigest(),
        "images": len(images),
        "annotations": len(annotations),
    }
    atomic_json(stage / "cache.json", status)
    stage.replace(destination)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+", choices=("nchu", "downy"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for key in args.datasets:
        print(key, build(key, args.workers), flush=True)
