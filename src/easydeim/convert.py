"""YOLO (standard bbox format) -> COCO detection format converter.

Expects the common Ultralytics-style layout: one image paired with one label
`.txt` file of the same stem, each label line `class_id cx cy w h` (all
normalized 0-1, no polygon support -- for that, see
`data_scripts/yolo_polygon_to_coco.py`, a different project's script for a
different label format). Writes exactly the `data:` layout `data_spec.py`
expects (`train`/`val` subdirs, each with its own COCO json), so the result
plugs directly into a project yaml or `new_project_config()`.
"""

import json
import random
import shutil
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _load_classes(classes) -> list[str]:
    if isinstance(classes, (list, tuple)):
        return list(classes)
    return [line.strip() for line in Path(classes).read_text().splitlines() if line.strip()]


def _collect_pairs(images_dir: Path, labels_dir: Path) -> list[tuple[Path, Path]]:
    image_stems = {p.stem: p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    label_stems = {p.stem: p for p in labels_dir.glob("*.txt")}

    common = sorted(set(image_stems) & set(label_stems))
    for stem in sorted(set(image_stems) - set(label_stems)):
        print(f"Warning: no label file for image {image_stems[stem].name}, skipping")
    for stem in sorted(set(label_stems) - set(image_stems)):
        print(f"Warning: no image file for label {label_stems[stem].name}, skipping")

    return [(image_stems[stem], label_stems[stem]) for stem in common]


def _build_split(pairs: list[tuple[Path, Path]], out_split_dir: Path) -> tuple[list, list, int]:
    out_split_dir.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    next_image_id = next_ann_id = 1
    n_skipped = 0

    for image_path, label_path in pairs:
        with Image.open(image_path) as im:
            img_w, img_h = im.size

        image_id = next_image_id
        next_image_id += 1
        images.append({"id": image_id, "file_name": image_path.name, "width": img_w, "height": img_h})

        for line in label_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            fields = line.split()
            if len(fields) != 5:
                n_skipped += 1
                print(f"Warning: skipping malformed label line in {label_path.name}: {line!r}")
                continue

            class_id = int(fields[0])
            cx, cy, w, h = (float(v) for v in fields[1:])
            bw, bh = w * img_w, h * img_h
            x, y = (cx - w / 2) * img_w, (cy - h / 2) * img_h

            annotations.append({
                "id": next_ann_id,
                "image_id": image_id,
                "category_id": class_id,
                "bbox": [x, y, bw, bh],
                "area": bw * bh,
                "iscrowd": 0,
            })
            next_ann_id += 1

        shutil.copy2(image_path, out_split_dir / image_path.name)

    return images, annotations, n_skipped


def yolo_to_coco(images_dir, labels_dir, classes, out_dir, val_ratio: float = 0.2, seed: int = 42) -> dict:
    """Converts a standard-format YOLO dataset to COCO, split into train/val.

    `classes` is a list of class names, or a path to a newline-delimited
    classes file (class id = line number). Returns a dict shaped exactly like
    a project yaml's `data:` block (`{"train": {"images", "ann"}, "val": {...}}`,
    plus informational image/annotation counts), ready to pass straight into
    `new_project_config()` or a hand-written project yaml.
    """
    images_dir, labels_dir, out_dir = Path(images_dir), Path(labels_dir), Path(out_dir)
    names = _load_classes(classes)
    categories = [{"id": i, "name": n} for i, n in enumerate(names)]

    pairs = _collect_pairs(images_dir, labels_dir)
    if not pairs:
        raise ValueError(f"no image/label pairs found between {images_dir} and {labels_dir}")

    rng = random.Random(seed)
    shuffled = pairs[:]
    rng.shuffle(shuffled)
    n_val = round(len(shuffled) * val_ratio)
    val_pairs, train_pairs = shuffled[:n_val], shuffled[n_val:]

    result = {}
    total_skipped = 0
    for split_name, split_pairs in (("train", train_pairs), ("val", val_pairs)):
        split_dir = out_dir / split_name
        images, annotations, n_skipped = _build_split(split_pairs, split_dir)
        total_skipped += n_skipped

        coco = {"images": images, "annotations": annotations, "categories": categories}
        ann_path = split_dir / f"{split_name}.json"
        ann_path.write_text(json.dumps(coco))

        result[split_name] = {
            "images": str(split_dir), "ann": str(ann_path),
            "num_images": len(images), "num_annotations": len(annotations),
        }
        print(f"{split_name}: {len(images)} images, {len(annotations)} annotations -> {split_dir}")

    if total_skipped:
        print(f"Skipped {total_skipped} malformed label lines")

    return result
