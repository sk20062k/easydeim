"""Dataset spec: COCO json + image dirs + class names, parsed from a project config."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DatasetSpec:
    train_img_dir: Path
    train_ann_file: Path
    val_img_dir: Path
    val_ann_file: Path
    num_classes: int
    names: list[str]


def _read_categories(ann_file: Path) -> list[str]:
    with open(ann_file) as f:
        data = json.load(f)
    cats = sorted(data.get("categories", []), key=lambda c: c["id"])
    if not cats:
        raise ValueError(f"{ann_file} has no 'categories' -- cannot infer class names/count")
    return [c["name"] for c in cats]


def build_dataset_spec(data_cfg: dict) -> DatasetSpec:
    """`data_cfg` is the `data:` block of a project config:

        data:
          train: {images: ..., ann: ...}
          val:   {images: ..., ann: ...}
          names: [cls0, cls1, ...]   # optional, inferred from train ann's categories if omitted
    """
    train_img_dir = Path(data_cfg["train"]["images"]).expanduser().resolve()
    train_ann_file = Path(data_cfg["train"]["ann"]).expanduser().resolve()
    val_img_dir = Path(data_cfg["val"]["images"]).expanduser().resolve()
    val_ann_file = Path(data_cfg["val"]["ann"]).expanduser().resolve()

    for p in (train_img_dir, val_img_dir):
        if not p.is_dir():
            raise FileNotFoundError(f"image directory not found: {p}")
    for p in (train_ann_file, val_ann_file):
        if not p.is_file():
            raise FileNotFoundError(f"COCO annotation file not found: {p}")

    names = data_cfg.get("names")
    if names is None:
        names = _read_categories(train_ann_file)

    return DatasetSpec(
        train_img_dir=train_img_dir,
        train_ann_file=train_ann_file,
        val_img_dir=val_img_dir,
        val_ann_file=val_ann_file,
        num_classes=len(names),
        names=list(names),
    )
