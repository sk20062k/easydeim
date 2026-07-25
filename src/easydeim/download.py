"""Fetches pretrained checkpoints from the original upstream Google Drive links via gdown."""

from pathlib import Path

from .registry import ModelSpec

CACHE_DIR = Path.home() / ".cache" / "easydeim" / "checkpoints"


def get_checkpoint(spec: ModelSpec, cache_dir: Path | None = None) -> Path:
    cache_dir = cache_dir or CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"{spec.name}.pth"

    if dest.exists():
        return dest

    import gdown

    print(f"Downloading pretrained weights for '{spec.name}' via gdown (COCO AP {spec.reported_ap})...")
    tmp = dest.with_suffix(".pth.part")
    gdown.download(id=spec.gdrive_id, output=str(tmp), quiet=False)
    if not tmp.exists():
        raise RuntimeError(
            f"gdown failed to fetch checkpoint for '{spec.name}' "
            f"(id={spec.gdrive_id}). Download manually from "
            f"https://drive.google.com/file/d/{spec.gdrive_id}/view and place it at {dest}"
        )
    tmp.rename(dest)
    return dest


def resolve_weights(weights: str | None, spec: ModelSpec) -> Path | None:
    """`weights` is "auto" | a local path | None (no pretrained weights)."""
    if weights is None:
        return None
    if weights == "auto":
        return get_checkpoint(spec)
    path = Path(weights).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"weights file not found: {path}")
    return path
