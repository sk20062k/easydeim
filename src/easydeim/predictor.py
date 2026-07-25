"""Shared inference path for .test()/.infer(): one _DeployModel (factored out of
the duplicated Model(nn.Module) pattern in upstream torch_inf.py/export_onnx.py),
letterbox-aware preprocessing, and dispatch over image / directory / video sources.
"""

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from ._vendor import ensure_vendor_on_path, get_vendor_root
from .registry import ModelSpec
from .results import Results

ensure_vendor_on_path()

from engine.core.yaml_config import YAMLConfig  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


class _DeployModel(nn.Module):
    """Same wrapper pattern as upstream tools/inference/torch_inf.py and
    tools/deployment/export_onnx.py, factored into one place."""

    def __init__(self, cfg: YAMLConfig, state_dict: dict):
        super().__init__()
        cfg.model.load_state_dict(state_dict)
        self.model = cfg.model.deploy()
        self.postprocessor = cfg.postprocessor.deploy()

    def forward(self, images, orig_target_sizes, letterbox_scale=None, letterbox_pad=None):
        outputs = self.model(images)
        return self.postprocessor(outputs, orig_target_sizes, letterbox_scale=letterbox_scale, letterbox_pad=letterbox_pad)


def build_inference_config(model_spec: ModelSpec, num_classes: int, imgsz: tuple[int, int]) -> YAMLConfig:
    base_cfg_path = get_vendor_root() / model_spec.config_rel_path
    h, w = imgsz
    cfg = YAMLConfig(str(base_cfg_path), num_classes=num_classes, eval_spatial_size=[h, w])
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    return cfg


def load_checkpoint_state(path: str | Path) -> dict:
    checkpoint = torch.load(str(path), map_location="cpu")
    return checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]


def letterbox_preprocess(im: Image.Image, size: tuple[int, int], fill: int = 114):
    """Mirrors vendor_patches/0001-letterbox-support.patch's LetterBox transform math
    exactly, so train/val/inference all resize the same way."""
    w, h = im.size
    target_h, target_w = size
    scale = min(target_h / h, target_w / w)
    new_h, new_w = round(h * scale), round(w * scale)
    pad_h, pad_w = target_h - new_h, target_w - new_w
    top, left = pad_h // 2, pad_w // 2

    resized = im.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (target_w, target_h), (fill, fill, fill))
    canvas.paste(resized, (left, top))

    tensor = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return tensor, scale, (left, top), (w, h)


def plain_resize_preprocess(im: Image.Image, size: tuple[int, int]):
    """Plain stretch-resize (no aspect-ratio preservation) -- the fallback
    when letterbox is disabled. No scale/pad tracking needed: PostProcessor's
    plain `orig_target_sizes` branch (used whenever letterbox_scale/pad are
    None) already inverts a straight per-axis stretch correctly."""
    w, h = im.size
    target_h, target_w = size
    resized = im.resize((target_w, target_h), Image.BILINEAR)
    tensor = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return tensor, (w, h)


class Predictor:
    def __init__(self, cfg: YAMLConfig, weights_path: str | Path, names: dict, imgsz: tuple[int, int],
                 device: str | None = None, letterbox: bool = True, fill: int = 114):
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        state = load_checkpoint_state(weights_path)
        self.model = _DeployModel(cfg, state).to(self.device).eval()
        self.names = names
        self.imgsz = imgsz
        self.letterbox = letterbox
        self.fill = fill

    @torch.no_grad()
    def _predict_pil(self, im: Image.Image, path: str | None, gt: tuple | None = None) -> Results:
        if self.letterbox:
            tensor, scale, (left, top), (w, h) = letterbox_preprocess(im, self.imgsz, fill=self.fill)
            lb_scale = torch.tensor([scale], dtype=torch.float32, device=self.device)
            lb_pad = torch.tensor([[left, top]], dtype=torch.float32, device=self.device)
        else:
            tensor, (w, h) = plain_resize_preprocess(im, self.imgsz)
            lb_scale = lb_pad = None
        tensor = tensor.to(self.device)
        orig_size = torch.tensor([[w, h]], device=self.device)

        labels, boxes, scores = self.model(tensor, orig_size, letterbox_scale=lb_scale, letterbox_pad=lb_pad)

        gt_boxes = gt_labels = None
        if gt is not None:
            gt_boxes, gt_labels = gt

        return Results(
            boxes=boxes[0].cpu().numpy(),
            scores=scores[0].cpu().numpy(),
            labels=labels[0].cpu().numpy(),
            names=self.names,
            orig_img=np.asarray(im.convert("RGB")),
            path=path,
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
        )

    def predict_source(self, source) -> Iterator[Results]:
        if isinstance(source, (Image.Image,)):
            yield self._predict_pil(source, None)
            return
        if isinstance(source, np.ndarray):
            yield self._predict_pil(Image.fromarray(source), None)
            return

        path = Path(source)
        if path.is_dir():
            for p in sorted(path.iterdir()):
                if p.suffix.lower() in IMAGE_EXTS:
                    yield self._predict_pil(Image.open(p).convert("RGB"), str(p))
            return

        if path.suffix.lower() in VIDEO_EXTS:
            yield from self._predict_video(path)
            return

        yield self._predict_pil(Image.open(path).convert("RGB"), str(path))

    def _predict_video(self, path: Path) -> Iterator[Results]:
        cap = cv2.VideoCapture(str(path))
        try:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                yield self._predict_pil(im, f"{path.stem}_frame{idx:06d}")
                idx += 1
        finally:
            cap.release()
