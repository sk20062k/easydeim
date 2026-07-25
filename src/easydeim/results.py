"""Clean per-image detection result: .plot() / .save() / .to_json() -- fixes the
upstream inference scripts' fixed-output-filename, no-JSON, no-return-value limitations.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
]


def _color(label: int):
    return _PALETTE[label % len(_PALETTE)]


@dataclass
class Results:
    boxes: np.ndarray  # (N, 4) xyxy, original-image pixel scale
    scores: np.ndarray  # (N,)
    labels: np.ndarray  # (N,) int class ids
    names: dict
    orig_img: np.ndarray  # HWC uint8 RGB
    path: str | None = None
    gt_boxes: np.ndarray | None = field(default=None, repr=False)
    gt_labels: np.ndarray | None = field(default=None, repr=False)

    def _keep(self, conf: float) -> np.ndarray:
        return self.scores >= conf

    def plot(self, conf: float = 0.25, show_gt: bool = True) -> np.ndarray:
        """Returns an HWC uint8 RGB array with boxes drawn (predictions solid, GT dashed-style thin)."""
        img = self.orig_img.copy()
        keep = self._keep(conf)
        for box, label, score in zip(self.boxes[keep], self.labels[keep], self.scores[keep]):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            color = _color(int(label))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            name = self.names.get(int(label), str(int(label)))
            text = f"{name} {score:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, max(0, y1 - th - 4)), (x1 + tw + 2, y1), color, -1)
            cv2.putText(img, text, (x1 + 1, max(0, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        if show_gt and self.gt_boxes is not None:
            for box, label in zip(self.gt_boxes, self.gt_labels):
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 1)
        return img

    def save(self, path: str | Path | None = None, conf: float = 0.25) -> str:
        if path is None:
            stem = Path(self.path).stem if self.path else "result"
            path = f"{stem}_pred.jpg"
        path = str(path)
        img = cv2.cvtColor(self.plot(conf=conf), cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, img)
        return path

    def to_json(self, conf: float = 0.25) -> list[dict]:
        keep = self._keep(conf)
        out = []
        for box, label, score in zip(self.boxes[keep], self.labels[keep], self.scores[keep]):
            out.append({
                "bbox": [float(v) for v in box],
                "score": float(score),
                "label": int(label),
                "name": self.names.get(int(label), str(int(label))),
            })
        return out

    def save_json(self, path: str | Path, conf: float = 0.25) -> str:
        path = str(path)
        with open(path, "w") as f:
            json.dump(self.to_json(conf=conf), f, indent=2)
        return path
