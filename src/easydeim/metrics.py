"""Validation metrics: PR/P/R/F1-vs-confidence curves (derived from the COCOeval
object DetSolver.val()/fit() already computes and saves to `eval.pth`) plus a
confusion matrix (a fresh, independent IoU-matching implementation -- not
ported from ultralytics, which is AGPL-3.0 and would impose copyleft
obligations here; sort-by-confidence + IoU-threshold matching is standard,
generic detection-evaluation methodology, safe to reimplement independently).
"""

from pathlib import Path

import numpy as np
import torch


def load_coco_eval(output_dir: str | Path) -> dict | None:
    path = Path(output_dir) / "eval.pth"
    if not path.is_file():
        return None
    return torch.load(str(path), map_location="cpu")


def _iou_index(iou_thrs: np.ndarray, target: float = 0.5) -> int:
    idx = int(np.argmin(np.abs(np.asarray(iou_thrs) - target)))
    return idx


def extract_curves(coco_eval: dict, names: dict, iou_target: float = 0.5) -> dict:
    """Returns per-class + mean arrays for PR/P/R/F1 curves, all sharing the
    COCOeval-computed 101-point recall axis (`params.recThrs`) and the paired
    confidence (`scores`) at each of those points.
    """
    params = coco_eval["params"]
    iou_i = _iou_index(params.iouThrs, iou_target)
    area_i = 0  # 'all'
    maxdet_i = len(params.maxDets) - 1  # largest maxDets

    precision = np.asarray(coco_eval["precision"])[iou_i, :, :, area_i, maxdet_i]  # (R, K)
    scores = np.asarray(coco_eval["scores"])[iou_i, :, :, area_i, maxdet_i]  # (R, K)
    rec_thrs = np.asarray(params.recThrs)  # (R,)

    num_classes = precision.shape[1]
    per_class = {}
    for k in range(num_classes):
        p = precision[:, k]
        valid = p > -1  # pycocotools marks absent classes with -1
        conf = scores[:, k]
        rec = rec_thrs.copy()
        pk = np.where(valid, p, 0.0)
        f1 = np.where((pk + rec) > 0, 2 * pk * rec / np.clip(pk + rec, 1e-9, None), 0.0)
        cat_id = params.catIds[k] if hasattr(params, "catIds") else k
        per_class[cat_id] = {
            "name": names.get(cat_id, str(cat_id)),
            "recall": rec,
            "precision": pk,
            "confidence": conf,
            "f1": f1,
            "valid": valid,
        }

    mean_precision = np.mean([c["precision"] for c in per_class.values()], axis=0)
    return {"per_class": per_class, "recall_axis": rec_thrs, "mean_precision": mean_precision}


def _box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4), b: (M,4) xyxy -> (N,M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def build_confusion_matrix(per_image, num_classes: int, conf: float = 0.25, iou_thr: float = 0.5) -> np.ndarray:
    """`per_image` is an iterable of (pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels).
    Returns a (num_classes+1, num_classes+1) matrix; row/col `num_classes` is
    the "background" bucket (row = false negative, col = false positive).
    """
    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)
    bg = num_classes

    for pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels in per_image:
        keep = pred_scores >= conf
        pred_boxes, pred_labels, pred_scores = pred_boxes[keep], pred_labels[keep], pred_scores[keep]

        order = np.argsort(-pred_scores)
        pred_boxes, pred_labels = pred_boxes[order], pred_labels[order]

        matched_gt = np.zeros(len(gt_boxes), dtype=bool)
        ious = _box_iou(pred_boxes, gt_boxes) if len(gt_boxes) else np.zeros((len(pred_boxes), 0))

        for i, plabel in enumerate(pred_labels):
            if len(gt_boxes) == 0:
                cm[bg, int(plabel)] += 1
                continue
            row = ious[i].copy()
            row[matched_gt] = -1
            j = int(np.argmax(row))
            if row[j] >= iou_thr:
                matched_gt[j] = True
                cm[int(gt_labels[j]), int(plabel)] += 1
            else:
                cm[bg, int(plabel)] += 1

        for j, glabel in enumerate(gt_labels):
            if not matched_gt[j]:
                cm[int(glabel), bg] += 1

    return cm
