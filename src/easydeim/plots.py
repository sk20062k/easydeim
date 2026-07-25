"""Matplotlib rendering of ultralytics-style validation artifacts, plus a
results.csv logger and annotated-image saver used by .val()/.test()."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _new_fig():
    fig, ax = plt.subplots(figsize=(8, 6))
    return fig, ax


def plot_pr_curve(curves: dict, out_path: Path):
    fig, ax = _new_fig()
    for cat_id, c in curves["per_class"].items():
        ax.plot(c["recall"], c["precision"], linewidth=1, label=c["name"])
    ax.plot(curves["recall_axis"], curves["mean_precision"], linewidth=3, color="black",
            label=f"all classes mAP@0.5={np.mean(curves['mean_precision']):.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, loc="lower left"); ax.set_title("Precision-Recall Curve")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def _plot_vs_confidence(curves: dict, key: str, ylabel: str, out_path: Path):
    fig, ax = _new_fig()
    for cat_id, c in curves["per_class"].items():
        order = np.argsort(c["confidence"])
        ax.plot(c["confidence"][order], c[key][order], linewidth=1, label=c["name"])
    mean_y = np.mean([c[key] for c in curves["per_class"].values()], axis=0)
    mean_conf = np.mean([c["confidence"] for c in curves["per_class"].values()], axis=0)
    order = np.argsort(mean_conf)
    ax.plot(mean_conf[order], mean_y[order], linewidth=3, color="black", label="all classes")
    ax.set_xlabel("Confidence"); ax.set_ylabel(ylabel); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, loc="lower left"); ax.set_title(f"{ylabel}-Confidence Curve")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_p_curve(curves, out_path: Path):
    _plot_vs_confidence(curves, "precision", "Precision", out_path)


def plot_r_curve(curves, out_path: Path):
    fig, ax = _new_fig()
    for cat_id, c in curves["per_class"].items():
        order = np.argsort(c["confidence"])
        ax.plot(c["confidence"][order], c["recall"][order], linewidth=1, label=c["name"])
    ax.set_xlabel("Confidence"); ax.set_ylabel("Recall"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, loc="lower left"); ax.set_title("Recall-Confidence Curve")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_f1_curve(curves, out_path: Path):
    _plot_vs_confidence(curves, "f1", "F1", out_path)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path, normalize: bool = True):
    labels = class_names + ["background"]
    data = cm.astype(np.float64)
    if normalize:
        col_sums = data.sum(axis=0, keepdims=True)
        data = np.divide(data, col_sums, out=np.zeros_like(data), where=col_sums > 0)

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.7), max(5, len(labels) * 0.6)))
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def append_results_csv(csv_path: Path, row: dict):
    csv_path = Path(csv_path)
    is_new = not csv_path.is_file()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def write_results_csv_from_log(output_dir: Path):
    """DetSolver.fit() already writes one JSON line per epoch to log.txt;
    flatten it into results.csv (ultralytics-style) instead of re-tracking
    epoch stats ourselves."""
    log_file = Path(output_dir) / "log.txt"
    csv_path = Path(output_dir) / "results.csv"
    if not log_file.is_file():
        return None
    if csv_path.exists():
        csv_path.unlink()
    for line in log_file.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        row = {"epoch": entry.get("epoch")}
        for k, v in entry.items():
            if k == "epoch":
                continue
            if isinstance(v, list):
                for i, vi in enumerate(v):
                    row[f"{k}_{i}"] = vi
            else:
                row[k] = v
        append_results_csv(csv_path, row)
    return csv_path


def plot_results_png(output_dir: Path):
    csv_path = Path(output_dir) / "results.csv"
    out_path = Path(output_dir) / "results.png"
    if not csv_path.is_file():
        return None

    import csv as _csv
    rows = list(_csv.DictReader(open(csv_path)))
    if not rows:
        return None

    epochs = [int(r["epoch"]) for r in rows]
    loss_keys = [k for k in rows[0] if k.startswith("train_loss") and "_" not in k[len("train_loss"):]]
    ap_key = "test_coco_eval_bbox_0"  # AP@[0.5:0.95], first entry of the 12 standard COCO stats

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    if "train_loss" in rows[0]:
        axes[0].plot(epochs, [float(r["train_loss"]) for r in rows], label="train_loss")
    axes[0].set_xlabel("epoch"); axes[0].set_title("Loss"); axes[0].legend()

    if ap_key in rows[0]:
        axes[1].plot(epochs, [float(r[ap_key]) for r in rows], label="mAP@[.5:.95]")
    axes[1].set_xlabel("epoch"); axes[1].set_title("Validation mAP"); axes[1].legend()

    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)
    return out_path


def save_val_images(results_list, out_dir: Path, conf: float = 0.25, max_images: int = 50):
    import cv2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(results_list[:max_images]):
        name = Path(r.path).stem if r.path else f"val_{i:04d}"
        img = cv2.cvtColor(r.plot(conf=conf), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_dir / f"{name}.jpg"), img)
