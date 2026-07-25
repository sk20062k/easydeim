"""The public `deim` class: .train() / .val() / .test() / .infer() / .toOnnx()."""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import metrics as metrics_mod
from . import plots
from .config_builder import build_config
from .engine_bridge import run_eval, run_training, run_training_distributed
from .predictor import Predictor, build_inference_config
from .project_config import (
    ProjectConfig,
    _normalize_imgsz,
    apply_config_updates,
    load_project_config,
    save_project_config,
)

_OVERRIDABLE_FIELDS = {"epochs", "imgsz", "batch", "device", "workers", "amp", "project", "name", "weights"}


def _normalize_devices(devices: "list[int] | str | None") -> "list[int] | None":
    if not devices:
        return None
    if isinstance(devices, str):
        return [int(d) for d in devices.split(",") if d.strip() != ""]
    return [int(d) for d in devices]


def _letterbox_kwargs(project: ProjectConfig) -> dict:
    lb = project.letterbox
    kwargs = {}
    if lb is not None and lb.enabled is not None:
        kwargs["letterbox"] = lb.enabled
    if lb is not None and lb.fill is not None:
        kwargs["fill"] = lb.fill
    return kwargs


def _make_run_dir(project_root: str, name: str | None, config_dir: Path) -> Path:
    root = Path(project_root).expanduser()
    if not root.is_absolute():
        # Relative `project:` paths resolve against the config file's own
        # directory, not the caller's cwd -- otherwise `deim("x.yaml").train()`
        # would land runs in a different place depending on where the
        # interpreter happened to be launched from.
        root = config_dir / root
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    base = name or "exp"
    candidate = root / base
    if name is not None or not candidate.exists():
        if not candidate.exists():
            candidate.mkdir(parents=True)
            return candidate
    i = 2
    while (root / f"{base}{i}").exists():
        i += 1
    out = root / f"{base}{i}"
    out.mkdir(parents=True)
    return out


def _pick_checkpoint(run_dir: Path) -> Path | None:
    for name in ("best_stg2.pth", "best_stg1.pth", "last.pth"):
        p = run_dir / name
        if p.is_file():
            return p
    return None


def _save_run_config(run_dir: Path, cfg, project: ProjectConfig) -> None:
    """Persists exactly what this run trained with: the full upstream-shape
    merged config (resolved_config.yaml) and the easydeim-level project config
    as resolved for this call, including any .train(**overrides) kwargs
    (args.yaml) -- mirrors ultralytics' per-run args.yaml."""
    import yaml

    # cfg.yaml_cfg still carries the upstream __include__ key (load_config()
    # merges included files' content in but never strips the key itself) --
    # every key it points to is already flattened into this same dict, so
    # it's vestigial, and dumping it as-is would make this file NOT actually
    # self-contained: reloading it via YAMLConfig() elsewhere would try to
    # re-resolve those include paths relative to run_dir instead of the
    # original vendor config directory. Drop it so the snapshot is genuinely
    # reloadable on its own (this is exactly what _train_worker.py does).
    resolved = {k: v for k, v in cfg.yaml_cfg.items() if k != "__include__"}
    with open(run_dir / "resolved_config.yaml", "w") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)
    with open(run_dir / "args.yaml", "w") as f:
        yaml.safe_dump(project.to_dict(), f, sort_keys=False)


def _load_coco_gt(ann_file: Path):
    with open(ann_file) as f:
        gt = json.load(f)
    images_by_id = {im["id"]: im for im in gt["images"]}
    images_by_name = {im["file_name"]: im for im in gt["images"]}
    anns_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)
    cat_id_to_label = {c["id"]: i for i, c in enumerate(sorted(gt["categories"], key=lambda c: c["id"]))}
    return images_by_id, images_by_name, anns_by_image, cat_id_to_label


def _gt_for_image(img_info, anns_by_image, cat_id_to_label):
    anns = anns_by_image.get(img_info["id"], [])
    if not anns:
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    boxes = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns])
    labels = np.array([cat_id_to_label[a["category_id"]] for a in anns], dtype=int)
    return boxes, labels


class deim:
    def __init__(self, config: str):
        self.config_path = Path(config).expanduser().resolve()
        self.project: ProjectConfig = load_project_config(config)
        self.weights: Path | None = None
        self.run_dir: Path | None = None

    def update_config(self, **kwargs) -> None:
        """In-memory edit of the project config (same shape as the project
        yaml -- scalars plus nested optimizer/lr_scheduler/augment/ema/data
        blocks, merged field-by-field into any existing block). Takes effect
        immediately for subsequent .train()/.val()/etc. calls; call
        .save_config() to persist it to disk."""
        self.project = apply_config_updates(self.project, kwargs)

    def save_config(self, path: str | None = None) -> str:
        """Writes the current project config back out as a project yaml.
        Defaults to overwriting the same file this model was constructed
        from, so it stays the single file describing the run whether it was
        hand-edited or code-edited."""
        out = Path(path).expanduser().resolve() if path else self.config_path
        save_project_config(self.project, out)
        return str(out)

    def check(self, verbose: bool = True) -> dict:
        """Validates the environment for this project: vendor DEIM + patches,
        the selected model's config file, dataset paths, device availability,
        and weights reachability. See `doctor.check_environment`."""
        from .doctor import check_environment
        return check_environment(self.project, verbose=verbose)

    def info(self, verbose: bool = True, flops: bool = False) -> dict:
        """Summarizes the currently selected model + dataset + resolved
        hyperparams. Cheap by default; pass flops=True to additionally
        instantiate the model graph and report params/FLOPs (what
        DetSolver.fit() itself reports before training)."""
        from .config_builder import _count_images

        project = self.project
        out = {
            "model": project.model_spec.name,
            "family": project.model_spec.family,
            "reported_ap": project.model_spec.reported_ap,
            "dataset": {
                "num_classes": project.dataset.num_classes,
                "names": project.dataset.names,
                "train_images": _count_images(project.dataset.train_ann_file),
                "val_images": _count_images(project.dataset.val_ann_file),
            },
            "epochs": project.epochs,
            "imgsz": list(project.imgsz),
            "batch": project.batch,
            "device": project.device,
        }
        for block_name in ("optimizer", "lr_scheduler", "augment", "ema"):
            block = getattr(project, block_name)
            if block is not None:
                fields = {f: getattr(block, f) for f in block.__dataclass_fields__}
                out[block_name] = {k: v for k, v in fields.items() if v is not None}

        if flops:
            import tempfile

            from ._vendor import ensure_vendor_on_path

            ensure_vendor_on_path()
            from engine.misc.profiler_utils import stats

            run_dir = Path(tempfile.mkdtemp())
            cfg = build_config(project, run_dir)
            n_params, model_stats = stats(cfg)
            out["params"] = n_params
            out["stats"] = next(iter(model_stats), None)

        if verbose:
            print(f"Model: {out['model']} ({out['family']}, reported COCO AP {out['reported_ap']})")
            d = out["dataset"]
            print(f"Dataset: {d['num_classes']} classes {d['names']}, {d['train_images']} train / {d['val_images']} val images")
            print(f"epochs={out['epochs']} imgsz={out['imgsz']} batch={out['batch']} device={out['device'] or 'auto'}")
            for block_name in ("optimizer", "lr_scheduler", "augment", "ema"):
                if block_name in out:
                    print(f"{block_name}: {out[block_name]}")
            if flops:
                print(out["stats"])

        return out

    def _with_overrides(self, overrides: dict) -> tuple[ProjectConfig, dict]:
        field_overrides = {k: v for k, v in overrides.items() if k in _OVERRIDABLE_FIELDS}
        extra = {k: v for k, v in overrides.items() if k not in _OVERRIDABLE_FIELDS}
        if "imgsz" in field_overrides:
            field_overrides["imgsz"] = _normalize_imgsz(field_overrides["imgsz"])
        project = replace(self.project, **field_overrides) if field_overrides else self.project
        return project, extra

    @property
    def names(self) -> dict:
        return {i: n for i, n in enumerate(self.project.dataset.names)}

    def train(self, resume: "bool | str | None" = None, devices: "list[int] | str | None" = None,
              **overrides) -> dict:
        project, extra = self._with_overrides(overrides)

        if resume:
            run_dir, checkpoint = self._resolve_resume(resume)
            extra["resume"] = str(checkpoint)
        else:
            run_dir = _make_run_dir(project.project, project.name, project.config_dir)

        cfg = build_config(project, run_dir, extra_overrides=extra or None)
        _save_run_config(run_dir, cfg, project)

        devices = _normalize_devices(devices)
        if devices:
            metrics = run_training_distributed(run_dir, devices)
        else:
            metrics = run_training(cfg)

        weights_path = _pick_checkpoint(run_dir)
        self.project, self.run_dir, self.weights = project, run_dir, weights_path

        artifacts = {}
        if weights_path is not None:
            artifacts = self._generate_val_artifacts(project, run_dir, weights_path)

        return {"run_dir": str(run_dir), "weights": str(weights_path) if weights_path else None,
                "metrics": metrics, "artifacts": artifacts}

    def _resolve_resume(self, resume: "bool | str") -> tuple[Path, Path]:
        """Resolves `resume` to (run_dir, checkpoint_path). `resume=True` continues
        this instance's own last run (self.run_dir); a str is a run_dir or a
        checkpoint file directly. Training then continues in that same run_dir
        instead of _make_run_dir() auto-incrementing a new one.

        When given a directory, picks whichever of last.pth/best_stg1.pth/
        best_stg2.pth was written most recently, not always last.pth: DEIM's
        DetSolver only updates last.pth while epoch < stop_epoch (the stage-1
        -> stage-2 boundary) -- once training crosses into stage 2, last.pth
        goes stale and best_stg2.pth is the actually-freshest checkpoint."""
        if resume is True:
            if self.run_dir is None:
                raise ValueError(
                    "resume=True needs a previous run in this session -- "
                    "pass resume='path/to/run_dir' or the checkpoint path instead"
                )
            target = self.run_dir
        else:
            target = Path(resume).expanduser().resolve()

        if target.is_dir():
            run_dir = target
            candidates = [target / n for n in ("last.pth", "best_stg1.pth", "best_stg2.pth") if (target / n).is_file()]
            checkpoint = max(candidates, key=lambda p: p.stat().st_mtime) if candidates else target / "last.pth"
        else:
            run_dir, checkpoint = target.parent, target

        if not checkpoint.is_file():
            raise FileNotFoundError(f"no checkpoint to resume from: {checkpoint}")
        return run_dir, checkpoint

    def val(self, weights: str | None = None, **overrides) -> dict:
        project, extra = self._with_overrides(overrides)
        weights_path = Path(weights).expanduser().resolve() if weights else (Path(self.weights) if self.weights else None)
        if weights_path is None:
            raise ValueError("no weights available -- call .train() first or pass weights=")
        run_dir = self.run_dir or _make_run_dir(project.project, project.name or "val", project.config_dir)
        return self._generate_val_artifacts(project, run_dir, weights_path, extra_overrides=extra or None)

    def _generate_val_artifacts(self, project: ProjectConfig, run_dir: Path, weights_path: Path,
                                 extra_overrides: dict | None = None) -> dict:
        overrides = {"resume": str(weights_path), "tuning": None}
        if extra_overrides:
            overrides.update(extra_overrides)
        cfg = build_config(project, run_dir, extra_overrides=overrides)
        run_eval(cfg)

        names = self.names
        coco_eval = metrics_mod.load_coco_eval(run_dir)
        if coco_eval is not None:
            curves = metrics_mod.extract_curves(coco_eval, names)
            plots.plot_pr_curve(curves, run_dir / "PR_curve.png")
            plots.plot_p_curve(curves, run_dir / "P_curve.png")
            plots.plot_r_curve(curves, run_dir / "R_curve.png")
            plots.plot_f1_curve(curves, run_dir / "F1_curve.png")

        infer_cfg = build_inference_config(project.model_spec, project.dataset.num_classes, project.imgsz)
        predictor = Predictor(infer_cfg, weights_path, names, project.imgsz, device=project.device,
                               **_letterbox_kwargs(project))

        images_by_id, _, anns_by_image, cat_id_to_label = _load_coco_gt(project.dataset.val_ann_file)
        results_list, per_image_for_cm = [], []
        for img_info in images_by_id.values():
            img_path = project.dataset.val_img_dir / img_info["file_name"]
            if not img_path.is_file():
                continue
            gt_boxes, gt_labels = _gt_for_image(img_info, anns_by_image, cat_id_to_label)
            r = next(predictor.predict_source(str(img_path)))
            r.gt_boxes, r.gt_labels = gt_boxes, gt_labels
            results_list.append(r)
            per_image_for_cm.append((r.boxes, r.labels, r.scores, gt_boxes, gt_labels))

        cm = metrics_mod.build_confusion_matrix(per_image_for_cm, project.dataset.num_classes)
        plots.plot_confusion_matrix(cm, project.dataset.names, run_dir / "confusion_matrix.png")
        plots.save_val_images(results_list, run_dir / "val_images")

        plots.write_results_csv_from_log(run_dir)
        plots.plot_results_png(run_dir)

        return {"run_dir": str(run_dir), "confusion_matrix": cm.tolist(), "has_coco_curves": coco_eval is not None}

    def test(self, source, labels: str | None = None, conf: float = 0.25, imgsz=None,
             weights: str | None = None, device: str | None = None, save: bool = True) -> dict:
        project = self.project
        weights_path = Path(weights).expanduser().resolve() if weights else (Path(self.weights) if self.weights else None)
        if weights_path is None:
            raise ValueError("no weights available -- call .train() first or pass weights=")
        sz = _normalize_imgsz(imgsz) if imgsz else project.imgsz

        cfg = build_inference_config(project.model_spec, project.dataset.num_classes, sz)
        predictor = Predictor(cfg, weights_path, self.names, sz, device=device or project.device,
                               **_letterbox_kwargs(project))
        results = list(predictor.predict_source(source))

        out_dir = None
        if save:
            out_dir = (self.run_dir or Path(".")) / "test_results"
            plots.save_val_images(results, out_dir, conf=conf, max_images=len(results))

        report = None
        if labels is not None:
            report = self._score_against_labels(project, results, Path(labels), conf=conf)
            if save and out_dir is not None:
                cm = np.array(report["confusion_matrix"])
                plots.plot_confusion_matrix(cm, project.dataset.names, out_dir / "confusion_matrix.png")

        return {"results": results, "output_dir": str(out_dir) if out_dir else None, "report": report}

    def infer(self, source, conf: float = 0.25, imgsz=None, weights: str | None = None,
              device: str | None = None, save: bool = False) -> dict:
        return self.test(source=source, labels=None, conf=conf, imgsz=imgsz, weights=weights, device=device, save=save)

    def _score_against_labels(self, project: ProjectConfig, results: list, labels_path: Path, conf: float) -> dict:
        _, images_by_name, anns_by_image, cat_id_to_label = _load_coco_gt(labels_path)

        per_image = []
        for r in results:
            if r.path is None:
                continue
            img_info = images_by_name.get(Path(r.path).name)
            if img_info is None:
                continue
            gt_boxes, gt_labels = _gt_for_image(img_info, anns_by_image, cat_id_to_label)
            r.gt_boxes, r.gt_labels = gt_boxes, gt_labels
            per_image.append((r.boxes, r.labels, r.scores, gt_boxes, gt_labels))

        num_classes = project.dataset.num_classes
        cm = metrics_mod.build_confusion_matrix(per_image, num_classes, conf=conf)
        per_class = {}
        for i, name in enumerate(project.dataset.names):
            tp = int(cm[i, i])
            fp = int(cm[:, i].sum() - tp)
            fn = int(cm[i, :].sum() - tp)
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            per_class[name] = {"precision": precision, "recall": recall, "tp": tp, "fp": fp, "fn": fn}

        return {"per_class": per_class, "confusion_matrix": cm.tolist(), "num_images_matched": len(per_image)}

    def export(self, format: str = "onnx", weights: str | None = None, imgsz=None, output: str | None = None, **kw) -> str:
        from .export import export_onnx

        if format != "onnx":
            raise NotImplementedError(f"export format '{format}' not yet supported (only 'onnx')")

        weights_path = Path(weights).expanduser().resolve() if weights else (Path(self.weights) if self.weights else None)
        if weights_path is None:
            raise ValueError("no weights available -- call .train() first or pass weights=")
        sz = _normalize_imgsz(imgsz) if imgsz else self.project.imgsz
        out = output or str(weights_path.with_suffix(".onnx"))
        return export_onnx(self.project.model_spec, self.project.dataset.num_classes, sz, weights_path, out, **kw)

    def toOnnx(self, **kw) -> str:
        return self.export(format="onnx", **kw)
