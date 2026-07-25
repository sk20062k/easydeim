"""Builds an upstream YAMLConfig from a ProjectConfig without reimplementing
DEIM's own config merge/registry machinery.

Image size must be set in 4 places together: `eval_spatial_size`, the
`Resize`/`LetterBox` op in both train/val transform pipelines, and
`train_dataloader.collate_fn.base_size`. Epoch count changes require
proportionally rescaling `flat_epoch`, `no_aug_epoch`, `warmup_iter`,
`transforms.policy.epoch` (3 breakpoints), `collate_fn.mixup_epochs`
(2 values) and `collate_fn.stop_epoch` -- all relative to the base config's
own reference schedule (see `models/aoi_model/DEIM/configs/deim_dfine/
deim_hgnetv2_s_aoi.yml`, the hand-edited example this automates).
"""

import json
import math
from pathlib import Path

from ._vendor import ensure_vendor_on_path, get_vendor_root
from .download import resolve_weights
from .project_config import ProjectConfig

ensure_vendor_on_path()

from engine.core.yaml_config import YAMLConfig  # noqa: E402
from engine.core.yaml_utils import load_config, merge_dict  # noqa: E402


def _count_images(coco_ann_file: Path) -> int:
    with open(coco_ann_file) as f:
        data = json.load(f)
    return len(data.get("images", []))


def _letterbox_ops(ops: list[dict], size: tuple[int, int], fill: int, enabled: bool) -> list[dict]:
    if not enabled:
        return ops
    h, w = size
    out = []
    replaced = False
    for op in ops:
        if op.get("type") == "Resize":
            out.append({"type": "LetterBox", "size": [h, w], "fill": fill})
            replaced = True
        else:
            out.append(op)
    if not replaced:
        raise ValueError(f"expected a 'Resize' op in transform pipeline to replace, got: {ops}")
    return out


def _scale_ratio(ref_epochs: int, epochs: int) -> float:
    return epochs / ref_epochs if ref_epochs else 1.0


_AUGMENT_OP_MAP = {
    "mosaic": ("Mosaic", "probability"),
    "photometric_distort": ("RandomPhotometricDistort", "p"),
    "zoom_out": ("RandomZoomOut", "p"),
    "iou_crop": ("RandomIoUCrop", "p"),
    "fliplr": ("RandomHorizontalFlip", "p"),
}


def _apply_augment_overrides(ops: list[dict], policy_ops: list | None, augment) -> tuple[list[dict], list | None]:
    """Mutates a per-op probability field in place, or removes the op (and its
    entry in `policy.ops`, e.g. Mosaic) entirely when set to 0. Each op also
    accepts a dict (`{"prob": ..., **other_params}`) for full control over
    that op's other constructor parameters, merged onto the op alongside the
    probability field. Only touches ops the user actually configures in
    `augment:`; anything else keeps upstream's own default untouched. `mixup`
    is handled separately by the caller since it's a `collate_fn.mixup_prob`
    scalar, not an op."""
    if augment is None:
        return ops, policy_ops
    ops = [dict(op) for op in ops]
    policy_ops = list(policy_ops) if policy_ops is not None else None
    for field_name, (op_type, prob_field) in _AUGMENT_OP_MAP.items():
        value = getattr(augment, field_name)
        if value is None:
            continue
        if isinstance(value, dict):
            prob = value.get("prob")
            extra_params = {k: v for k, v in value.items() if k != "prob"}
        else:
            prob = value
            extra_params = {}
        if prob is not None and prob <= 0:
            ops = [op for op in ops if op.get("type") != op_type]
            if policy_ops is not None:
                policy_ops = [o for o in policy_ops if o != op_type]
            continue
        for op in ops:
            if op.get("type") == op_type:
                if prob is not None:
                    op[prob_field] = prob
                op.update(extra_params)
    return ops, policy_ops


def _apply_augment_aliases(ops: list[dict], policy_epoch: list[int], augment, epochs: int) -> tuple[list[dict], list[int]]:
    """Ultralytics-named convenience aliases -- route into Mosaic's own
    *internal* affine params (there is no standalone affine augmentation in
    DEIM's pipeline outside mosaic compositing) and, for close_mosaic, the
    policy's final stop-augmentation breakpoint. Applied after
    `_apply_augment_overrides`, so these take precedence over the same
    underlying param if both are set (e.g. mosaic's dict-form rotation_range
    vs. augment.degrees)."""
    if augment is None:
        return ops, policy_epoch
    ops = [dict(op) for op in ops]
    for op in ops:
        if op.get("type") != "Mosaic":
            continue
        if augment.degrees is not None:
            op["rotation_range"] = augment.degrees
        if augment.translate is not None:
            op["translation_range"] = [augment.translate, augment.translate]
        if augment.scale is not None:
            op["scaling_range"] = [1 - augment.scale, 1 + augment.scale]
    policy_epoch = list(policy_epoch)
    if augment.close_mosaic is not None and policy_epoch:
        policy_epoch[-1] = max(0, epochs - augment.close_mosaic)
    return ops, policy_epoch


def _apply_optimizer_overrides(overrides: dict, opt) -> None:
    """Only overrides the scalar fields actually provided; never touches
    `params:` (the architecture-coupled per-group backbone/norm lr-multiplier
    regexes each per-scale base config already sets correctly)."""
    if opt is None:
        return
    block = {}
    if opt.type is not None:
        block["type"] = opt.type
    if opt.lr0 is not None:
        block["lr"] = opt.lr0
    if opt.weight_decay is not None:
        block["weight_decay"] = opt.weight_decay
    if opt.betas is not None:
        block["betas"] = list(opt.betas)
    if opt.momentum is not None:
        block["momentum"] = opt.momentum
    if block:
        overrides["optimizer"] = block


_TORCH_SCHEDULER_TYPES = {"multistep": "MultiStepLR", "cosine": "CosineAnnealingLR"}


def _apply_lr_scheduler_overrides(overrides: dict, sched, epochs: int) -> None:
    """DEIM's own `lrsheduler: flatcosine` path (DetSolver.fit()) bypasses the
    registry-based `lr_scheduler`/`lr_warmup_scheduler` properties entirely.
    Switching to a standard torch scheduler means disabling that path
    (`lrsheduler: null`) and populating the registry blocks instead."""
    if sched is None or sched.name == "flatcosine":
        if sched is not None and sched.lrf is not None:
            overrides["lr_gamma"] = sched.lrf
        return

    if sched.name not in _TORCH_SCHEDULER_TYPES:
        raise ValueError(f"unsupported lr_scheduler.name '{sched.name}', expected one of "
                          f"'flatcosine', {sorted(_TORCH_SCHEDULER_TYPES)}")

    overrides["lrsheduler"] = None  # disables DEIM's flatcosine path so cfg.lr_scheduler takes effect
    lr_block = {"type": _TORCH_SCHEDULER_TYPES[sched.name]}
    if sched.name == "multistep":
        if sched.milestones is not None:
            lr_block["milestones"] = list(sched.milestones)
        if sched.gamma is not None:
            lr_block["gamma"] = sched.gamma
    elif sched.name == "cosine":
        # DetSolver.fit() steps the scheduler once per epoch, so T_max is in epoch units.
        lr_block["T_max"] = epochs
    overrides["lr_scheduler"] = lr_block

    if sched.warmup_epochs is not None:
        overrides["lr_warmup_scheduler"] = {"type": "LinearWarmup", "warmup_duration": sched.warmup_epochs}


def _apply_ema_overrides(overrides: dict, ema) -> None:
    if ema is None:
        return
    if ema.enabled is not None:
        overrides["use_ema"] = ema.enabled
    ema_block = {}
    if ema.decay is not None:
        ema_block["decay"] = ema.decay
    if ema.warmups is not None:
        ema_block["warmups"] = ema.warmups
    if ema_block:
        overrides["ema"] = ema_block


def _apply_loss_overrides(overrides: dict, loss) -> None:
    """Advanced/expert: changes what the model optimizes for, not just how
    much. `DEIMCriterion` is a registry block (no vendor patch needed)."""
    if loss is None:
        return
    block = {}
    if loss.weight_dict is not None:
        block["weight_dict"] = dict(loss.weight_dict)
    if loss.alpha is not None:
        block["alpha"] = loss.alpha
    if loss.gamma is not None:
        block["gamma"] = loss.gamma
    if loss.matcher_weight_dict is not None:
        block["matcher"] = {"weight_dict": dict(loss.matcher_weight_dict)}
    if block:
        overrides["DEIMCriterion"] = block


def _apply_freeze_overrides(overrides: dict, project: ProjectConfig, raw: dict) -> None:
    """D-FINE's backbone block is `HGNetv2`, RT-DETRv2's is `PResNet` --
    mutually exclusive per family, both take identical freeze_at/freeze_norm/
    freeze_stem_only fields. Detect which one this model's base config has
    (mirroring the existing pretrained-download-skip check below) and route
    freeze overrides there; a registry block, so no vendor patch needed."""
    if project.freeze is None and project.freeze_norm is None and project.freeze_stem_only is None:
        return
    backbone_key = "HGNetv2" if "HGNetv2" in raw else ("PResNet" if "PResNet" in raw else None)
    if backbone_key is None:
        return
    block = {}
    if project.freeze is not None:
        block["freeze_at"] = project.freeze
    if project.freeze_norm is not None:
        block["freeze_norm"] = project.freeze_norm
    if project.freeze_stem_only is not None:
        block["freeze_stem_only"] = project.freeze_stem_only
    overrides[backbone_key] = block


def _apply_hyperparameter_overrides(overrides: dict, project: ProjectConfig) -> None:
    """Flat scalars. clip_max_norm/save_period(->checkpoint_freq)/print_freq/
    sync_bn/find_unused_parameters are already in BaseConfig's attribute
    whitelist -- no vendor patch needed. max_det routes to the PostProcessor
    registry block (also no patch needed). patience/compile/compile_mode/
    channels_last are only actually read once vendor_patches/0003-*.patch is
    applied (see _config.py's whitelist) -- harmless to set here regardless,
    since YAMLConfig(**overrides) just merges them into the raw dict."""
    if project.clip_max_norm is not None:
        overrides["clip_max_norm"] = project.clip_max_norm
    if project.save_period is not None:
        overrides["checkpoint_freq"] = project.save_period
    if project.print_freq is not None:
        overrides["print_freq"] = project.print_freq
    if project.sync_bn is not None:
        overrides["sync_bn"] = project.sync_bn
    if project.find_unused_parameters is not None:
        overrides["find_unused_parameters"] = project.find_unused_parameters
    if project.max_det is not None:
        overrides["PostProcessor"] = {"num_top_queries": project.max_det}
    if project.patience is not None:
        overrides["patience"] = project.patience
    if project.compile is not None:
        overrides["compile"] = project.compile
    if project.compile_mode is not None:
        overrides["compile_mode"] = project.compile_mode
    if project.channels_last is not None:
        overrides["channels_last"] = project.channels_last


def build_config(project: ProjectConfig, run_dir: Path, extra_overrides: dict | None = None) -> YAMLConfig:
    vendor_root = get_vendor_root()
    base_cfg_path = vendor_root / project.model_spec.config_rel_path
    raw = load_config(str(base_cfg_path))

    ratio = _scale_ratio(raw["epoches"], project.epochs)

    def scale(x, cap=None):
        v = max(1, round(x * ratio))
        return min(v, cap) if cap is not None else v

    train_dl = raw["train_dataloader"]
    val_dl = raw["val_dataloader"]

    num_train_images = _count_images(project.dataset.train_ann_file)
    iters_per_epoch = max(1, math.ceil(num_train_images / project.batch))
    total_iters = iters_per_epoch * project.epochs
    warmup_iter = max(1, min(scale(raw["warmup_iter"]), total_iters // 4))

    policy_epoch = train_dl["dataset"]["transforms"]["policy"]["epoch"]
    mixup_epochs = train_dl["collate_fn"]["mixup_epochs"]
    stop_epoch = train_dl["collate_fn"]["stop_epoch"]

    letterbox = project.letterbox
    lb_enabled = letterbox.enabled if letterbox is not None and letterbox.enabled is not None else True
    lb_fill = letterbox.fill if letterbox is not None and letterbox.fill is not None else 114

    h, w = project.imgsz
    train_ops = _letterbox_ops(train_dl["dataset"]["transforms"]["ops"], (h, w), fill=lb_fill, enabled=lb_enabled)
    val_ops = _letterbox_ops(val_dl["dataset"]["transforms"]["ops"], (h, w), fill=lb_fill, enabled=lb_enabled)

    train_policy_ops = train_dl["dataset"]["transforms"]["policy"].get("ops")
    train_ops, train_policy_ops = _apply_augment_overrides(train_ops, train_policy_ops, project.augment)

    scaled_policy_epoch = [scale(e, cap=project.epochs - 1) for e in policy_epoch]
    train_ops, scaled_policy_epoch = _apply_augment_aliases(train_ops, scaled_policy_epoch, project.augment, project.epochs)

    train_transforms_override = {"ops": train_ops, "policy": {"epoch": scaled_policy_epoch}}
    if train_policy_ops is not None:
        train_transforms_override["policy"]["ops"] = train_policy_ops

    collate_fn_override = {
        "base_size": max(h, w),
        "base_size_repeat": None,  # multiscale batching disabled by default for stability; opt back in via extra_overrides
        "mixup_epochs": [scale(e, cap=project.epochs - 1) for e in mixup_epochs],
        "stop_epoch": scale(stop_epoch, cap=project.epochs - 1),
    }
    if project.augment is not None and project.augment.mixup is not None:
        collate_fn_override["mixup_prob"] = project.augment.mixup

    overrides = {
        "num_classes": project.dataset.num_classes,
        "remap_mscoco_category": False,
        "output_dir": str(run_dir),
        "use_amp": project.amp,
        "eval_spatial_size": [h, w],
        "flat_epoch": scale(raw["flat_epoch"], cap=project.epochs - 1),
        "no_aug_epoch": scale(raw["no_aug_epoch"], cap=project.epochs - 1),
        "warmup_iter": warmup_iter,
        "train_dataloader": {
            "dataset": {
                "img_folder": str(project.dataset.train_img_dir),
                "ann_file": str(project.dataset.train_ann_file),
                "transforms": train_transforms_override,
            },
            "total_batch_size": project.batch,
            "num_workers": project.workers,
            "collate_fn": collate_fn_override,
        },
        "val_dataloader": {
            "dataset": {
                "img_folder": str(project.dataset.val_img_dir),
                "ann_file": str(project.dataset.val_ann_file),
                "transforms": {"ops": val_ops},
            },
            "total_batch_size": project.batch,
            "num_workers": project.workers,
        },
        "epoches": project.epochs,
    }

    if project.device:
        overrides["device"] = project.device

    weights_path = resolve_weights(project.weights, project.model_spec)
    if weights_path is not None:
        overrides["tuning"] = str(weights_path)

    _apply_optimizer_overrides(overrides, project.optimizer)
    _apply_lr_scheduler_overrides(overrides, project.lr_scheduler, project.epochs)
    _apply_ema_overrides(overrides, project.ema)
    _apply_loss_overrides(overrides, project.loss)
    _apply_freeze_overrides(overrides, project, raw)
    _apply_hyperparameter_overrides(overrides, project)

    if project.overrides:
        overrides = merge_dict(overrides, project.overrides)
    if extra_overrides:
        overrides = merge_dict(overrides, extra_overrides)

    cfg = YAMLConfig(str(base_cfg_path), **overrides)

    if weights_path is not None and "HGNetv2" in cfg.yaml_cfg:
        # Backbone weights get overwritten by the tuning checkpoint's state_dict anyway;
        # skip the separate ImageNet-backbone download to avoid an unnecessary network call.
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    return cfg
