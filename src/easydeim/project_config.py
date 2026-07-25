"""Parses the easydeim-native project YAML passed to `deim(config)`.

Example:

    model: deim-s         # see registry.list_models() for all 10 choices;
                         # RT-DETRv2 also accepts short aliases s/m/m2/l/x (registry.ALIASES)
    weights: auto        # "auto" -> gdown the upstream COCO-pretrained checkpoint;
                         # otherwise a local .pth path; omit/null for no pretrained weights

    data:
      train: {images: /data/train/images, ann: /data/train/ann.json}
      val:   {images: /data/val/images,   ann: /data/val/ann.json}
      names: [screw, scratch, dent]   # optional, inferred from train ann if omitted

    epochs: 80
    imgsz: 1024          # int (square) or [h, w]
    batch: 32
    device: null         # e.g. "cuda:0"; null -> auto (cuda if available else cpu)
    workers: 4
    amp: true
    project: runs/train
    name: null           # run subdir name; auto-incremented "exp", "exp2", ... if null

    # Everything below is optional and additive: an omitted field/block means
    # "leave DEIM's own per-scale default untouched", so existing configs that
    # don't set any of these keep training exactly as before. Field names
    # follow ultralytics' own naming wherever a clean equivalent exists in
    # DEIM; fields kept under DEIM-native names either have no ultralytics
    # counterpart, or the closest ultralytics field works on a genuinely
    # different mechanism (documented per-field below).

    freeze: null          # int: freeze stem + backbone stages up to this index; null/-1 = no freeze
    freeze_norm: null      # bool: also freeze backbone batchnorm (-> FrozenBatchNorm2d); DEIM-native, no ultralytics equivalent
    freeze_stem_only: null # bool: freeze only the stem, not the stages up to `freeze`; upstream default true

    clip_max_norm: null    # float: gradient clipping threshold
    save_period: null      # int: also save a numbered checkpoint every N epochs (renamed from DEIM's checkpoint_freq)
    print_freq: null       # int: log every N iterations
    max_det: null          # int: max detections per image (renamed from PostProcessor.num_top_queries)
    sync_bn: null          # bool: sync batchnorm across GPUs (relevant for devices=)
    find_unused_parameters: null  # bool: DDP flag (relevant for devices=)

    patience: null         # int: early stop after N epochs without best-metric improvement; null = disabled
                           # (unlike ultralytics' always-on default 100 -- opt-in here, matching this
                           #  schema's "omitted = no behavior change" convention throughout)
    compile: null          # bool: torch.compile() the model
    compile_mode: null      # str: torch.compile mode, e.g. "reduce-overhead" | "max-autotune"
    channels_last: null     # bool: NHWC memory format for conv train/inference

    single_cls: null        # bool: collapse all categories into one synthetic class
    cache: null              # bool: cache decoded images in RAM (via a registered dataset subclass)
    rect: null                # bool: sort the dataset by aspect ratio so similar-ratio images share a batch
                              # (a scoped-down "rect": still pads to one fixed eval_spatial_size for the
                              #  whole run, unlike ultralytics' own per-batch dynamic padding)

    optimizer:
      type: AdamW          # AdamW | Adam | SGD -- pass straight through torch.optim
      lr0: 0.0004           # renamed from DEIM's `lr` to match ultralytics
      weight_decay: 0.0001
      betas: [0.9, 0.999]   # AdamW/Adam
      momentum: 0.9         # SGD only

    lr_scheduler:
      name: flatcosine       # flatcosine (DEIM's own default) | multistep | cosine
                             # ("onecycle" is intentionally not offered: DetSolver.fit()
                             #  steps the scheduler once per epoch, and OneCycleLR requires
                             #  per-iteration stepping to behave correctly -- it would
                             #  silently misbehave under DEIM's step cadence.)
      lrf: 0.5                # renamed from lr_gamma to match ultralytics (flatcosine only:
                             #  final_lr = lr0 * lrf)
      milestones: [500]       # multistep only
      gamma: 0.1              # multistep only
      warmup_epochs: 500       # renamed from warmup_duration to match ultralytics (multistep/cosine only)

    augment:                # each op still accepts a bare number (probability only; 0 removes the op
                             # entirely) or a dict for full control over that op's other parameters
      mosaic: 0.5            # or: {prob: 0.5, output_size: 320, rotation_range: 10, translation_range: [0.1,0.1],
                             #      scaling_range: [0.5,1.5], fill_value: 114, use_cache: false,
                             #      max_cached_images: 50, random_pop: true}
      photometric_distort: 0.5  # or: {prob: 0.5, brightness: [0.875,1.125], contrast: [0.5,1.5],
                                 #      saturation: [0.5,1.5], hue: [-0.05,0.05]}
                                 # DEIM-native name kept: ultralytics' hsv_h/hsv_s/hsv_v use a single
                                 # magnitude fraction per channel, a different mechanism from this op's
                                 # min/max tuple ranges -- renaming would misrepresent it.
      zoom_out: 0.5           # or: {prob: 0.5, fill: 114, side_range: [1.0, 4.0]} -- DEIM-native, no ultralytics equivalent
      iou_crop: 0.8            # or: {prob: 0.8, min_scale: 0.3, max_scale: 1.0, min_aspect_ratio: 0.5,
                                #      max_aspect_ratio: 2.0, trials: 40} -- DEIM-native, no ultralytics equivalent
      fliplr: 0.5               # renamed from horizontal_flip to match ultralytics
      mixup: 0.5                # collate_fn.mixup_prob directly (no op to remove); name already matches ultralytics

      # Ultralytics-named convenience aliases -- route into Mosaic's *internal* affine params only.
      # DEIM has no standalone affine augmentation outside mosaic compositing (confirmed: RandomAffine
      # is used only inside Mosaic), so these only take effect when mosaic is enabled.
      degrees: 10              # -> mosaic's rotation_range
      translate: 0.1           # -> mosaic's translation_range = [translate, translate]
      scale: 0.5                # -> mosaic's scaling_range = [1-scale, 1+scale] (matches ultralytics' own semantics)
      close_mosaic: 10          # disable mosaic (+ other policy-scheduled ops) for the final N epochs
                                 # -> policy.epoch's last breakpoint = epochs - close_mosaic

      # NOT accepted at all -- no DEIM mechanism exists for these:
      # flipud, shear, perspective, cutmix, copy_paste, hsv_h, hsv_s, hsv_v

    loss:                    # advanced/expert -- changes what the model optimizes for, not just how
                             # much; ultralytics' box/cls/dfl are NOT adopted as names here since they're
                             # a many-to-one, differently-scaled mapping onto these DEIM keys
      weight_dict: {loss_vfl: 1, loss_bbox: 5, loss_giou: 2, loss_fgl: 0.15, loss_ddf: 1.5, loss_mal: 1}
      alpha: 0.75
      gamma: 1.5
      matcher_weight_dict: {cost_class: 2, cost_bbox: 5, cost_giou: 2}

    ema:
      enabled: true
      decay: 0.9999
      warmups: 1000

    letterbox:
      enabled: true          # false -> plain stretch-Resize instead of aspect-preserving pad
                             # (today's/default behavior is "always on"); also applied at inference
      fill: 114

    overrides: {}           # escape hatch: raw dotted-key -> value, merged last
"""

from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from .data_spec import DatasetSpec, build_dataset_spec
from .registry import ModelSpec, resolve


@dataclass
class OptimizerConfig:
    type: str | None = None
    lr0: float | None = None
    weight_decay: float | None = None
    betas: list[float] | None = None
    momentum: float | None = None


@dataclass
class LRSchedulerConfig:
    name: str = "flatcosine"
    lrf: float | None = None
    milestones: list[int] | None = None
    gamma: float | None = None
    warmup_epochs: int | None = None


@dataclass
class AugmentConfig:
    mosaic: "float | dict | None" = None
    photometric_distort: "float | dict | None" = None
    zoom_out: "float | dict | None" = None
    iou_crop: "float | dict | None" = None
    fliplr: float | None = None
    mixup: float | None = None
    degrees: float | None = None
    translate: float | None = None
    scale: float | None = None
    close_mosaic: int | None = None


@dataclass
class EMAConfig:
    enabled: bool | None = None
    decay: float | None = None
    warmups: int | None = None


@dataclass
class LossConfig:
    weight_dict: dict | None = None
    alpha: float | None = None
    gamma: float | None = None
    matcher_weight_dict: dict | None = None


@dataclass
class LetterboxConfig:
    enabled: bool | None = None
    fill: int | None = None


@dataclass
class ProjectConfig:
    model_spec: ModelSpec
    dataset: DatasetSpec
    weights: str | None  # "auto" | path | None
    epochs: int
    imgsz: tuple[int, int]  # (h, w)
    batch: int
    device: str | None
    workers: int
    amp: bool
    project: str
    name: str | None
    config_dir: Path  # directory the project yaml lived in, for resolving relative paths
    optimizer: OptimizerConfig | None = None
    lr_scheduler: LRSchedulerConfig | None = None
    augment: AugmentConfig | None = None
    ema: EMAConfig | None = None
    loss: LossConfig | None = None
    letterbox: LetterboxConfig | None = None
    freeze: int | None = None
    freeze_norm: bool | None = None
    freeze_stem_only: bool | None = None
    clip_max_norm: float | None = None
    save_period: int | None = None
    print_freq: int | None = None
    max_det: int | None = None
    sync_bn: bool | None = None
    find_unused_parameters: bool | None = None
    patience: int | None = None
    compile: bool | None = None
    compile_mode: str | None = None
    channels_last: bool | None = None
    single_cls: bool | None = None
    cache: bool | None = None
    rect: bool | None = None
    overrides: dict = None

    def to_dict(self) -> dict:
        """Flattens to plain dict/list/str/scalar data, safe for yaml.safe_dump
        (Path/tuple/nested-dataclass fields don't survive safe_dump as-is)."""
        def conv(v):
            if isinstance(v, Path):
                return str(v)
            if isinstance(v, tuple):
                return [conv(x) for x in v]
            if hasattr(v, "__dataclass_fields__"):
                return {k: conv(getattr(v, k)) for k in v.__dataclass_fields__}
            if isinstance(v, list):
                return [conv(x) for x in v]
            if isinstance(v, dict):
                return {k: conv(x) for k, x in v.items()}
            return v
        return conv(self)

    def to_yaml_dict(self) -> dict:
        """Inverse of `load_project_config`: the user-facing project-yaml
        schema (see module docstring), valid as input to `load_project_config`
        again. Omits any block/field left at its `None` "unset" default, so
        round-tripping an untouched config doesn't inject explicit values the
        original file never set."""

        def block(dc) -> dict | None:
            if dc is None:
                return None
            d = {k: v for k, v in ((f, getattr(dc, f)) for f in dc.__dataclass_fields__) if v is not None}
            return d or None

        out = {
            "model": self.model_spec.name,
            "weights": self.weights,
            "data": {
                "train": {"images": str(self.dataset.train_img_dir), "ann": str(self.dataset.train_ann_file)},
                "val": {"images": str(self.dataset.val_img_dir), "ann": str(self.dataset.val_ann_file)},
                "names": list(self.dataset.names),
            },
            "epochs": self.epochs,
            "imgsz": list(self.imgsz),
            "batch": self.batch,
            "device": self.device,
            "workers": self.workers,
            "amp": self.amp,
            "project": self.project,
            "name": self.name,
        }
        for field_name in (
            "freeze", "freeze_norm", "freeze_stem_only", "clip_max_norm", "save_period",
            "print_freq", "max_det", "sync_bn", "find_unused_parameters", "patience",
            "compile", "compile_mode", "channels_last", "single_cls", "cache", "rect",
        ):
            v = getattr(self, field_name)
            if v is not None:
                out[field_name] = v
        for field_name in ("optimizer", "lr_scheduler", "augment", "ema", "loss", "letterbox"):
            b = block(getattr(self, field_name))
            if b is not None:
                out[field_name] = b
        if self.overrides:
            out["overrides"] = dict(self.overrides)
        return out


def save_project_config(project: "ProjectConfig", path: str | Path) -> None:
    """Writes `project` back out as a project yaml (see `ProjectConfig.to_yaml_dict`)."""
    with open(path, "w") as f:
        yaml.safe_dump(project.to_yaml_dict(), f, sort_keys=False)


_NESTED_BLOCKS = {
    "optimizer": OptimizerConfig,
    "lr_scheduler": LRSchedulerConfig,
    "augment": AugmentConfig,
    "ema": EMAConfig,
    "loss": LossConfig,
    "letterbox": LetterboxConfig,
}

_FLAT_UPDATE_FIELDS = (
    "epochs", "batch", "device", "workers", "amp", "project", "name", "weights",
    "freeze", "freeze_norm", "freeze_stem_only", "clip_max_norm", "save_period",
    "print_freq", "max_det", "sync_bn", "find_unused_parameters", "patience",
    "compile", "compile_mode", "channels_last", "single_cls", "cache", "rect",
)


def apply_config_updates(project: "ProjectConfig", updates: dict) -> "ProjectConfig":
    """Functional update: returns a new ProjectConfig with `updates` applied.
    Flat scalar fields are replaced outright. Nested blocks (optimizer/
    lr_scheduler/augment/ema/loss/letterbox) are merged field-by-field onto the
    existing block (or a blank one) rather than replaced wholesale, so e.g.
    `apply_config_updates(p, {"augment": {"mosaic": 0}})` only changes
    `mosaic`, leaving any other already-set augment fields alone. `data` is
    re-parsed and replaces the dataset wholesale (no partial-field merge makes
    sense for a dataset). `overrides` is dict-merged, not replaced."""
    changes = {}
    for key in _FLAT_UPDATE_FIELDS:
        if key in updates:
            changes[key] = updates[key]
    if "imgsz" in updates:
        changes["imgsz"] = _normalize_imgsz(updates["imgsz"])
    if "data" in updates:
        changes["dataset"] = build_dataset_spec(updates["data"])
    for block_name, cls in _NESTED_BLOCKS.items():
        if block_name in updates:
            existing = getattr(project, block_name) or cls()
            changes[block_name] = replace(existing, **updates[block_name])
    if "overrides" in updates:
        changes["overrides"] = {**(project.overrides or {}), **updates["overrides"]}
    return replace(project, **changes) if changes else project


def _normalize_imgsz(imgsz) -> tuple[int, int]:
    if isinstance(imgsz, int):
        return (imgsz, imgsz)
    h, w = imgsz
    return (int(h), int(w))


def _parse_optimizer(raw: dict | None) -> OptimizerConfig | None:
    if not raw:
        return None
    return OptimizerConfig(
        type=raw.get("type"), lr0=raw.get("lr0"), weight_decay=raw.get("weight_decay"),
        betas=raw.get("betas"), momentum=raw.get("momentum"),
    )


def _parse_lr_scheduler(raw: dict | None) -> LRSchedulerConfig | None:
    if not raw:
        return None
    return LRSchedulerConfig(
        name=raw.get("name", "flatcosine"), lrf=raw.get("lrf"),
        milestones=raw.get("milestones"), gamma=raw.get("gamma"),
        warmup_epochs=raw.get("warmup_epochs"),
    )


def _parse_augment(raw: dict | None) -> AugmentConfig | None:
    if not raw:
        return None
    return AugmentConfig(
        mosaic=raw.get("mosaic"), photometric_distort=raw.get("photometric_distort"),
        zoom_out=raw.get("zoom_out"), iou_crop=raw.get("iou_crop"),
        fliplr=raw.get("fliplr"), mixup=raw.get("mixup"),
        degrees=raw.get("degrees"), translate=raw.get("translate"),
        scale=raw.get("scale"), close_mosaic=raw.get("close_mosaic"),
    )


def _parse_ema(raw: dict | None) -> EMAConfig | None:
    if not raw:
        return None
    return EMAConfig(enabled=raw.get("enabled"), decay=raw.get("decay"), warmups=raw.get("warmups"))


def _parse_loss(raw: dict | None) -> LossConfig | None:
    if not raw:
        return None
    return LossConfig(
        weight_dict=raw.get("weight_dict"), alpha=raw.get("alpha"),
        gamma=raw.get("gamma"), matcher_weight_dict=raw.get("matcher_weight_dict"),
    )


def _parse_letterbox(raw: dict | None) -> LetterboxConfig | None:
    if not raw:
        return None
    return LetterboxConfig(enabled=raw.get("enabled"), fill=raw.get("fill"))


def _project_config_from_raw(raw: dict, config_dir: Path) -> ProjectConfig:
    model_spec = resolve(raw["model"])
    dataset = build_dataset_spec(raw["data"])

    return ProjectConfig(
        model_spec=model_spec,
        dataset=dataset,
        weights=raw.get("weights", "auto"),
        epochs=int(raw.get("epochs", 80)),
        imgsz=_normalize_imgsz(raw.get("imgsz", 640)),
        batch=int(raw.get("batch", 16)),
        device=raw.get("device"),
        workers=int(raw.get("workers", 4)),
        amp=bool(raw.get("amp", True)),
        project=raw.get("project", "runs/train"),
        name=raw.get("name"),
        config_dir=config_dir,
        optimizer=_parse_optimizer(raw.get("optimizer")),
        lr_scheduler=_parse_lr_scheduler(raw.get("lr_scheduler")),
        augment=_parse_augment(raw.get("augment")),
        ema=_parse_ema(raw.get("ema")),
        loss=_parse_loss(raw.get("loss")),
        letterbox=_parse_letterbox(raw.get("letterbox")),
        freeze=raw.get("freeze"),
        freeze_norm=raw.get("freeze_norm"),
        freeze_stem_only=raw.get("freeze_stem_only"),
        clip_max_norm=raw.get("clip_max_norm"),
        save_period=raw.get("save_period"),
        print_freq=raw.get("print_freq"),
        max_det=raw.get("max_det"),
        sync_bn=raw.get("sync_bn"),
        find_unused_parameters=raw.get("find_unused_parameters"),
        patience=raw.get("patience"),
        compile=raw.get("compile"),
        compile_mode=raw.get("compile_mode"),
        channels_last=raw.get("channels_last"),
        single_cls=raw.get("single_cls"),
        cache=raw.get("cache"),
        rect=raw.get("rect"),
        overrides=raw.get("overrides") or {},
    )


def load_project_config(path: str | Path) -> ProjectConfig:
    path = Path(path).expanduser().resolve()
    with open(path) as f:
        raw = yaml.safe_load(f)
    return _project_config_from_raw(raw, path.parent)


def new_project_config(model: str, data: dict, *, config_dir: Path | None = None, **kwargs) -> ProjectConfig:
    """Scaffolds a ProjectConfig from Python kwargs instead of a yaml file --
    goes through the same validation/defaulting path as load_project_config,
    so a bad `model` name or missing dataset file fails the same way either
    way. `model` accepts either a canonical registry name or an alias (see
    `registry.ALIASES`). `kwargs` may include any other project-yaml field
    (epochs, imgsz, batch, optimizer, augment, etc.). Save the result with
    `save_project_config()`."""
    raw = {"model": model, "data": data, **kwargs}
    return _project_config_from_raw(raw, config_dir or Path.cwd())
