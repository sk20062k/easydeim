# easydeim

An ultralytics-style Python wrapper around [Intellindust-AI-Lab/DEIM](https://github.com/Intellindust-AI-Lab/DEIM) (DEIM-D-FINE and DEIM-RT-DETRv2, object detection only). One config file drives training, validation, inference, and export -- no hand-editing DEIM's nested `__include__` YAML chain, no `torchrun train.py -c ...` by hand.

```python
from easydeim import deim

model = deim("configs/default.yaml")
model.train()
model.val()
model.test(source="imgs/", labels="test_coco.json")
model.infer(source="img.jpg")
model.toOnnx()
```

## Install

```bash
git submodule update --init --recursive   # fetches vendor/DEIM
vendor_patches/apply.sh                   # applies easydeim's patches to it (idempotent)
uv sync --extra export                    # base deps + onnx/onnxruntime/onnxsim for .toOnnx()
```

`pyproject.toml` pins torch/torchvision to the `cu121` PyPI wheel index -- adjust `[tool.uv.sources]`/`[[tool.uv.index]]` if your CUDA driver needs a different build.

## Quickstart

```python
from easydeim import deim

model = deim("configs/default.yaml")
result = model.train()          # auto-downloads pretrained weights via gdown, trains, saves curves
print(result["run_dir"], result["weights"])

model.val()                                          # curves + annotated val images into run_dir
model.test(source="some/image.jpg")                  # inference, no labels needed
model.test(source="imgs/", labels="test_coco.json")  # inference + accuracy report against COCO labels
model.toOnnx()                                       # -> run_dir/<checkpoint>.onnx
```

Every action (`.train()`/`.val()`/`.test()`/`.infer()`/`.export()`) reads its settings from the `ProjectConfig` built at construction time; pass kwargs to override a single call without touching the file (`model.train(epochs=50)`).

## Config schema

The full, authoritative schema lives in the module docstring of [`src/easydeim/project_config.py`](src/easydeim/project_config.py) -- read that file for the exact current field list. Summary:

```yaml
model: deim-s      # registry.list_models() lists all 10; RT-DETRv2 also takes short aliases s/m/m2/l/x
weights: auto      # "auto" -> gdown the upstream COCO-pretrained checkpoint; a path; or omit/null

data:
  train: {images: /data/train/images, ann: /data/train/ann.json}
  val:   {images: /data/val/images,   ann: /data/val/ann.json}
  names: [screw, scratch, dent]   # optional, inferred from train ann's categories if omitted

epochs: 80
imgsz: 1024        # int (square) or [h, w]
batch: 32
device: null       # e.g. "cuda:0"; null -> auto
workers: 4
amp: true
project: runs/train
name: null         # run subdir; auto-incremented exp/exp2/... if null

# All optional and additive -- an omitted block means "leave DEIM's own
# per-scale default untouched."
optimizer: {type: AdamW, lr: 0.0004, weight_decay: 0.0001, betas: [0.9, 0.999]}
lr_scheduler: {name: flatcosine, lr_gamma: 0.5}   # or multistep/cosine
augment: {mosaic: 0.5, photometric_distort: 0.5, zoom_out: 0.5, iou_crop: 0.8, horizontal_flip: 0.5, mixup: 0.5}
ema: {enabled: true, decay: 0.9999, warmups: 1000}
overrides: {}      # escape hatch: raw dotted-key -> value, merged in last
```

### Coverage: what's controlled by name vs. the `overrides:` escape hatch vs. not at all

Upstream DEIM's per-model config is a merge of ~6 files (`base/dataloader.yml`, `base/optimizer.yml`, `base/dfine_hgnetv2.yml`, `base/deim.yml`, the per-scale architecture file, e.g. `deim_hgnetv2_s_coco.yml`) with ~30 top-level keys. Not all of them are (or should be) first-class fields here:

- **Named fields** (documented above) cover: dataset, epochs/imgsz/batch/device/workers/amp, weights, optimizer (type/lr/weight_decay/betas/momentum -- not the per-group `params:` regex list, which is architecture-coupled and left alone), LR schedule (flatcosine vs. multistep/cosine), augmentation op probabilities + mixup, and EMA.
- **Reachable via `overrides:` but not yet a named field** -- these work today (raw dotted-key, merged in last) but aren't documented/typed the way the fields above are: `clip_max_norm` (gradient clipping), `checkpoint_freq`/`print_freq` (cadence), `find_unused_parameters`/`sync_bn` (now relevant for multi-GPU training), `scaler.enabled`, `PostProcessor.num_top_queries` (max detections per image, like ultralytics' `max_det`), `DEIMCriterion.weight_dict`/`losses`/`matcher` (loss-term weighting), and any individual augmentation op's non-probability parameters (e.g. `Mosaic.output_size`/`rotation_range`, `RandomZoomOut.fill`) -- only each op's strength/probability is a named `augment:` field, not every parameter of it.
- **Not exposed at all, intentionally**: the `DEIM`/`DFINETransformer`/`HGNetv2`/`HybridEncoder` blocks -- these are the actual backbone/encoder/decoder architecture definitions that make `deim-n` vs `deim-s` etc. different models. Editing them per-run isn't a config knob, it's swapping architectures (same reason ultralytics doesn't let you hand-edit YOLO's backbone channel counts from a training config) -- pick a different `model:` instead.
- **Letterboxing is not a config field** -- `config_builder.py` unconditionally replaces the `Resize` op with `LetterBox` (fill=114) in both train and val pipelines; there's currently no `letterbox: false` to fall back to plain stretch-resize, and the fill color isn't configurable either.

If you hit one of the "reachable via overrides" gaps often enough to want it typed and documented as a first-class field (or want a `letterbox:` toggle), that's a small, targeted addition -- ask and it can be added the same way `optimizer:`/`augment:`/etc. were.

### Editing a config from Python

```python
model = deim("configs/default.yaml")
model.update_config(epochs=120, augment={"mosaic": 0}, optimizer={"lr": 0.0002})
model.save_config()          # rewrites configs/default.yaml with these changes
```

`update_config()` merges nested blocks (`optimizer`/`lr_scheduler`/`augment`/`ema`/`data`) field-by-field onto whatever's already set, rather than replacing the whole block. `save_config(path=...)` writes elsewhere instead, if you don't want to touch the original file.

### Scaffolding a new config

```python
from easydeim import new_project_config
from easydeim.project_config import save_project_config

project = new_project_config("deim-n", data={
    "train": {"images": "data/train/images", "ann": "data/train/ann.json"},
    "val":   {"images": "data/val/images",   "ann": "data/val/ann.json"},
}, epochs=100)
save_project_config(project, "configs/new.yaml")
```

or from the CLI:

```bash
deim init --model deim-n --train-images data/train/images --train-ann data/train/ann.json \
          --val-images data/val/images --val-ann data/val/ann.json --out configs/new.yaml
```

## Model zoo

```python
from easydeim import list_models
list_models()   # prints name / family / reported COCO AP / config path / aliases
```

All 10 upstream DEIM models are covered. D-FINE models have no aliases (their canonical names are already the short form); RT-DETRv2 models each have one short alias, matching the upstream README's own S/M/M\*/L/X row labels:

| Family | Canonical name | Alias | Reported COCO AP |
|---|---|---|---|
| D-FINE | `deim-n` | -- | 43.0 |
| D-FINE | `deim-s` | -- | 49.0 |
| D-FINE | `deim-m` | -- | 52.7 |
| D-FINE | `deim-l` | -- | 54.7 |
| D-FINE | `deim-x` | -- | 56.5 |
| RT-DETRv2 | `deim-rtdetrv2-r18` | `deim-rtdetrv2-s` | 49.0 |
| RT-DETRv2 | `deim-rtdetrv2-r34` | `deim-rtdetrv2-m` | 50.9 |
| RT-DETRv2 | `deim-rtdetrv2-r50-m` | `deim-rtdetrv2-m2` (README's "M\*") | 53.2 |
| RT-DETRv2 | `deim-rtdetrv2-r50` | `deim-rtdetrv2-l` | 54.3 |
| RT-DETRv2 | `deim-rtdetrv2-r101` | `deim-rtdetrv2-x` | 55.5 |

Either name works in `model:`; a config built from an alias normalizes to the canonical name on `.save_config()`. `deim.info()` on a constructed model summarizes the currently selected model, dataset, and resolved hyperparams (`flops=True` additionally reports live params/FLOPs).

## CLI

```bash
deim train --config configs/default.yaml [--epochs N] [--imgsz N] [--batch N] [--device cuda:0]
deim val   --config configs/default.yaml [--weights path.pth]
deim test  --config configs/default.yaml --source imgs/ [--labels test_coco.json] [--weights path.pth]
deim export --config configs/default.yaml [--format onnx] [--weights path.pth]
deim doctor [--config configs/default.yaml]   # environment/config sanity check
deim models                                # list all available models
deim init --model deim-n --train-images ... --train-ann ... --val-images ... --val-ann ... --out configs/new.yaml
deim convert --images yolo/images --labels yolo/labels --classes classes.txt --out data/coco
```

## Multi-GPU training

```python
model.train(devices=[0, 1])          # launches via torchrun, one process per device
```

or `deim train --config configs/default.yaml --devices 0,1`. Internally this writes the fully-resolved config to `run_dir/resolved_config.yaml` (exactly as single-GPU training does) and launches `torchrun --nproc_per_node=<N> -m easydeim._train_worker --config run_dir/resolved_config.yaml` under `CUDA_VISIBLE_DEVICES=<devices>` -- the worker just reloads that already-resolved file, so no override logic is duplicated for the distributed path. `devices` omitted (default) keeps the original in-process single-GPU/CPU path.

## Resume training

```python
model.train(epochs=2)          # gets interrupted, or you just want to keep going
model.train(resume=True, epochs=10)          # continues the same instance's last run, same run_dir
```

or, from a fresh `deim` instance / a later session:

```python
model = deim("configs/default.yaml")
model.train(resume="runs/train/aoi_s1", epochs=10)     # a run_dir, or a specific checkpoint path
```

`resume` picks whichever of `last.pth`/`best_stg1.pth`/`best_stg2.pth` was written most recently (DEIM stops updating `last.pth` once training crosses its internal stage-1-to-stage-2 boundary, so the newest file isn't always `last.pth`). Also available as `deim train --config ... --resume [path]` (bare `--resume` resumes the last run in that process).

## Dataset conversion

Converts a standard-format YOLO dataset (`class_id cx cy w h` per label line, normalized) to the COCO layout `easydeim` expects:

```python
from easydeim import convert_yolo_to_coco

data = convert_yolo_to_coco(
    images_dir="yolo/images", labels_dir="yolo/labels",
    classes="yolo/classes.txt",   # or a list[str] of class names
    out_dir="data/coco", val_ratio=0.2,
)
# data == {"train": {"images": ..., "ann": ...}, "val": {"images": ..., "ann": ...}}
# -- pass straight into new_project_config(model, data=data, ...) or a project yaml's `data:` block
```

or `deim convert --images yolo/images --labels yolo/labels --classes yolo/classes.txt --out data/coco`.

Polygon-labeled datasets aren't supported by this converter -- reduce polygons to axis-aligned boxes yourself first if that's your label format.

## Export

`.export()`/`.toOnnx()` produce an ONNX file with dynamic batch size -- this is the terminal export format `easydeim` owns. DEIM/D-FINE/RT-DETRv2 are NMS-free set-prediction architectures (`torch.topk`-based selection in `PostProcessor`), so there's no NMS-fused ONNX variant to add on top, unlike YOLO-family exporters.

Going further (OpenVINO/TensorRT) is a standard conversion over that ONNX file, external to `easydeim`:

```bash
ovc model.onnx                                        # -> OpenVINO IR
trtexec --onnx=model.onnx --saveEngine=model.engine    # -> TensorRT engine
```

## Environment check

```bash
deim doctor                       # vendor DEIM + patches, torch/CUDA, gdown
deim doctor --config configs/default.yaml   # + model config file, dataset paths, weights reachability
```

or `model.check()` from Python.

## Scope

Object detection only -- both DEIM-D-FINE and DEIM-RT-DETRv2 families. DEIM's classification solver is out of scope.

## License

`easydeim`'s own code is licensed under [Apache-2.0](LICENSE). It vendors upstream [DEIM](https://github.com/Intellindust-AI-Lab/DEIM) (also Apache-2.0) as a git submodule at `vendor/DEIM`, unmodified except for the patches tracked in `vendor_patches/` (applied at setup time, not committed into the submodule) -- see `vendor_patches/apply.sh`.
