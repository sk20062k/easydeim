"""Environment/config sanity checks -- one clear report instead of a mid-run
stack trace. Used by `deim.check()` and the `deim doctor` CLI subcommand."""

from pathlib import Path

from ._vendor import check_vendor_patches, get_vendor_root
from .project_config import ProjectConfig


def _check(name: str, ok: bool, detail: str) -> dict:
    return {"name": name, "ok": ok, "detail": detail}


def _check_vendor() -> list[dict]:
    checks = []
    try:
        root = get_vendor_root()
        checks.append(_check("vendor_deim_present", True, str(root)))
    except FileNotFoundError as e:
        checks.append(_check("vendor_deim_present", False, str(e)))
        return checks

    for result in check_vendor_patches(root):
        checks.append(_check(f"patch:{result['patch']}", result["applied"],
                              "applied" if result["applied"] else "NOT applied -- run vendor_patches/apply.sh"))
    return checks


def _check_torch() -> list[dict]:
    checks = []
    try:
        import torch
        checks.append(_check("torch_import", True, torch.__version__))
        cuda_ok = torch.cuda.is_available()
        detail = f"cuda available (driver supports {torch.version.cuda})" if cuda_ok else "cuda not available (cpu only)"
        checks.append(_check("cuda_available", cuda_ok, detail))
    except ImportError as e:
        checks.append(_check("torch_import", False, str(e)))
    try:
        import gdown  # noqa: F401
        checks.append(_check("gdown_import", True, "ok"))
    except ImportError as e:
        checks.append(_check("gdown_import", False, str(e)))
    return checks


def _check_project(project: ProjectConfig) -> list[dict]:
    checks = []

    try:
        root = get_vendor_root()
        cfg_path = root / project.model_spec.config_rel_path
        checks.append(_check("model_config_file", cfg_path.is_file(), str(cfg_path)))
    except FileNotFoundError as e:
        checks.append(_check("model_config_file", False, str(e)))

    ds = project.dataset
    for label, path in (("train_images", ds.train_img_dir), ("train_ann", ds.train_ann_file),
                         ("val_images", ds.val_img_dir), ("val_ann", ds.val_ann_file)):
        exists = path.is_dir() if "images" in label else path.is_file()
        checks.append(_check(f"dataset:{label}", exists, str(path)))
    checks.append(_check("dataset:classes", ds.num_classes > 0, f"{ds.num_classes} classes: {ds.names}"))

    if project.device and project.device.startswith("cuda"):
        try:
            import torch
            ok = torch.cuda.is_available()
            checks.append(_check("device_available", ok, f"device={project.device}"))
        except ImportError:
            checks.append(_check("device_available", False, "torch not importable"))

    if project.weights == "auto":
        try:
            import gdown  # noqa: F401
            has_id = bool(project.model_spec.gdrive_id)
            checks.append(_check("weights_reachable", has_id, f"gdrive_id={project.model_spec.gdrive_id}"))
        except ImportError:
            checks.append(_check("weights_reachable", False, "gdown not importable"))
    elif project.weights:
        path = Path(project.weights).expanduser().resolve()
        checks.append(_check("weights_reachable", path.is_file(), str(path)))

    return checks


def check_environment(project: ProjectConfig | None = None, verbose: bool = True) -> dict:
    checks = _check_vendor() + _check_torch()
    if project is not None:
        checks += _check_project(project)

    ok = all(c["ok"] for c in checks)

    if verbose:
        for c in checks:
            mark = "OK  " if c["ok"] else "FAIL"
            print(f"[{mark}] {c['name']}: {c['detail']}")
        print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}")

    return {"ok": ok, "checks": checks}
