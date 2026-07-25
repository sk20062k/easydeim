"""Calls upstream DetSolver directly, in-process -- no torchrun/subprocess needed
for single-GPU/CPU. `dist_utils.setup_distributed()` silently no-ops when no
distributed env vars are set, so this is safe to call directly.
"""

from pathlib import Path

from ._vendor import ensure_vendor_on_path

ensure_vendor_on_path()

from engine.core.yaml_config import YAMLConfig  # noqa: E402
from engine.misc import dist_utils  # noqa: E402
from engine.solver import TASKS  # noqa: E402


def _make_solver(cfg: YAMLConfig):
    dist_utils.setup_distributed(print_rank=0, print_method="builtin", seed=cfg.seed)
    return TASKS[cfg.yaml_cfg["task"]](cfg)


def run_training(cfg: YAMLConfig) -> dict:
    solver = _make_solver(cfg)
    solver.fit()
    return _read_log(Path(cfg.output_dir))


def run_eval(cfg: YAMLConfig) -> dict:
    solver = _make_solver(cfg)
    solver.val()
    return _read_log(Path(cfg.output_dir))


def run_training_distributed(run_dir: Path, devices: list[int]) -> dict:
    """Launches multi-GPU training via torchrun against the fully-resolved
    config `deim.train()` already wrote to run_dir/resolved_config.yaml --
    the worker (_train_worker.py) just reloads that file, so no override
    logic is duplicated for the distributed path.

    Invokes torchrun as `sys.executable -m torch.distributed.run` rather than
    the bare `torchrun` binary: a `torchrun` found first on PATH may belong to
    a completely different Python environment (e.g. a system/conda install)
    that doesn't have easydeim installed, so the worker must run under this
    same interpreter instead of whatever `torchrun` PATH resolution happens
    to pick."""
    import os
    import subprocess
    import sys

    config_path = run_dir / "resolved_config.yaml"
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={len(devices)}",
        "-m", "easydeim._train_worker", "--config", str(config_path),
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(str(d) for d in devices)}
    subprocess.run(cmd, env=env, check=True)
    return _read_log(run_dir)


def _read_log(output_dir: Path) -> dict:
    """DetSolver.fit() already appends one JSON line per epoch to log.txt; reuse it
    instead of duplicating epoch bookkeeping."""
    import json

    log_file = output_dir / "log.txt"
    if not log_file.is_file():
        return {}
    lines = [json.loads(l) for l in log_file.read_text().splitlines() if l.strip()]
    return lines[-1] if lines else {}
