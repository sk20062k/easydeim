"""torchrun entry point for multi-GPU training:

    torchrun --nproc_per_node=N -m easydeim._train_worker --config <resolved_config.yaml>

Reloads the config that `deim.train()` already fully resolved and wrote to
`run_dir/resolved_config.yaml` -- this worker duplicates no override logic,
it's a thin reload-and-train so there's only one place (config_builder.py)
that ever builds overrides.
"""

import argparse

from ._vendor import ensure_vendor_on_path

ensure_vendor_on_path()

from engine.core.yaml_config import YAMLConfig  # noqa: E402

from .engine_bridge import run_training  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = YAMLConfig(args.config)
    run_training(cfg)


if __name__ == "__main__":
    main()
