"""`deim train|val|test|export|doctor|init --config <project.yaml> ...` -- thin argparse layer, no logic duplication."""

import argparse
import json

from .model import deim
from .project_config import load_project_config, new_project_config, save_project_config


def main():
    parser = argparse.ArgumentParser(prog="deim")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--epochs", type=int)
    p_train.add_argument("--imgsz", type=int)
    p_train.add_argument("--batch", type=int)
    p_train.add_argument("--device")
    p_train.add_argument("--devices", help="comma-separated GPU indices for multi-GPU training via torchrun, e.g. 0,1")
    p_train.add_argument("--resume", nargs="?", const=True, default=None,
                          help="resume training; bare flag resumes this session's last run, or pass a run_dir/checkpoint path")

    p_val = sub.add_parser("val")
    p_val.add_argument("--config", required=True)
    p_val.add_argument("--weights")

    p_test = sub.add_parser("test")
    p_test.add_argument("--config", required=True)
    p_test.add_argument("--source", required=True)
    p_test.add_argument("--labels")
    p_test.add_argument("--weights")
    p_test.add_argument("--conf", type=float, default=0.25)

    p_export = sub.add_parser("export")
    p_export.add_argument("--config", required=True)
    p_export.add_argument("--weights")
    p_export.add_argument("--format", default="onnx")

    p_doctor = sub.add_parser("doctor")
    p_doctor.add_argument("--config")

    p_models = sub.add_parser("models")

    p_init = sub.add_parser("init")
    p_init.add_argument("--model", required=True)
    p_init.add_argument("--train-images", required=True)
    p_init.add_argument("--train-ann", required=True)
    p_init.add_argument("--val-images", required=True)
    p_init.add_argument("--val-ann", required=True)
    p_init.add_argument("--out", required=True)
    p_init.add_argument("--epochs", type=int, default=80)
    p_init.add_argument("--imgsz", type=int, default=640)
    p_init.add_argument("--batch", type=int, default=16)
    p_init.add_argument("--name")

    p_convert = sub.add_parser("convert")
    p_convert.add_argument("--images", required=True)
    p_convert.add_argument("--labels", required=True)
    p_convert.add_argument("--classes", required=True, help="path to a newline-delimited classes file")
    p_convert.add_argument("--out", required=True)
    p_convert.add_argument("--val-ratio", type=float, default=0.2)
    p_convert.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.command == "train":
        overrides = {k: v for k, v in vars(args).items() if k in ("epochs", "imgsz", "batch", "device") and v is not None}
        model = deim(args.config)
        result = model.train(resume=args.resume, devices=args.devices, **overrides)
        print(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=2, default=str))

    elif args.command == "val":
        model = deim(args.config)
        result = model.val(weights=args.weights)
        print(json.dumps(result, indent=2, default=str))

    elif args.command == "test":
        model = deim(args.config)
        result = model.test(source=args.source, labels=args.labels, weights=args.weights, conf=args.conf)
        print(json.dumps({"output_dir": result["output_dir"], "report": result["report"]}, indent=2, default=str))

    elif args.command == "export":
        model = deim(args.config)
        out = model.export(format=args.format, weights=args.weights)
        print(out)

    elif args.command == "doctor":
        from .doctor import check_environment

        project = load_project_config(args.config) if args.config else None
        result = check_environment(project, verbose=True)
        raise SystemExit(0 if result["ok"] else 1)

    elif args.command == "models":
        from .registry import list_models

        list_models(verbose=True)

    elif args.command == "init":
        from .doctor import check_environment

        data = {
            "train": {"images": args.train_images, "ann": args.train_ann},
            "val": {"images": args.val_images, "ann": args.val_ann},
        }
        project = new_project_config(
            args.model, data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, name=args.name,
        )
        save_project_config(project, args.out)
        print(f"wrote {args.out}")
        check_environment(project, verbose=True)

    elif args.command == "convert":
        from .convert import yolo_to_coco

        result = yolo_to_coco(args.images, args.labels, args.classes, args.out,
                               val_ratio=args.val_ratio, seed=args.seed)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
