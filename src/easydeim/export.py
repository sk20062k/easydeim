"""ONNX export, reusing the same _DeployModel used for .test()/.infer()."""

from pathlib import Path

import torch

from .predictor import _DeployModel, build_inference_config, load_checkpoint_state
from .registry import ModelSpec


def export_onnx(model_spec: ModelSpec, num_classes: int, imgsz: tuple[int, int], weights_path: Path,
                 output_path: str, opset: int = 16, simplify: bool = True, check: bool = True,
                 dynamic_batch: bool = True) -> str:
    cfg = build_inference_config(model_spec, num_classes, imgsz)
    state = load_checkpoint_state(weights_path)
    model = _DeployModel(cfg, state).eval()

    h, w = imgsz
    dummy_images = torch.rand(1, 3, h, w)
    dummy_sizes = torch.tensor([[w, h]])
    dummy_scale = torch.tensor([1.0])
    dummy_pad = torch.tensor([[0.0, 0.0]])
    _ = model(dummy_images, dummy_sizes, letterbox_scale=dummy_scale, letterbox_pad=dummy_pad)

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            "images": {0: "N"}, "orig_target_sizes": {0: "N"},
            "letterbox_scale": {0: "N"}, "letterbox_pad": {0: "N"},
        }

    torch.onnx.export(
        model,
        (dummy_images, dummy_sizes, dummy_scale, dummy_pad),
        output_path,
        input_names=["images", "orig_target_sizes", "letterbox_scale", "letterbox_pad"],
        output_names=["labels", "boxes", "scores"],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )

    if check:
        import onnx
        onnx.checker.check_model(onnx.load(output_path))

    if simplify:
        import onnx
        import onnxsim
        all_shapes = {
            "images": list(dummy_images.shape), "orig_target_sizes": list(dummy_sizes.shape),
            "letterbox_scale": list(dummy_scale.shape), "letterbox_pad": list(dummy_pad.shape),
        }
        # `orig_target_sizes` is unused (and pruned by ONNX export) whenever
        # letterbox_scale/pad are supplied, since PostProcessor takes the
        # letterbox-inversion branch instead -- only pass shapes for inputs
        # that actually survived tracing.
        graph_inputs = {i.name for i in onnx.load(output_path).graph.input}
        input_shapes = {k: v for k, v in all_shapes.items() if k in graph_inputs}
        simplified, ok = onnxsim.simplify(output_path, test_input_shapes=input_shapes)
        if ok:
            onnx.save(simplified, output_path)

    return output_path
