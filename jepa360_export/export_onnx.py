# Copyright 2026 DeepCybo-PhysAI Ecosystem Contributors
# Licensed under the Apache License, Version 2.0
"""Static-shape, dynamic-op-free ONNX exporter for 360-JEPA / DINOv3."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import onnx
import torch

from .model import Static360JepaExportWrapper, Static360JepaViT

# Dynamic/compiler-hostile ops that fragment Ryzen AI VAIML (XDNA2), TensorRT, and MIGraphX
FORBIDDEN_DYNAMIC_OPS = frozenset(
    {
        "Range",
        "Shape",
        "Cos",
        "Sin",
        "Tan",
        "GridSample",
        "NonZero",
        "Loop",
        "If",
        "ScatterND",
        "Unique",
        "Compress",
        "ConstantOfShape",
        "Expand",
        "Tile",
    }
)


def _tensor_proto_shape(value_info: onnx.ValueInfoProto) -> Tuple[int, ...]:
    dims = []
    for d in value_info.type.tensor_type.shape.dim:
        if d.HasField("dim_value"):
            dims.append(int(d.dim_value))
        else:
            dims.append(-1)
    return tuple(dims)


def verify_onnx_static_graph(
    onnx_path: str | Path,
    expected_input_shape: Tuple[int, int, int, int],
    expected_output_shape: Tuple[int, int, int],
    forbidden_ops: Iterable[str] = FORBIDDEN_DYNAMIC_OPS,
) -> Dict[str, Any]:
    """Validate ONNX model integrity, fixed static shapes, and zero forbidden dynamic ops."""
    path = Path(onnx_path)
    model = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(str(path))

    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise AssertionError(
            f"Expected 1 input and 1 output, got {len(graph.input)} / {len(graph.output)}"
        )

    in_shape = _tensor_proto_shape(graph.input[0])
    out_shape = _tensor_proto_shape(graph.output[0])
    if in_shape != tuple(expected_input_shape):
        raise AssertionError(f"Expected input shape {expected_input_shape}, got {in_shape}")
    if out_shape != tuple(expected_output_shape):
        raise AssertionError(f"Expected output shape {expected_output_shape}, got {out_shape}")
    if any(d <= 0 for d in in_shape) or any(d <= 0 for d in out_shape):
        raise AssertionError(f"Dynamic/symbolic dim detected: in={in_shape}, out={out_shape}")

    op_counts = Counter(node.op_type for node in graph.node)
    forbidden_set = set(forbidden_ops)
    found_forbidden = sorted(op for op in op_counts if op in forbidden_set)
    if found_forbidden:
        raise AssertionError(
            f"Forbidden dynamic/trig/shape ops present in ONNX graph: {found_forbidden}"
        )

    opset = max((imp.version for imp in model.opset_import if imp.domain in ("", "ai.onnx")), default=0)

    return {
        "path": str(path),
        "opset": opset,
        "num_nodes": len(graph.node),
        "input_shape": list(in_shape),
        "output_shape": list(out_shape),
        "forbidden_ops_found": found_forbidden,
        "op_counts": dict(sorted(op_counts.items())),
        "file_size_bytes": path.stat().st_size,
    }


def export_onnx(
    model: Static360JepaViT,
    output_path: str | Path,
    batch_size: int = 1,
    opset_version: int = 17,
    verify: bool = True,
) -> Dict[str, Any]:
    """Export Static360JepaViT to a 100% static-shape ONNX graph (opset 17/18)."""
    if opset_version not in (17, 18):
        raise ValueError(f"opset_version must be 17 or 18, got {opset_version}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    was_training = model.training
    orig_device = next(model.parameters()).device
    model_cpu = model.eval().to("cpu")

    wrapper = Static360JepaExportWrapper(model_cpu, batch_size=batch_size).eval()
    h, w = model_cpu.config.image_size
    dummy_input = torch.randn(batch_size, model_cpu.config.in_channels, h, w, dtype=torch.float32)

    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy_input,),
                str(out_path),
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=["pixel_values"],
                output_names=["last_hidden_state"],
                dynamic_axes=None,
                dynamo=False,
            )
    finally:
        model_cpu.to(orig_device)
        if was_training:
            model_cpu.train()

    expected_in = (batch_size, model_cpu.config.in_channels, h, w)
    expected_out = (batch_size, model_cpu.config.num_tokens, model_cpu.config.hidden_size)

    if verify:
        return verify_onnx_static_graph(
            out_path,
            expected_input_shape=expected_in,
            expected_output_shape=expected_out,
        )
    return {
        "path": str(out_path),
        "opset": opset_version,
        "input_shape": list(expected_in),
        "output_shape": list(expected_out),
        "file_size_bytes": out_path.stat().st_size,
    }
