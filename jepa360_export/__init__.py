# Copyright 2026 DeepCybo-PhysAI Ecosystem Contributors
# Licensed under the Apache License, Version 2.0
"""Apache-2.0 Static-Shape 360-JEPA ONNX / GGUF Exporter & Benchmark Suite."""

from .config import MODEL_PRESETS, Jepa360Config, get_config
from .export_gguf import export_gguf, load_gguf_as_state_dict, quantize_q8_0, read_gguf
from .export_onnx import FORBIDDEN_DYNAMIC_OPS, export_onnx, verify_onnx_static_graph
from .geometry import (
    directions,
    quadrant_masks,
    sample_rotation_matrices,
    solid_angle_area,
    warp_erp,
)
from .model import (
    Static360JepaExportWrapper,
    Static360JepaViT,
    StaticRoPE2D,
    compute_axial_rope_2d,
)
from .safetensors_io import (
    convert_state_dict_to_static360jepa,
    load_safetensors_into_model,
    save_safetensors,
)

__all__ = [
    "Jepa360Config",
    "MODEL_PRESETS",
    "get_config",
    "StaticRoPE2D",
    "Static360JepaViT",
    "Static360JepaExportWrapper",
    "compute_axial_rope_2d",
    "export_onnx",
    "verify_onnx_static_graph",
    "FORBIDDEN_DYNAMIC_OPS",
    "export_gguf",
    "read_gguf",
    "load_gguf_as_state_dict",
    "quantize_q8_0",
    "save_safetensors",
    "load_safetensors_into_model",
    "convert_state_dict_to_static360jepa",
    "directions",
    "solid_angle_area",
    "sample_rotation_matrices",
    "warp_erp",
    "quadrant_masks",
]
