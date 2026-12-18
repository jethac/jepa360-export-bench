# Copyright 2026 DeepCybo-PhysAI Ecosystem Contributors
# Licensed under the Apache License, Version 2.0
"""Safetensors I/O and checkpoint converter for 360-JEPA / DINOv3 models."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Mapping, Tuple

import torch
from safetensors.torch import load_file, save_file

from .config import Jepa360Config
from .model import Static360JepaViT

_COMMON_PREFIXES = (
    "module.",
    "model.",
    "backbone.",
    "encoder.",
    "student.",
    "teacher.",
    "dinov3.",
    "vit.",
)


def _strip_prefixes(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in _COMMON_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def convert_state_dict_to_static360jepa(
    raw_state_dict: Mapping[str, torch.Tensor],
    config: Jepa360Config,
) -> Dict[str, torch.Tensor]:
    """Normalize HF DINOv3ViT / 360-JEPA / timm ViT state_dict keys to Static360JepaViT."""
    mapped: Dict[str, torch.Tensor] = {}

    for orig_key, tensor in raw_state_dict.items():
        key = _strip_prefixes(orig_key)

        # Skip dynamic HF RoPE inv_freq or absolute pos_embed buffers if present
        if key.endswith("rope_embeddings.inv_freq") or key == "pos_embed":
            continue

        # Embeddings mappings
        key = key.replace("patch_embed.proj.", "embeddings.patch_embeddings.")
        if key in ("cls_token", "register_tokens", "mask_token"):
            key = f"embeddings.{key}"

        # Block index normalization: blocks.0. -> layer.0. or encoder.layer.0. -> layer.0.
        key = re.sub(r"^blocks\.(\d+)\.", r"layer.\1.", key)

        # Attention normalization
        key = key.replace(".attn.", ".attention.")
        key = key.replace(".attention.proj.", ".attention.o_proj.")
        key = key.replace(".attention.out_proj.", ".attention.o_proj.")

        # LayerScale normalization
        key = key.replace(".ls1.gamma", ".layer_scale1.lambda1")
        key = key.replace(".ls2.gamma", ".layer_scale2.lambda1")
        key = key.replace(".gamma_1", ".layer_scale1.lambda1")
        key = key.replace(".gamma_2", ".layer_scale2.lambda1")

        # MLP normalization
        key = key.replace(".mlp.fc1.", ".mlp.up_proj.")
        key = key.replace(".mlp.fc2.", ".mlp.down_proj.")

        # Handle fused QKV projections (e.g. timm attention.qkv.weight / bias)
        qkv_match = re.match(r"^layer\.(\d+)\.attention\.qkv\.(weight|bias)$", key)
        if qkv_match:
            layer_idx = qkv_match.group(1)
            kind = qkv_match.group(2)
            d = config.hidden_size
            if kind == "weight":
                if tensor.shape[0] != 3 * d:
                    raise ValueError(
                        f"Expected fused qkv weight first dim {3*d}, got {tensor.shape}"
                    )
                q, k, v = tensor.split(d, dim=0)
                mapped[f"layer.{layer_idx}.attention.q_proj.weight"] = q
                mapped[f"layer.{layer_idx}.attention.k_proj.weight"] = k
                mapped[f"layer.{layer_idx}.attention.v_proj.weight"] = v
            else:
                if tensor.shape[0] == 3 * d:
                    q, k, v = tensor.split(d, dim=0)
                    mapped[f"layer.{layer_idx}.attention.q_proj.bias"] = q
                    if config.k_bias:
                        mapped[f"layer.{layer_idx}.attention.k_proj.bias"] = k
                    mapped[f"layer.{layer_idx}.attention.v_proj.bias"] = v
                elif tensor.shape[0] == 2 * d:
                    q, v = tensor.split(d, dim=0)
                    mapped[f"layer.{layer_idx}.attention.q_proj.bias"] = q
                    mapped[f"layer.{layer_idx}.attention.v_proj.bias"] = v
                else:
                    raise ValueError(f"Unexpected fused qkv bias shape: {tensor.shape}")
            continue

        # Drop k_proj.bias if config disables k_bias
        if not config.k_bias and key.endswith(".attention.k_proj.bias"):
            continue

        mapped[key] = tensor

    return mapped


def save_safetensors(
    model: Static360JepaViT,
    output_path: str | Path,
) -> Path:
    """Save model weights and metadata in HF/360-JEPA compatible .safetensors format."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    metadata = {
        "format": "pt",
        "architecture": "360-jepa-static-rope",
        "variant": model.config.variant,
        "config_json": json.dumps(model.config.to_dict()),
    }
    save_file(tensors, str(out), metadata=metadata)
    return out


def load_safetensors_into_model(
    model: Static360JepaViT,
    checkpoint_path: str | Path,
    strict: bool = True,
) -> Tuple[list[str], list[str]]:
    """Load a .safetensors checkpoint (native, HF DINOv3, or 360-JEPA) into Static360JepaViT."""
    raw = load_file(str(checkpoint_path), device="cpu")
    converted = convert_state_dict_to_static360jepa(raw, model.config)

    # Always preserve pre-baked static RoPE buffers if checkpoint omits them
    if "rope_embeddings.cos" not in converted:
        converted["rope_embeddings.cos"] = model.rope_embeddings.cos.detach().cpu()
    if "rope_embeddings.sin" not in converted:
        converted["rope_embeddings.sin"] = model.rope_embeddings.sin.detach().cpu()

    missing, unexpected = model.load_state_dict(converted, strict=strict)
    return list(missing), list(unexpected)
