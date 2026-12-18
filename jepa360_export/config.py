# Copyright 2026 DeepCybo-PhysAI Ecosystem Contributors
# Licensed under the Apache License, Version 2.0
"""Static-RoPE 360-JEPA / DINOv3 configuration presets."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Tuple


@dataclass(frozen=True)
class Jepa360Config:
    """Configuration for static-shape 360-JEPA / DINOv3 Vision Transformer."""

    variant: str = "vit_s16"
    image_size: Tuple[int, int] = (256, 512)  # (height, width) ERP
    patch_size: int = 16
    in_channels: int = 3
    hidden_size: int = 384
    num_hidden_layers: int = 12
    num_attention_heads: int = 6
    mlp_ratio: float = 4.0
    num_register_tokens: int = 4
    rope_theta: float = 100.0
    layer_norm_eps: float = 1e-5
    q_bias: bool = True
    k_bias: bool = False
    v_bias: bool = True
    proj_bias: bool = True
    mlp_bias: bool = True
    layerscale_init: float = 1e-5

    @property
    def head_dim(self) -> int:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        return self.hidden_size // self.num_attention_heads

    @property
    def grid_size(self) -> Tuple[int, int]:
        h, w = self.image_size
        if h % self.patch_size != 0 or w % self.patch_size != 0:
            raise ValueError(
                f"image_size {self.image_size} must be divisible by patch_size {self.patch_size}"
            )
        return (h // self.patch_size, w // self.patch_size)

    @property
    def num_patches(self) -> int:
        gh, gw = self.grid_size
        return gh * gw

    @property
    def num_prefix_tokens(self) -> int:
        return 1 + self.num_register_tokens

    @property
    def num_tokens(self) -> int:
        return self.num_prefix_tokens + self.num_patches

    @property
    def intermediate_size(self) -> int:
        return int(self.hidden_size * self.mlp_ratio)

    def with_image_size(self, height: int, width: int) -> "Jepa360Config":
        data = asdict(self)
        data["image_size"] = (int(height), int(width))
        return Jepa360Config(**data)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["image_size"] = list(self.image_size)
        return data


MODEL_PRESETS = {
    "vit_s16": Jepa360Config(
        variant="vit_s16",
        hidden_size=384,
        num_hidden_layers=12,
        num_attention_heads=6,
    ),
    "vit_b16": Jepa360Config(
        variant="vit_b16",
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
    ),
    "vit_l16": Jepa360Config(
        variant="vit_l16",
        hidden_size=1024,
        num_hidden_layers=24,
        num_attention_heads=16,
    ),
}


def get_config(
    variant: str = "vit_s16",
    image_size: Tuple[int, int] = (256, 512),
) -> Jepa360Config:
    """Return a preset Jepa360Config with the requested image_size."""
    key = variant.lower().replace("-", "_").replace("/", "")
    aliases = {
        "vits16": "vit_s16",
        "vit_s_16": "vit_s16",
        "s": "vit_s16",
        "vitb16": "vit_b16",
        "vit_b_16": "vit_b16",
        "b": "vit_b16",
        "vitl16": "vit_l16",
        "vit_l_16": "vit_l16",
        "l": "vit_l16",
    }
    key = aliases.get(key, key)
    if key not in MODEL_PRESETS:
        raise KeyError(f"Unknown 360-JEPA variant {variant!r}; choose from {list(MODEL_PRESETS)}")
    return MODEL_PRESETS[key].with_image_size(image_size[0], image_size[1])
