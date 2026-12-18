# Copyright 2026 DeepCybo-PhysAI Ecosystem Contributors
# Licensed under the Apache License, Version 2.0
"""Compiler-friendly static-RoPE 360-JEPA / DINOv3 Vision Transformer."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Jepa360Config


def compute_axial_rope_2d(
    grid_h: int,
    grid_w: int,
    head_dim: int,
    rope_theta: float = 100.0,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pre-compute static 2D axial RoPE cos/sin buffers of shape [N_patches, head_dim].

    Matches DINOv3's normalized [-1, +1] patch-center axial RoPE layout:
      - First head_dim // 4 frequencies encode vertical (y) coordinate.
      - Second head_dim // 4 frequencies encode horizontal (x) coordinate.
      - Concatenated twice along the feature axis to match half-split rotate_half.
    """
    if head_dim % 4 != 0:
        raise ValueError(f"head_dim ({head_dim}) must be divisible by 4 for 2D axial RoPE")

    quarter_dim = head_dim // 4
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, quarter_dim, dtype=torch.float32) / quarter_dim)
    )

    coords_h = (torch.arange(0.5, grid_h, dtype=torch.float32) / float(grid_h)) * 2.0 - 1.0
    coords_w = (torch.arange(0.5, grid_w, dtype=torch.float32) / float(grid_w)) * 2.0 - 1.0
    yy, xx = torch.meshgrid(coords_h, coords_w, indexing="ij")

    angles_h = yy.reshape(-1, 1) * inv_freq.reshape(1, -1)  # [N_patches, head_dim // 4]
    angles_w = xx.reshape(-1, 1) * inv_freq.reshape(1, -1)  # [N_patches, head_dim // 4]
    angles = torch.cat([angles_h, angles_w], dim=-1)  # [N_patches, head_dim // 2]
    emb = torch.cat([angles, angles], dim=-1)  # [N_patches, head_dim]

    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the last dimension by splitting into two equal halves."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_static_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    num_prefix_tokens: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply pre-baked [N_patches, head_dim] RoPE to patch tokens only.

    Prefix tokens (CLS + register tokens) remain unrotated.
    All slices and reshapes use static compile-time integers so ONNX / TensorRT /
    VAIML / MIGraphX graphs contain zero Shape/Range/Cos/Sin ops.
    """
    q_prefix = q[:, :, :num_prefix_tokens, :]
    q_patch = q[:, :, num_prefix_tokens:, :]
    k_prefix = k[:, :, :num_prefix_tokens, :]
    k_patch = k[:, :, num_prefix_tokens:, :]

    cos = rope_cos.unsqueeze(0).unsqueeze(0)
    sin = rope_sin.unsqueeze(0).unsqueeze(0)

    q_patch = (q_patch * cos) + (rotate_half(q_patch) * sin)
    k_patch = (k_patch * cos) + (rotate_half(k_patch) * sin)

    return torch.cat((q_prefix, q_patch), dim=2), torch.cat((k_prefix, k_patch), dim=2)


class StaticRoPE2D(nn.Module):
    """Stores pre-baked static [N_patches, head_dim] cos/sin buffers."""

    def __init__(
        self,
        grid_h: int,
        grid_w: int,
        head_dim: int,
        rope_theta: float = 100.0,
    ) -> None:
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.head_dim = head_dim
        self.rope_theta = rope_theta

        cos_buf, sin_buf = compute_axial_rope_2d(
            grid_h=grid_h,
            grid_w=grid_w,
            head_dim=head_dim,
            rope_theta=rope_theta,
            dtype=torch.float32,
        )
        self.register_buffer("cos", cos_buf, persistent=True)
        self.register_buffer("sin", sin_buf, persistent=True)

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cos, self.sin


class LayerScale(nn.Module):
    """Per-channel residual scaling (DINOv2/DINOv3 LayerScale)."""

    def __init__(self, hidden_size: int, init_value: float = 1e-5) -> None:
        super().__init__()
        self.lambda1 = nn.Parameter(torch.full((hidden_size,), init_value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.lambda1


class Static360JepaAttention(nn.Module):
    """Multi-head self-attention with Q/V bias, no K bias, and static 2D RoPE."""

    def __init__(self, config: Jepa360Config, use_sdpa: bool = False) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.num_tokens = config.num_tokens
        self.num_prefix_tokens = config.num_prefix_tokens
        self.scale = self.head_dim ** -0.5
        self.use_sdpa = use_sdpa

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.q_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.k_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.v_bias)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.proj_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        static_batch: Optional[int] = None,
    ) -> torch.Tensor:
        bsz = static_batch if static_batch is not None else hidden_states.shape[0]
        seq_len = self.num_tokens

        q = self.q_proj(hidden_states).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        q, k = apply_static_rope(
            q,
            k,
            rope_cos.to(dtype=q.dtype),
            rope_sin.to(dtype=q.dtype),
            self.num_prefix_tokens,
        )

        if self.use_sdpa and not torch.onnx.is_in_onnx_export():
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
            attn_out = torch.matmul(attn_probs, v)

        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, self.hidden_size)
        return self.o_proj(attn_out)


class Static360JepaMLP(nn.Module):
    """Standard GELU MLP used by ViT-S/B/L."""

    def __init__(self, config: Jepa360Config) -> None:
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.act_fn = nn.GELU(approximate="none")
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.up_proj(x)))


class Static360JepaBlock(nn.Module):
    """Pre-norm ViT transformer block with LayerScale."""

    def __init__(self, config: Jepa360Config, use_sdpa: bool = False) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = Static360JepaAttention(config, use_sdpa=use_sdpa)
        self.layer_scale1 = LayerScale(config.hidden_size, init_value=config.layerscale_init)

        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = Static360JepaMLP(config)
        self.layer_scale2 = LayerScale(config.hidden_size, init_value=config.layerscale_init)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        static_batch: Optional[int] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = self.attention(hidden_states, rope_cos, rope_sin, static_batch=static_batch)
        hidden_states = residual + self.layer_scale1(hidden_states)

        residual = hidden_states
        hidden_states = self.norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + self.layer_scale2(hidden_states)
        return hidden_states


class Static360JepaEmbeddings(nn.Module):
    """Patch embedding + CLS + register tokens + optional JEPA mask token."""

    def __init__(self, config: Jepa360Config) -> None:
        super().__init__()
        self.config = config
        self.patch_embeddings = nn.Conv2d(
            in_channels=config.in_channels,
            out_channels=config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=True,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.register_tokens = nn.Parameter(
            torch.zeros(1, config.num_register_tokens, config.hidden_size)
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))

    def forward(
        self,
        pixel_values: torch.Tensor,
        patch_mask: Optional[torch.Tensor] = None,
        static_batch: Optional[int] = None,
    ) -> torch.Tensor:
        bsz = static_batch if static_batch is not None else pixel_values.shape[0]
        patches = self.patch_embeddings(pixel_values)
        patches = patches.reshape(bsz, self.config.hidden_size, self.config.num_patches).transpose(1, 2)

        if patch_mask is not None:
            mask = patch_mask.reshape(bsz, self.config.num_patches, 1).to(dtype=patches.dtype)
            mask_tok = self.mask_token.expand(bsz, self.config.num_patches, self.config.hidden_size)
            patches = patches * (1.0 - mask) + mask_tok * mask

        if bsz == 1:
            cls_tokens = self.cls_token
            reg_tokens = self.register_tokens
        else:
            cls_tokens = self.cls_token.expand(bsz, -1, -1)
            reg_tokens = self.register_tokens.expand(bsz, -1, -1)

        return torch.cat((cls_tokens, reg_tokens, patches), dim=1)


class Static360JepaViT(nn.Module):
    """Static-shape 360-JEPA / DINOv3 Vision Transformer."""

    def __init__(self, config: Jepa360Config, use_sdpa: bool = False) -> None:
        super().__init__()
        self.config = config
        self.embeddings = Static360JepaEmbeddings(config)
        gh, gw = config.grid_size
        self.rope_embeddings = StaticRoPE2D(
            grid_h=gh,
            grid_w=gw,
            head_dim=config.head_dim,
            rope_theta=config.rope_theta,
        )
        self.layer = nn.ModuleList(
            [Static360JepaBlock(config, use_sdpa=use_sdpa) for _ in range(config.num_hidden_layers)]
        )
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embeddings.cls_token, std=0.02)
        nn.init.normal_(self.embeddings.register_tokens, std=0.02)
        nn.init.normal_(self.embeddings.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        pixel_values: torch.Tensor,
        patch_mask: Optional[torch.Tensor] = None,
        static_batch: Optional[int] = None,
    ) -> torch.Tensor:
        """Encode ERP tensor [B, 3, H, W] -> normalized tokens [B, 1 + R + N_patches, D]."""
        hidden_states = self.embeddings(
            pixel_values, patch_mask=patch_mask, static_batch=static_batch
        )
        rope_cos, rope_sin = self.rope_embeddings()
        for blk in self.layer:
            hidden_states = blk(hidden_states, rope_cos, rope_sin, static_batch=static_batch)
        return self.norm(hidden_states)

    def forward_patch_features(
        self,
        pixel_values: torch.Tensor,
        patch_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return spatial patch token grid [B, D, gh, gw]."""
        tokens = self.forward(pixel_values, patch_mask=patch_mask)
        patch_tokens = tokens[:, self.config.num_prefix_tokens :, :]
        gh, gw = self.config.grid_size
        return patch_tokens.transpose(1, 2).reshape(pixel_values.shape[0], self.config.hidden_size, gh, gw)


class Static360JepaExportWrapper(nn.Module):
    """Fixed-batch, mask-free wrapper for static-shape ONNX export."""

    def __init__(self, model: Static360JepaViT, batch_size: int = 1) -> None:
        super().__init__()
        self.model = model
        self.batch_size = int(batch_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values, patch_mask=None, static_batch=self.batch_size)
