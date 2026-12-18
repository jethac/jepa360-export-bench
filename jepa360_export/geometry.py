# Copyright 2026 DeepCybo-PhysAI Ecosystem Contributors
# Licensed under the Apache License, Version 2.0
"""Exact 360-JEPA spherical ray geometry, circular ERP warp, solid-angle area, and quadrant masks."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def directions(
    height: int,
    width: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute unit sphere ray directions u in R^3 for an ERP grid of shape [H, W, 3].

    Longitude lambda in (-pi, pi) across width, colatitude theta in (0, pi) across height:
      u = (sin(theta) * cos(lambda), sin(theta) * sin(lambda), cos(theta))
    """
    y = torch.arange(0.5, height, device=device, dtype=dtype) / float(height)
    x = torch.arange(0.5, width, device=device, dtype=dtype) / float(width)

    theta = y * math.pi  # [0, pi], north pole (+z) to south pole (-z)
    lam = (x - 0.5) * (2.0 * math.pi)  # [-pi, pi]

    tt, ll = torch.meshgrid(theta, lam, indexing="ij")
    sin_t = torch.sin(tt)
    ux = sin_t * torch.cos(ll)
    uy = sin_t * torch.sin(ll)
    uz = torch.cos(tt)
    return torch.stack((ux, uy, uz), dim=-1)


def solid_angle_area(
    height: int,
    width: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute normalized spherical solid-angle weights proportional to sin(theta) = cos(lat).

    Returns tensor of shape [height, width] summing to 1.0.
    """
    y = torch.arange(0.5, height, device=device, dtype=dtype) / float(height)
    theta = y * math.pi
    row_w = torch.sin(theta).clamp_min(1e-6)
    area = row_w[:, None].expand(height, width)
    return area / area.sum()


def sample_rotation_matrices(
    batch_size: int,
    max_tilt_deg: float = 35.0,
    max_yaw_deg: float = 180.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample batch of exact SO(3) rotation matrices [B, 3, 3] (yaw + pitch + roll)."""
    deg2rad = math.pi / 180.0
    yaw = (torch.rand(batch_size, generator=generator, device="cpu") * 2.0 - 1.0) * (max_yaw_deg * deg2rad)
    pitch = (torch.rand(batch_size, generator=generator, device="cpu") * 2.0 - 1.0) * (max_tilt_deg * deg2rad)
    roll = (torch.rand(batch_size, generator=generator, device="cpu") * 2.0 - 1.0) * (max_tilt_deg * deg2rad)

    cy, sy = torch.cos(yaw), torch.sin(yaw)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cr, sr = torch.cos(roll), torch.sin(roll)

    zeros = torch.zeros_like(yaw)
    ones = torch.ones_like(yaw)

    rz = torch.stack(
        [
            torch.stack([cy, -sy, zeros], dim=-1),
            torch.stack([sy, cy, zeros], dim=-1),
            torch.stack([zeros, zeros, ones], dim=-1),
        ],
        dim=-2,
    )
    ry = torch.stack(
        [
            torch.stack([cp, zeros, sp], dim=-1),
            torch.stack([zeros, ones, zeros], dim=-1),
            torch.stack([-sp, zeros, cp], dim=-1),
        ],
        dim=-2,
    )
    rx = torch.stack(
        [
            torch.stack([ones, zeros, zeros], dim=-1),
            torch.stack([zeros, cr, -sr], dim=-1),
            torch.stack([zeros, sr, cr], dim=-1),
        ],
        dim=-2,
    )
    rot = torch.bmm(rz, torch.bmm(ry, rx))
    return rot.to(device=device, dtype=dtype)


def warp_erp(
    src: torch.Tensor,
    rot: torch.Tensor,
    out_hw: Optional[Tuple[int, int]] = None,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Resample an ERP tensor [B, C, H_in, W_in] along rotated physical rays u_src = R @ u_out.

    Uses 1-pixel circular longitude padding and 1-pixel replicate pole padding so
    the +/-pi seam interpolates smoothly with zero boundary artifacts.
    """
    bsz, _, h_in, w_in = src.shape
    h_out, w_out = out_hw if out_hw is not None else (h_in, w_in)
    if rot.shape != (bsz, 3, 3):
        raise ValueError(f"Expected rot shape {(bsz, 3, 3)}, got {tuple(rot.shape)}")

    u_out = directions(h_out, w_out, device=src.device, dtype=torch.float32)  # [H_out, W_out, 3]
    u_src = torch.einsum("bij,hwj->bhwi", rot.to(torch.float32), u_out)

    lam = torch.atan2(u_src[..., 1], u_src[..., 0])  # [-pi, pi]
    theta = torch.acos(u_src[..., 2].clamp(-1.0 + 1e-6, 1.0 - 1e-6))  # [0, pi]

    # Map to padded grid of size (h_in + 2, w_in + 2) using align_corners=False
    # Original pixel centers lie at indices 1.5 .. (size + 0.5) in padded coords
    x_orig = (lam / (2.0 * math.pi) + 0.5) * float(w_in)  # [0, w_in]
    y_orig = (theta / math.pi) * float(h_in)  # [0, h_in]

    x_norm = 2.0 * ((x_orig + 1.0) / float(w_in + 2)) - 1.0
    y_norm = 2.0 * ((y_orig + 1.0) / float(h_in + 2)) - 1.0
    grid = torch.stack((x_norm, y_norm), dim=-1).to(dtype=src.dtype)

    padded = F.pad(src, (1, 1, 0, 0), mode="circular")
    padded = F.pad(padded, (0, 0, 1, 1), mode="replicate")
    return F.grid_sample(
        padded,
        grid,
        mode=mode,
        padding_mode="border",
        align_corners=False,
    )


def quadrant_masks(
    batch_size: int,
    grid_h: int = 16,
    grid_w: int = 32,
    block_h: int = 8,
    block_w: int = 8,
    num_blocks: int = 2,
    device: Optional[torch.device] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Generate 360-JEPA quadrant 8x8 block masks of shape [B, grid_h * grid_w].

    Divides the 16x32 ERP patch grid into 4 quadrants of 8x16 and places `block_h x block_w`
    masked blocks inside distinct quadrants.
    """
    if grid_h < block_h or grid_w < block_w:
        raise ValueError(f"Grid {(grid_h, grid_w)} smaller than block {(block_h, block_w)}")

    half_h = grid_h // 2
    half_w = grid_w // 2
    quadrant_bounds = [
        (0, half_h, 0, half_w),
        (0, half_h, half_w, grid_w),
        (half_h, grid_h, 0, half_w),
        (half_h, grid_h, half_w, grid_w),
    ]

    mask = torch.zeros((batch_size, grid_h, grid_w), dtype=torch.bool, device="cpu")
    num_blocks = min(num_blocks, len(quadrant_bounds))

    for b in range(batch_size):
        perm = torch.randperm(len(quadrant_bounds), generator=generator)[:num_blocks]
        for q_idx in perm.tolist():
            r0, r1, c0, c1 = quadrant_bounds[q_idx]
            max_r = max(r0, r1 - block_h)
            max_c = max(c0, c1 - block_w)
            top = r0 if max_r == r0 else int(torch.randint(r0, max_r + 1, (1,), generator=generator).item())
            left = c0 if max_c == c0 else int(torch.randint(c0, max_c + 1, (1,), generator=generator).item())
            mask[b, top : top + block_h, left : left + block_w] = True

    return mask.reshape(batch_size, grid_h * grid_w).to(device=device)
