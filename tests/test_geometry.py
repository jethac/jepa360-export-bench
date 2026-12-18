# Copyright 2026 DeepCybo-PhysAI Ecosystem Contributors
# Licensed under the Apache License, Version 2.0
"""Tests for 360-JEPA spherical geometry, circular ERP warp, solid-angle weights, and quadrant masks."""

import math

import torch

from jepa360_export import (
    directions,
    quadrant_masks,
    sample_rotation_matrices,
    solid_angle_area,
    warp_erp,
)


def test_directions_and_solid_angle_area():
    u = directions(16, 32)
    assert u.shape == (16, 32, 3)
    norms = torch.linalg.norm(u, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)
    assert u[0, :, 2].mean() > 0.98
    assert u[-1, :, 2].mean() < -0.98

    area = solid_angle_area(16, 32)
    assert area.shape == (16, 32)
    assert abs(area.sum().item() - 1.0) < 1e-6
    assert area[8, 0] > area[0, 0] * 4.0


def test_so3_rotations_and_circular_yaw_warp():
    rot = sample_rotation_matrices(4, max_tilt_deg=35.0, max_yaw_deg=180.0)
    assert rot.shape == (4, 3, 3)
    eye = torch.eye(3).unsqueeze(0).expand(4, 3, 3)
    assert torch.allclose(torch.bmm(rot.transpose(1, 2), rot), eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(rot), torch.ones(4), atol=1e-5)

    # Pure 180-deg yaw rotation must preserve smooth spherical harmonic field across +/-pi seam
    u = directions(64, 128)  # [H, W, 3]
    field = u.permute(2, 0, 1).unsqueeze(0)  # [1, 3, 64, 128]
    rot_yaw = torch.tensor(
        [[[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]], dtype=torch.float32
    )
    warped = warp_erp(field, rot_yaw)
    expected = torch.einsum("bij,jhw->bihw", rot_yaw.transpose(1, 2), field.squeeze(0)).squeeze(0)
    # Wait: u_src = R u_out -> field(u_src) = R u_out
    expected2 = torch.einsum("ij,jhw->ihw", rot_yaw[0], field[0]).unsqueeze(0)
    assert (warped - expected2).abs().max().item() < 5e-3


def test_quadrant_masks():
    m = quadrant_masks(batch_size=4, grid_h=16, grid_w=32, block_h=8, block_w=8, num_blocks=2)
    assert m.shape == (4, 512)
    assert m.dtype == torch.bool
    # Each sample has 2 non-overlapping 8x8 blocks = 128 masked tokens
    assert (m.sum(dim=1) == 128).all()
