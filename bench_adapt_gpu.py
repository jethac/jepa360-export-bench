# Copyright 2026 DeepCybo-PhysAI Ecosystem Contributors
# Licensed under the Apache License, Version 2.0
"""Live Hardware End-to-End 360-JEPA Cross-Frame Ray Adaptation Benchmark."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa360_export.config import get_config
from jepa360_export.geometry import (
    directions,
    quadrant_masks,
    sample_rotation_matrices,
    solid_angle_area,
    warp_erp,
)
from jepa360_export.model import Static360JepaViT
from jepa360_export.power import GpuPowerMonitor, query_gpu_info


def render_synthetic_room_erp(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    seed: int = 0,
) -> torch.Tensor:
    """Render structured 3D architectural room ERP panoramas [B, 3, H, W] on device.

    Uses exact spherical rays to intersect a procedural 3D room (floor tiles,
    ceiling panels, walls with window frames and horizontal moldings) so rotated
    views exhibit realistic perspective & polar equirectangular distortion.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    u = directions(height, width, device=device, dtype=torch.float32)  # [H, W, 3]
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]

    # Room half-extents per batch item
    lx = (2.5 + 1.5 * torch.rand(batch_size, 1, 1, generator=gen)).to(device)
    ly = (2.5 + 1.5 * torch.rand(batch_size, 1, 1, generator=gen)).to(device)
    zf = (1.3 + 0.4 * torch.rand(batch_size, 1, 1, generator=gen)).to(device)
    zc = (1.4 + 0.5 * torch.rand(batch_size, 1, 1, generator=gen)).to(device)

    eps = 1e-5
    tx = torch.where(ux > 0, lx / ux.clamp_min(eps), -lx / ux.clamp_max(-eps))
    ty = torch.where(uy > 0, ly / uy.clamp_min(eps), -ly / uy.clamp_max(-eps))
    tz = torch.where(uz > 0, zc / uz.clamp_min(eps), -zf / uz.clamp_max(-eps))

    tx = torch.where(ux.abs() > eps, tx, torch.full_like(tx, 1e4))
    ty = torch.where(uy.abs() > eps, ty, torch.full_like(ty, 1e4))
    tz = torch.where(uz.abs() > eps, tz, torch.full_like(tz, 1e4))

    t = torch.minimum(tx, torch.minimum(ty, tz))  # [B, H, W]
    px = t * ux[None, ...]
    py = t * uy[None, ...]
    pz = t * uz[None, ...]

    is_z = (t == tz)
    is_floor = is_z & (uz[None, ...] < 0)
    is_ceil = is_z & (uz[None, ...] >= 0)
    is_xwall = (~is_z) & (t == tx)
    is_ywall = (~is_z) & (t == ty)

    # Random room color palette
    wall_rgb = (0.35 + 0.45 * torch.rand(batch_size, 3, 1, 1, generator=gen)).to(device)
    floor_rgb = (0.20 + 0.35 * torch.rand(batch_size, 3, 1, 1, generator=gen)).to(device)
    ceil_rgb = (0.65 + 0.25 * torch.rand(batch_size, 3, 1, 1, generator=gen)).to(device)

    # Structured 3D surface patterns
    tile_f = 0.75 + 0.25 * torch.sign(torch.sin(px * 4.5) * torch.sin(py * 4.5))
    panel_c = 0.85 + 0.15 * torch.sign(torch.sin(px * 3.0) * torch.sin(py * 3.0))

    # Wall stripes + window openings on +x / +y walls
    wall_coord = torch.where(is_xwall, py, px)
    wall_stripe = 0.82 + 0.18 * torch.sin(wall_coord * 5.0) * torch.cos(pz * 4.0)
    window_mask = (
        (is_xwall | is_ywall)
        & (pz.abs() < 0.55)
        & (wall_coord.abs() < 0.95)
    )
    door_mask = is_ywall & (uy[None, ...] < 0) & (pz < 0.75) & (px.abs() < 0.55)

    shade = (1.0 / (1.0 + 0.04 * t * t)).clamp(0.35, 1.0)
    img = torch.zeros(batch_size, 3, height, width, device=device, dtype=torch.float32)

    img = torch.where(is_floor[:, None], floor_rgb * tile_f[:, None], img)
    img = torch.where(is_ceil[:, None], ceil_rgb * panel_c[:, None], img)
    img = torch.where((is_xwall | is_ywall)[:, None], wall_rgb * wall_stripe[:, None], img)

    sky_tint = torch.tensor([0.55, 0.75, 0.95], device=device).view(1, 3, 1, 1)
    door_tint = torch.tensor([0.42, 0.26, 0.15], device=device).view(1, 3, 1, 1)
    img = torch.where(window_mask[:, None], sky_tint, img)
    img = torch.where(door_mask[:, None], door_tint, img)

    img = (img * shade[:, None]).clamp(0.0, 1.0)
    # ImageNet mean/std normalization
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (img - mean) / std


class ResidualLatentPredictor(nn.Module):
    """Lightweight 2-layer 1x1 token predictor mapping student -> teacher latent space."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(hidden_size, hidden_size, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_size, hidden_size, kernel_size=1),
        )
        # Initialize close to identity residual so step 0 reflects base encoder geometry
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


@torch.no_grad()
def evaluate_rotational_drift(
    student: Static360JepaViT,
    teacher: Static360JepaViT,
    eval_upright_hi: torch.Tensor,
    eval_rot: torch.Tensor,
    area_weights: torch.Tensor,
) -> Tuple[float, float]:
    """Measure solid-angle weighted cross-frame rotational feature drift:
       drift = 1 - cos_sim(warp(f_upright, R), f_tilted)
    Returns (solid_angle_weighted_drift, uniform_drift).
    """
    student_was_train = student.training
    student.eval()
    teacher.eval()

    x_tilted = warp_erp(eval_upright_hi, eval_rot, out_hw=student.config.image_size)
    f_upright_hi = teacher.forward_patch_features(eval_upright_hi)  # [B, D, 24, 48]
    f_upright_warped = warp_erp(f_upright_hi, eval_rot, out_hw=student.config.grid_size)  # [B, D, 16, 32]
    f_tilted = student.forward_patch_features(x_tilted, patch_mask=None)  # [B, D, 16, 32]

    cos_map = F.cosine_similarity(f_upright_warped, f_tilted, dim=1)  # [B, 16, 32]
    drift_map = 1.0 - cos_map
    weighted_drift = float((drift_map * area_weights[None, ...]).sum(dim=(1, 2)).mean().item())
    uniform_drift = float(drift_map.mean().item())

    if student_was_train:
        student.train()
    return weighted_drift, uniform_drift


@torch.no_grad()
def update_ema(teacher: Static360JepaViT, student: Static360JepaViT, decay: float) -> None:
    """EMA update of teacher parameters from student (excluding static RoPE buffers)."""
    for (name_t, param_t), (name_s, param_s) in zip(
        teacher.named_parameters(), student.named_parameters()
    ):
        assert name_t == name_s
        param_t.data.mul_(decay).add_(param_s.data, alpha=1.0 - decay)


def run_adaptation_benchmark(
    variant: str = "vit_s16",
    steps: int = 40,
    batch_size: int = 4,
    lr: float = 2e-4,
    ema_decay: float = 0.99,
    seed: int = 42,
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    student_cfg = get_config(variant, image_size=(256, 512))
    teacher_cfg = get_config(variant, image_size=(384, 768))

    student = Static360JepaViT(student_cfg, use_sdpa=True).to(device)
    teacher = Static360JepaViT(teacher_cfg, use_sdpa=True).to(device)
    # Copy initial weights from student to teacher (excluding different-res RoPE buffers)
    student_sd = {
        k: v for k, v in student.state_dict().items() if not k.startswith("rope_embeddings.")
    }
    teacher.load_state_dict(student_sd, strict=False)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    predictor = ResidualLatentPredictor(student_cfg.hidden_size).to(device)
    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(predictor.parameters()),
        lr=lr,
        weight_decay=0.01,
    )

    gh, gw = student_cfg.grid_size  # 16, 32
    area = solid_angle_area(gh, gw, device=device, dtype=torch.float32)  # [16, 32]

    # Fixed held-out validation panoramas with strong tilt & yaw
    eval_gen = torch.Generator(device="cpu").manual_seed(999)
    eval_upright_hi = render_synthetic_room_erp(
        batch_size=8, height=384, width=768, device=device, seed=777
    )
    eval_rot = sample_rotation_matrices(
        batch_size=8, max_tilt_deg=35.0, max_yaw_deg=180.0, device=device, generator=eval_gen
    )

    drift0_weighted, drift0_uniform = evaluate_rotational_drift(
        student, teacher, eval_upright_hi, eval_rot, area
    )

    # Warmup 2 untracked steps on CUDA so kernels/allocators stabilize before timing
    if device.type == "cuda":
        w_img = render_synthetic_room_erp(batch_size, 384, 768, device=device, seed=1)
        w_rot = sample_rotation_matrices(batch_size, device=device)
        w_mask = quadrant_masks(batch_size, gh, gw, 8, 8, num_blocks=2, device=device)
        w_tilted = warp_erp(w_img, w_rot, out_hw=(256, 512))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = student.forward_patch_features(w_tilted, patch_mask=w_mask)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    train_gen = torch.Generator(device="cpu").manual_seed(seed)
    step_losses = []

    use_amp = device.type == "cuda"
    t0 = time.perf_counter()
    with GpuPowerMonitor(interval_s=0.1) as pmon:
        for step in range(1, steps + 1):
            # Sample fresh 3D room panoramas + rotations + quadrant 8x8 masks
            upright_hi = render_synthetic_room_erp(
                batch_size=batch_size, height=384, width=768, device=device, seed=seed + step * 17
            )
            rot = sample_rotation_matrices(
                batch_size=batch_size,
                max_tilt_deg=35.0,
                max_yaw_deg=180.0,
                device=device,
                generator=train_gen,
            )
            mask = quadrant_masks(
                batch_size=batch_size,
                grid_h=gh,
                grid_w=gw,
                block_h=8,
                block_w=8,
                num_blocks=2,
                device=device,
                generator=train_gen,
            )  # [B, 512]
            tilted_lo = warp_erp(upright_hi, rot, out_hw=(256, 512))

            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    f_teacher = teacher.forward_patch_features(upright_hi)  # [B, D, 24, 48]
                f_teacher_norm = F.layer_norm(
                    f_teacher.float().permute(0, 2, 3, 1), (student_cfg.hidden_size,)
                ).permute(0, 3, 1, 2)
                f_target = warp_erp(f_teacher_norm, rot, out_hw=(gh, gw))  # [B, D, 16, 32]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                f_student = student.forward_patch_features(tilted_lo, patch_mask=mask)
                f_pred = predictor(f_student)

            f_pred_norm = F.layer_norm(
                f_pred.float().permute(0, 2, 3, 1), (student_cfg.hidden_size,)
            ).permute(0, 3, 1, 2)
            f_stud_norm = F.layer_norm(
                f_student.float().permute(0, 2, 3, 1), (student_cfg.hidden_size,)
            ).permute(0, 3, 1, 2)

            mask_2d = mask.reshape(batch_size, 1, gh, gw).float()
            vis_2d = 1.0 - mask_2d
            area_4d = area[None, None, :, :]

            l1_map = (f_pred_norm - f_target).abs().mean(dim=1, keepdim=True)
            vis_l1_map = (f_stud_norm - f_target).abs().mean(dim=1, keepdim=True)

            masked_weights = area_4d * mask_2d
            vis_weights = area_4d * vis_2d
            loss_masked = (l1_map * masked_weights).sum() / masked_weights.sum().clamp_min(1e-6)
            loss_vis = (vis_l1_map * vis_weights).sum() / vis_weights.sum().clamp_min(1e-6)
            loss = loss_masked + 0.5 * loss_vis

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(student.parameters()) + list(predictor.parameters()), max_norm=1.0
            )
            optimizer.step()
            update_ema(teacher, student, decay=ema_decay)

            step_losses.append(float(loss.item()))

        if device.type == "cuda":
            torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    drift_final_weighted, drift_final_uniform = evaluate_rotational_drift(
        student, teacher, eval_upright_hi, eval_rot, area
    )

    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        if device.type == "cuda"
        else 0.0
    )
    steps_per_sec = steps / elapsed_s
    panoramas_per_sec = (steps * batch_size) / elapsed_s
    mean_watts = pmon.mean_watts
    joules_per_step = (mean_watts / steps_per_sec) if (mean_watts is not None and steps_per_sec > 0) else None
    drift_rel_reduction_pct = (
        100.0 * (drift0_weighted - drift_final_weighted) / max(drift0_weighted, 1e-8)
    )

    return {
        "hardware": query_gpu_info(),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "variant": variant,
        "student_resolution": [256, 512],
        "teacher_resolution": [384, 768],
        "steps": steps,
        "batch_size": batch_size,
        "total_panoramas": steps * batch_size,
        "elapsed_seconds": round(elapsed_s, 4),
        "steps_per_sec": round(steps_per_sec, 3),
        "panoramas_per_sec": round(panoramas_per_sec, 3),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "mean_gpu_watts": round(mean_watts, 2) if mean_watts is not None else None,
        "max_gpu_watts": round(pmon.max_watts, 2) if pmon.max_watts is not None else None,
        "joules_per_step": round(joules_per_step, 3) if joules_per_step is not None else None,
        "step_0_l1_loss": round(step_losses[0], 5),
        "step_final_l1_loss": round(step_losses[-1], 5),
        "drift_step_0_weighted": round(drift0_weighted, 6),
        "drift_step_final_weighted": round(drift_final_weighted, 6),
        "drift_step_0_uniform": round(drift0_uniform, 6),
        "drift_step_final_uniform": round(drift_final_uniform, 6),
        "drift_relative_reduction_pct": round(drift_rel_reduction_pct, 2),
        "step_losses": [round(x, 5) for x in step_losses],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="360-JEPA Live GPU Ray Adaptation Benchmark")
    parser.add_argument("--variant", default="vit_s16", choices=["vit_s16", "vit_b16", "vit_l16"])
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--output-json", default="results/adapt_bench.json")
    args = parser.parse_args()

    res = run_adaptation_benchmark(
        variant=args.variant,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"=== 360-JEPA Live Ray Adaptation ({res['variant']}, {res['steps']} steps, BS={res['batch_size']}) ===")
    print(f"Device: {res['device']} | Peak VRAM: {res['peak_vram_mib']:.1f} MiB")
    print(
        f"Throughput: {res['steps_per_sec']:.2f} steps/s | {res['panoramas_per_sec']:.2f} panoramas/s | "
        f"Power: {res['mean_gpu_watts']} W | Energy: {res['joules_per_step']} J/step"
    )
    print(f"L1 Loss: step 1 = {res['step_0_l1_loss']:.5f} -> step {res['steps']} = {res['step_final_l1_loss']:.5f}")
    print(
        f"Rotational Feature Drift (1 - cos_sim): step 0 = {res['drift_step_0_weighted']:.6f} -> "
        f"step {res['steps']} = {res['drift_step_final_weighted']:.6f} "
        f"(-{res['drift_relative_reduction_pct']:.2f}%)"
    )


if __name__ == "__main__":
    main()
