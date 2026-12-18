# Copyright 2026 DeepCybo-PhysAI Ecosystem Contributors
# Licensed under the Apache License, Version 2.0
"""Precision & Runtime Parity Scorecard for Static-Shape 360-JEPA (S/B/L)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa360_export.config import get_config
from jepa360_export.export_gguf import export_gguf, load_gguf_as_state_dict
from jepa360_export.export_onnx import export_onnx
from jepa360_export.model import Static360JepaViT
from jepa360_export.power import GpuPowerMonitor, query_gpu_info
from jepa360_export.safetensors_io import save_safetensors


class CudaInt8Linear(nn.Module):
    """Per-channel INT8 weight + dynamic per-token INT8 activation Linear using torch._int_mm."""

    def __init__(self, linear: nn.Linear, compute_dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.compute_dtype = compute_dtype

        w = linear.weight.detach().to(torch.float32)
        w_amax = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        w_scale = (w_amax / 127.0).squeeze(1)  # [out_features]
        w_int8 = torch.clamp(torch.round(w / (w_scale[:, None])), -127, 127).to(torch.int8)

        self.register_buffer("weight_int8_t", w_int8.t().contiguous())  # [in, out]
        self.register_buffer("weight_scale", w_scale.to(compute_dtype))  # [out]
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(compute_dtype))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features)
        x_amax = x_2d.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
        x_scale = x_amax / 127.0  # [M, 1]
        x_int8 = torch.clamp(torch.round(x_2d / x_scale), -127, 127).to(torch.int8)

        acc_i32 = torch._int_mm(x_int8, self.weight_int8_t)
        out = acc_i32.to(torch.float32) * (x_scale.to(torch.float32) * self.weight_scale.to(torch.float32)[None, :])
        if self.bias is not None:
            out = out + self.bias.to(torch.float32)
        return out.to(self.compute_dtype).reshape(*orig_shape, self.out_features)


def convert_model_to_cuda_int8(
    fp32_model: Static360JepaViT, compute_dtype: torch.dtype = torch.float16
) -> Static360JepaViT:
    """Replace all nn.Linear modules in Static360JepaViT with CudaInt8Linear."""
    q_model = copy.deepcopy(fp32_model).eval().to(compute_dtype)
    for blk in q_model.layer:
        blk.attention.q_proj = CudaInt8Linear(blk.attention.q_proj, compute_dtype)
        blk.attention.k_proj = CudaInt8Linear(blk.attention.k_proj, compute_dtype)
        blk.attention.v_proj = CudaInt8Linear(blk.attention.v_proj, compute_dtype)
        blk.attention.o_proj = CudaInt8Linear(blk.attention.o_proj, compute_dtype)
        blk.mlp.up_proj = CudaInt8Linear(blk.mlp.up_proj, compute_dtype)
        blk.mlp.down_proj = CudaInt8Linear(blk.mlp.down_proj, compute_dtype)
    return q_model


def check_fp8_support(device: torch.device) -> Tuple[bool, str]:
    """Probe native FP8 tensor core GEMM support on the active CUDA device."""
    if device.type != "cuda":
        return False, "no CUDA device"
    cc = torch.cuda.get_device_capability(device)
    try:
        a = torch.randn(64, 64, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        s = torch.ones(1, device=device, dtype=torch.float32)
        _ = torch._scaled_mm(a, a.t(), scale_a=s, scale_b=s, out_dtype=torch.bfloat16)
        return True, f"supported on sm_{cc[0]}{cc[1]}"
    except Exception as exc:
        return False, f"unsupported on sm_{cc[0]}{cc[1]} (requires >= sm_89 / DGX Spark sm_121a): {exc}"


def compute_parity(ref_fp32: torch.Tensor, test_out: torch.Tensor) -> Dict[str, float]:
    """Compute exact numerical parity metrics against FP32 reference."""
    ref = ref_fp32.detach().to(torch.float64).reshape(-1)
    got = test_out.detach().to(torch.float64).reshape(-1)
    diff = (ref - got).abs()
    cos = F.cosine_similarity(ref.unsqueeze(0), got.unsqueeze(0), dim=-1).item()
    return {
        "max_abs_err": round(float(diff.max().item()), 6),
        "mean_abs_err": round(float(diff.mean().item()), 6),
        "cosine_sim": round(float(cos), 6),
    }


def measure_latency_and_power(
    fn: Callable[[], Any],
    warmup_iters: int = 15,
    min_iters: int = 80,
    min_duration_s: float = 1.5,
    sync_cuda: bool = True,
) -> Dict[str, Any]:
    """Benchmark median/p95 ms and sustained GPU board power draw."""
    for _ in range(warmup_iters):
        fn()
    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()

    latencies_ms: List[float] = []
    t_wall_start = time.perf_counter()
    with GpuPowerMonitor(interval_s=0.1) as pmon:
        iters = 0
        while iters < min_iters or (time.perf_counter() - t_wall_start) < min_duration_s:
            t0 = time.perf_counter()
            fn()
            if sync_cuda and torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            iters += 1

    arr = np.array(latencies_ms, dtype=np.float64)
    median_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    mean_watts = pmon.mean_watts
    joules = (mean_watts * (median_ms / 1000.0)) if mean_watts is not None else None

    return {
        "iters": iters,
        "median_ms": round(median_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "panoramas_per_sec": round(1000.0 / median_ms, 2) if median_ms > 0 else 0.0,
        "mean_gpu_watts": round(mean_watts, 2) if mean_watts is not None else None,
        "joules_per_panorama": round(joules, 4) if joules is not None else None,
    }


def benchmark_variant(
    variant: str,
    artifacts_dir: Path,
    device: torch.device,
    fp8_supported: bool,
    fp8_reason: str,
) -> Dict[str, Any]:
    torch.manual_seed(1234)
    cfg = get_config(variant, image_size=(256, 512))
    model_fp32 = Static360JepaViT(cfg, use_sdpa=False).eval()
    x_cpu = torch.randn(1, 3, 256, 512, dtype=torch.float32)

    # Save .safetensors, static ONNX (opset 17), and GGUF v3 (F16 + Q8_0)
    variant_dir = artifacts_dir / variant
    variant_dir.mkdir(parents=True, exist_ok=True)
    st_path = save_safetensors(model_fp32, variant_dir / f"{variant}.safetensors")
    onnx_info = export_onnx(
        model_fp32, variant_dir / f"{variant}_static.onnx", batch_size=1, opset_version=17
    )
    gguf_q8_info = export_gguf(model_fp32, variant_dir / f"{variant}_q8_0.gguf", quant_mode="q8_0")
    gguf_f16_info = export_gguf(model_fp32, variant_dir / f"{variant}_f16.gguf", quant_mode="f16")

    # Reference FP32 output on target device
    model_fp32_dev = copy.deepcopy(model_fp32).to(device).eval()
    x_dev = x_cpu.to(device)
    with torch.no_grad():
        ref_out = model_fp32_dev(x_dev, patch_mask=None, static_batch=1).detach().cpu()

    rows: Dict[str, Any] = {}

    # 1. PyTorch FP32
    with torch.no_grad():
        fp32_perf = measure_latency_and_power(
            lambda: model_fp32_dev(x_dev, patch_mask=None, static_batch=1),
            sync_cuda=(device.type == "cuda"),
        )
    rows["pytorch_fp32"] = {
        "status": "ok",
        **compute_parity(ref_out, ref_out),
        **fp32_perf,
    }
    del model_fp32_dev
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. PyTorch BF16
    if device.type == "cuda":
        model_bf16 = copy.deepcopy(model_fp32).to(device=device, dtype=torch.bfloat16).eval()
        x_bf16 = x_dev.to(torch.bfloat16)
        with torch.no_grad():
            out_bf16 = model_bf16(x_bf16, patch_mask=None, static_batch=1).cpu()
            bf16_perf = measure_latency_and_power(
                lambda: model_bf16(x_bf16, patch_mask=None, static_batch=1),
            )
        rows["pytorch_bf16"] = {
            "status": "ok",
            **compute_parity(ref_out, out_bf16),
            **bf16_perf,
        }
        del model_bf16
        torch.cuda.empty_cache()

    # 3. PyTorch FP16
    if device.type == "cuda":
        model_fp16 = copy.deepcopy(model_fp32).to(device=device, dtype=torch.float16).eval()
        x_fp16 = x_dev.to(torch.float16)
        with torch.no_grad():
            out_fp16 = model_fp16(x_fp16, patch_mask=None, static_batch=1).cpu()
            fp16_perf = measure_latency_and_power(
                lambda: model_fp16(x_fp16, patch_mask=None, static_batch=1),
            )
        rows["pytorch_fp16"] = {
            "status": "ok",
            **compute_parity(ref_out, out_fp16),
            **fp16_perf,
        }
        del model_fp16
        torch.cuda.empty_cache()

    # 4. PyTorch INT8 (CUDA _int_mm)
    if device.type == "cuda":
        model_int8 = convert_model_to_cuda_int8(model_fp32, compute_dtype=torch.float16).to(device).eval()
        x_fp16 = x_dev.to(torch.float16)
        with torch.no_grad():
            out_int8 = model_int8(x_fp16, patch_mask=None, static_batch=1).cpu()
            int8_perf = measure_latency_and_power(
                lambda: model_int8(x_fp16, patch_mask=None, static_batch=1),
            )
        rows["pytorch_int8"] = {
            "status": "ok",
            **compute_parity(ref_out, out_int8),
            **int8_perf,
        }
        del model_int8
        torch.cuda.empty_cache()

    # 5. GGUF Q8_0 round-trip dequantized inference parity & timing (FP32 compute to isolate Q8_0 quant error)
    _, q8_sd = load_gguf_as_state_dict(gguf_q8_info["path"])
    model_q8 = Static360JepaViT(cfg, use_sdpa=False).eval()
    model_q8.load_state_dict(q8_sd, strict=True)
    if device.type == "cuda":
        model_q8 = model_q8.to(device=device, dtype=torch.float32)
        x_q8 = x_dev
    else:
        x_q8 = x_cpu
    with torch.no_grad():
        out_q8 = model_q8(x_q8, patch_mask=None, static_batch=1).cpu()
        q8_perf = measure_latency_and_power(
            lambda: model_q8(x_q8, patch_mask=None, static_batch=1),
            sync_cuda=(device.type == "cuda"),
        )
    rows["gguf_q8_0"] = {
        "status": "ok",
        "gguf_bytes": gguf_q8_info["file_size_bytes"],
        **compute_parity(ref_out, out_q8),
        **q8_perf,
    }
    del model_q8
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 6. FP8 status
    if not fp8_supported:
        rows["pytorch_fp8"] = {
            "status": "unsupported",
            "reason": fp8_reason,
        }

    # 7. ONNX Runtime (CUDAExecutionProvider -> fallback CPUExecutionProvider)
    if device.type == "cuda":
        torch_lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(torch_lib_dir) and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(torch_lib_dir)

    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail and device.type == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        ep_label = "CUDAExecutionProvider"
    else:
        providers = ["CPUExecutionProvider"]
        ep_label = "CPUExecutionProvider"

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_info["path"]), sess_options=sess_opts, providers=providers)
    active_ep = sess.get_providers()[0]
    ort_in = {"pixel_values": x_cpu.numpy()}
    ort_out = torch.from_numpy(sess.run(["last_hidden_state"], ort_in)[0])
    ort_perf = measure_latency_and_power(
        lambda: sess.run(["last_hidden_state"], ort_in),
        sync_cuda=False,
    )
    rows["onnxruntime"] = {
        "status": "ok",
        "provider": active_ep,
        "requested_provider": ep_label,
        **compute_parity(ref_out, ort_out),
        **ort_perf,
    }
    del sess

    num_params = sum(p.numel() for p in model_fp32.parameters())
    return {
        "variant": variant,
        "num_params": num_params,
        "config": cfg.to_dict(),
        "artifacts": {
            "safetensors_bytes": st_path.stat().st_size,
            "onnx_opset": onnx_info["opset"],
            "onnx_nodes": onnx_info["num_nodes"],
            "onnx_forbidden_ops": onnx_info["forbidden_ops_found"],
            "onnx_bytes": onnx_info["file_size_bytes"],
            "gguf_f16_bytes": gguf_f16_info["file_size_bytes"],
            "gguf_q8_0_bytes": gguf_q8_info["file_size_bytes"],
        },
        "runtimes": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="360-JEPA Export & Inference Parity Scorecard")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["vit_s16", "vit_b16", "vit_l16"],
        choices=["vit_s16", "vit_b16", "vit_l16"],
    )
    parser.add_argument("--artifacts-dir", default="results/exports")
    parser.add_argument("--output-json", default="results/scorecard.json")
    parser.add_argument("--adapt-json", default="results/adapt_bench.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp8_supported, fp8_reason = check_fp8_support(device)
    gpu_info = query_gpu_info()

    models_report: Dict[str, Any] = {}
    for variant in args.variants:
        print(f"Benchmarking {variant}...")
        models_report[variant] = benchmark_variant(
            variant=variant,
            artifacts_dir=Path(args.artifacts_dir),
            device=device,
            fp8_supported=fp8_supported,
            fp8_reason=fp8_reason,
        )

    scorecard: Dict[str, Any] = {
        "hardware": gpu_info,
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "onnxruntime_providers": ort.get_available_providers(),
        "fp8_probe": {"supported": fp8_supported, "detail": fp8_reason},
        "models": models_report,
    }

    adapt_path = Path(args.adapt_json)
    if adapt_path.exists():
        scorecard["adaptation_benchmark"] = json.loads(adapt_path.read_text(encoding="utf-8"))

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    print("\n=== Precision & Runtime Parity Scorecard ===")
    header = f"{'Variant':<9} | {'Runtime':<14} | {'cos_sim':<9} | {'max_err':<9} | {'med ms':<8} | {'p95 ms':<8} | {'Watts':<7} | {'J/pano':<8}"
    print(header)
    print("-" * len(header))
    for v, vdata in models_report.items():
        for rname, rdata in vdata["runtimes"].items():
            if rdata.get("status") != "ok":
                print(f"{v:<9} | {rname:<14} | {'N/A':<9} | {'N/A':<9} | {'N/A':<8} | {'N/A':<8} | {'N/A':<7} | {rdata.get('reason', 'unsupported')}")
                continue
            print(
                f"{v:<9} | {rname:<14} | {rdata['cosine_sim']:<9.6f} | {rdata['max_abs_err']:<9.6f} | "
                f"{rdata['median_ms']:<8.3f} | {rdata['p95_ms']:<8.3f} | "
                f"{str(rdata['mean_gpu_watts']):<7} | {str(rdata['joules_per_panorama']):<8}"
            )


if __name__ == "__main__":
    main()
