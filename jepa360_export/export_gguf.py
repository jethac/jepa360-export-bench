# Copyright 2026 DeepCybo-PhysAI Ecosystem Contributors
# Licensed under the Apache License, Version 2.0
"""Pure-Python GGUF v3 Vision Tensor Exporter & Reader (F32, F16, Q8_0)."""

from __future__ import annotations

import struct
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from .config import Jepa360Config
from .model import Static360JepaViT

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32
QK8_0 = 32


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class GGMLType(IntEnum):
    F32 = 0
    F16 = 1
    Q8_0 = 8


_Q8_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (QK8_0,))])


def quantize_q8_0(array: np.ndarray) -> bytes:
    """Quantize a float32/float16 numpy array into GGML Q8_0 blocks (34 bytes per 32 weights)."""
    flat = np.ascontiguousarray(array, dtype=np.float32).reshape(-1)
    if flat.size % QK8_0 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by {QK8_0}, got {flat.size}")
    blocks = flat.reshape(-1, QK8_0)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float16)
    scale = d.astype(np.float32)[:, None]
    inv_scale = np.where(scale > 0.0, 1.0 / scale, 0.0)
    qs = np.clip(np.round(blocks * inv_scale), -127, 127).astype(np.int8)

    out = np.empty(blocks.shape[0], dtype=_Q8_0_DTYPE)
    out["d"] = d
    out["qs"] = qs
    return out.tobytes()


def dequantize_q8_0(raw_bytes: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML Q8_0 binary buffer back to float32 numpy array."""
    n_elems = int(np.prod(shape))
    if n_elems % QK8_0 != 0:
        raise ValueError(f"Q8_0 shape {shape} is not divisible by {QK8_0}")
    n_blocks = n_elems // QK8_0
    expected_bytes = n_blocks * _Q8_0_DTYPE.itemsize
    if len(raw_bytes) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} Q8_0 bytes, got {len(raw_bytes)}")
    blocks = np.frombuffer(raw_bytes, dtype=_Q8_0_DTYPE, count=n_blocks)
    d = blocks["d"].astype(np.float32)[:, None]
    qs = blocks["qs"].astype(np.float32)
    return (d * qs).reshape(shape)


def _pack_string(s: str) -> bytes:
    encoded = s.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_kv(key: str, vtype: GGUFValueType, value: Any) -> bytes:
    buf = bytearray(_pack_string(key))
    buf.extend(struct.pack("<I", int(vtype)))
    if vtype == GGUFValueType.UINT32:
        buf.extend(struct.pack("<I", int(value)))
    elif vtype == GGUFValueType.INT32:
        buf.extend(struct.pack("<i", int(value)))
    elif vtype == GGUFValueType.UINT64:
        buf.extend(struct.pack("<Q", int(value)))
    elif vtype == GGUFValueType.FLOAT32:
        buf.extend(struct.pack("<f", float(value)))
    elif vtype == GGUFValueType.BOOL:
        buf.extend(struct.pack("<B", 1 if value else 0))
    elif vtype == GGUFValueType.STRING:
        buf.extend(_pack_string(str(value)))
    elif vtype == GGUFValueType.ARRAY:
        elem_type, items = value
        buf.extend(struct.pack("<IQ", int(elem_type), len(items)))
        for item in items:
            if elem_type == GGUFValueType.UINT32:
                buf.extend(struct.pack("<I", int(item)))
            elif elem_type == GGUFValueType.FLOAT32:
                buf.extend(struct.pack("<f", float(item)))
            elif elem_type == GGUFValueType.STRING:
                buf.extend(_pack_string(str(item)))
            else:
                raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF value type: {vtype}")
    return bytes(buf)


def _align_up(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _build_metadata_kvs(config: Jepa360Config, quant_mode: str) -> List[Tuple[str, GGUFValueType, Any]]:
    gh, gw = config.grid_size
    return [
        ("general.architecture", GGUFValueType.STRING, "360jepa.vit"),
        ("general.name", GGUFValueType.STRING, f"360-JEPA-{config.variant}"),
        ("general.file_type", GGUFValueType.STRING, quant_mode.upper()),
        ("360jepa.variant", GGUFValueType.STRING, config.variant),
        ("360jepa.image_height", GGUFValueType.UINT32, config.image_size[0]),
        ("360jepa.image_width", GGUFValueType.UINT32, config.image_size[1]),
        ("360jepa.patch_size", GGUFValueType.UINT32, config.patch_size),
        ("360jepa.grid_height", GGUFValueType.UINT32, gh),
        ("360jepa.grid_width", GGUFValueType.UINT32, gw),
        ("360jepa.embedding_length", GGUFValueType.UINT32, config.hidden_size),
        ("360jepa.block_count", GGUFValueType.UINT32, config.num_hidden_layers),
        ("360jepa.attention.head_count", GGUFValueType.UINT32, config.num_attention_heads),
        ("360jepa.feed_forward_length", GGUFValueType.UINT32, config.intermediate_size),
        ("360jepa.register_token_count", GGUFValueType.UINT32, config.num_register_tokens),
        ("360jepa.rope.freq_base", GGUFValueType.FLOAT32, config.rope_theta),
        ("360jepa.attention.layer_norm_epsilon", GGUFValueType.FLOAT32, config.layer_norm_eps),
        ("360jepa.attention.q_bias", GGUFValueType.BOOL, config.q_bias),
        ("360jepa.attention.k_bias", GGUFValueType.BOOL, config.k_bias),
        ("360jepa.attention.v_bias", GGUFValueType.BOOL, config.v_bias),
    ]


def _select_tensor_type(name: str, arr: np.ndarray, quant_mode: str) -> GGMLType:
    mode = quant_mode.lower()
    if mode == "f32":
        return GGMLType.F32
    if mode == "f16":
        if arr.ndim >= 2 and "rope_embeddings" not in name:
            return GGMLType.F16
        return GGMLType.F32
    if mode == "q8_0":
        # Quantize 2D linear projection weights whose row width is divisible by 32
        if arr.ndim == 2 and arr.shape[-1] % QK8_0 == 0 and name.endswith(".weight"):
            return GGMLType.Q8_0
        if arr.ndim >= 2 and "rope_embeddings" not in name:
            return GGMLType.F16
        return GGMLType.F32
    raise ValueError(f"Unsupported quant_mode {quant_mode!r}; choose from 'f32', 'f16', 'q8_0'")


def export_gguf(
    model: Static360JepaViT,
    output_path: str | Path,
    quant_mode: str = "q8_0",
) -> Dict[str, Any]:
    """Export Static360JepaViT to a standalone GGUF v3 binary file."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kvs = _build_metadata_kvs(model.config, quant_mode=quant_mode)
    state = model.state_dict()

    tensor_entries: List[Tuple[str, Tuple[int, ...], GGMLType, bytes]] = []
    type_counts: Dict[str, int] = {"F32": 0, "F16": 0, "Q8_0": 0}

    for name, tensor in state.items():
        arr = tensor.detach().cpu().to(torch.float32).numpy()
        gtype = _select_tensor_type(name, arr, quant_mode)
        if gtype == GGMLType.F32:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            type_counts["F32"] += 1
        elif gtype == GGMLType.F16:
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
            type_counts["F16"] += 1
        elif gtype == GGMLType.Q8_0:
            raw = quantize_q8_0(arr)
            type_counts["Q8_0"] += 1
        else:
            raise AssertionError(f"Unhandled GGMLType {gtype}")
        tensor_entries.append((name, tuple(arr.shape), gtype, raw))

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", GGUF_VERSION, len(tensor_entries), len(kvs)))
    for k, vt, val in kvs:
        header.extend(_pack_kv(k, vt, val))

    # Build tensor info table with relative offsets into aligned data section
    tensor_info = bytearray()
    data_offset = 0
    padded_blobs: List[bytes] = []
    for name, shape, gtype, raw in tensor_entries:
        tensor_info.extend(_pack_string(name))
        # GGUF stores dims in GGML order (innermost / fastest-varying dimension first)
        ggml_dims = list(reversed(shape))
        tensor_info.extend(struct.pack("<I", len(ggml_dims)))
        for d in ggml_dims:
            tensor_info.extend(struct.pack("<Q", int(d)))
        tensor_info.extend(struct.pack("<IQ", int(gtype), data_offset))

        aligned_len = _align_up(len(raw), GGUF_DEFAULT_ALIGNMENT)
        pad_len = aligned_len - len(raw)
        padded_blobs.append(raw + (b"\x00" * pad_len))
        data_offset += aligned_len

    pre_data = bytes(header) + bytes(tensor_info)
    header_pad = _align_up(len(pre_data), GGUF_DEFAULT_ALIGNMENT) - len(pre_data)

    with open(out_path, "wb") as f:
        f.write(pre_data)
        if header_pad:
            f.write(b"\x00" * header_pad)
        for blob in padded_blobs:
            f.write(blob)

    return {
        "path": str(out_path),
        "quant_mode": quant_mode.lower(),
        "num_tensors": len(tensor_entries),
        "type_counts": type_counts,
        "file_size_bytes": out_path.stat().st_size,
    }


def _read_string(buf: memoryview, pos: int) -> Tuple[str, int]:
    (slen,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    s = bytes(buf[pos : pos + slen]).decode("utf-8")
    return s, pos + slen


def _read_kv_value(buf: memoryview, pos: int, vtype: GGUFValueType) -> Tuple[Any, int]:
    if vtype == GGUFValueType.UINT32:
        return struct.unpack_from("<I", buf, pos)[0], pos + 4
    if vtype == GGUFValueType.INT32:
        return struct.unpack_from("<i", buf, pos)[0], pos + 4
    if vtype == GGUFValueType.UINT64:
        return struct.unpack_from("<Q", buf, pos)[0], pos + 8
    if vtype == GGUFValueType.FLOAT32:
        return struct.unpack_from("<f", buf, pos)[0], pos + 4
    if vtype == GGUFValueType.BOOL:
        return bool(struct.unpack_from("<B", buf, pos)[0]), pos + 1
    if vtype == GGUFValueType.STRING:
        return _read_string(buf, pos)
    raise ValueError(f"Unsupported GGUF KV read type: {vtype}")


def read_gguf(path: str | Path) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Read and dequantize a GGUF v3 file back into metadata + float32 numpy tensors."""
    data = Path(path).read_bytes()
    mv = memoryview(data)
    if bytes(mv[:4]) != GGUF_MAGIC:
        raise ValueError(f"Invalid GGUF magic: {bytes(mv[:4])!r}")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", mv, 4)
    if version != GGUF_VERSION:
        raise ValueError(f"Unsupported GGUF version: {version}")

    pos = 4 + 4 + 8 + 8
    metadata: Dict[str, Any] = {}
    for _ in range(n_kv):
        key, pos = _read_string(mv, pos)
        (vtype_raw,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        val, pos = _read_kv_value(mv, pos, GGUFValueType(vtype_raw))
        metadata[key] = val

    tensor_specs: List[Tuple[str, Tuple[int, ...], GGMLType, int]] = []
    for _ in range(n_tensors):
        tname, pos = _read_string(mv, pos)
        (ndims,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        ggml_dims = struct.unpack_from(f"<{ndims}Q", mv, pos)
        pos += 8 * ndims
        shape = tuple(reversed(ggml_dims))
        gtype_raw, rel_offset = struct.unpack_from("<IQ", mv, pos)
        pos += 12
        tensor_specs.append((tname, shape, GGMLType(gtype_raw), rel_offset))

    data_start = _align_up(pos, GGUF_DEFAULT_ALIGNMENT)
    tensors: Dict[str, np.ndarray] = {}
    for tname, shape, gtype, rel_offset in tensor_specs:
        start = data_start + rel_offset
        n_elems = int(np.prod(shape))
        if gtype == GGMLType.F32:
            raw = bytes(mv[start : start + n_elems * 4])
            tensors[tname] = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        elif gtype == GGMLType.F16:
            raw = bytes(mv[start : start + n_elems * 2])
            tensors[tname] = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
        elif gtype == GGMLType.Q8_0:
            n_bytes = (n_elems // QK8_0) * _Q8_0_DTYPE.itemsize
            raw = bytes(mv[start : start + n_bytes])
            tensors[tname] = dequantize_q8_0(raw, shape)
        else:
            raise ValueError(f"Unsupported GGMLType {gtype}")

    return metadata, tensors


def load_gguf_as_state_dict(path: str | Path) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Load GGUF v3 file as PyTorch float32 state_dict."""
    meta, arrays = read_gguf(path)
    return meta, {k: torch.from_numpy(v) for k, v in arrays.items()}
