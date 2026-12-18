# Copyright 2026 DeepCybo-PhysAI Ecosystem Contributors
# Licensed under the Apache License, Version 2.0
"""Tests for static ONNX (opset 17/18), GGUF v3 (F32/F16/Q8_0), and safetensors exporters."""

import onnxruntime as ort
import torch
import torch.nn.functional as F

from jepa360_export import (
    Static360JepaViT,
    convert_state_dict_to_static360jepa,
    export_gguf,
    export_onnx,
    get_config,
    load_gguf_as_state_dict,
    load_safetensors_into_model,
    save_safetensors,
)
from safetensors.torch import save_file


def test_onnx_static_export_opset17_and_18_and_ort_parity(tmp_path):
    torch.manual_seed(7)
    cfg = get_config("vit_s16", image_size=(256, 512))
    model = Static360JepaViT(cfg, use_sdpa=False).eval()
    x = torch.randn(1, 3, 256, 512)
    with torch.no_grad():
        ref = model(x, patch_mask=None, static_batch=1)

    for opset in (17, 18):
        out_onnx = tmp_path / f"s16_op{opset}.onnx"
        audit = export_onnx(model, out_onnx, batch_size=1, opset_version=opset, verify=True)
        assert audit["opset"] == opset
        assert audit["input_shape"] == [1, 3, 256, 512]
        assert audit["output_shape"] == [1, 517, 384]
        assert audit["forbidden_ops_found"] == []

        sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
        ort_y = torch.from_numpy(sess.run(["last_hidden_state"], {"pixel_values": x.numpy()})[0])
        max_err = (ref - ort_y).abs().max().item()
        cos = F.cosine_similarity(ref.reshape(1, -1), ort_y.reshape(1, -1)).item()
        assert max_err < 5e-4
        assert cos >= 0.99999


def test_gguf_v3_roundtrip_f32_f16_q8_0(tmp_path):
    torch.manual_seed(11)
    cfg = get_config("vit_s16", image_size=(256, 512))
    model = Static360JepaViT(cfg, use_sdpa=False).eval()
    x = torch.randn(1, 3, 256, 512)
    with torch.no_grad():
        ref = model(x, patch_mask=None, static_batch=1)

    for qmode, min_cos in [("f32", 0.999999), ("f16", 0.9999), ("q8_0", 0.999)]:
        gguf_path = tmp_path / f"s16_{qmode}.gguf"
        info = export_gguf(model, gguf_path, quant_mode=qmode)
        assert gguf_path.read_bytes()[:4] == b"GGUF"
        meta, sd = load_gguf_as_state_dict(gguf_path)
        assert meta["general.architecture"] == "360jepa.vit"
        assert meta["360jepa.embedding_length"] == 384
        assert info["num_tensors"] == len(sd)

        m2 = Static360JepaViT(cfg, use_sdpa=False).eval()
        m2.load_state_dict(sd, strict=True)
        with torch.no_grad():
            y = m2(x, patch_mask=None, static_batch=1)
        cos = F.cosine_similarity(ref.reshape(1, -1), y.reshape(1, -1)).item()
        assert cos >= min_cos


def test_safetensors_native_and_hf_360jepa_mapping(tmp_path):
    torch.manual_seed(19)
    cfg = get_config("vit_s16", image_size=(256, 512))
    m1 = Static360JepaViT(cfg).eval()
    st_path = tmp_path / "native.safetensors"
    save_safetensors(m1, st_path)

    m2 = Static360JepaViT(cfg).eval()
    missing, unexpected = load_safetensors_into_model(m2, st_path, strict=True)
    assert missing == []
    assert unexpected == []
    for k, v in m1.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k])

    # Simulate student.-prefixed checkpoint without RoPE buffers and with fused qkv
    raw = {}
    for k, v in m1.state_dict().items():
        if k.startswith("rope_embeddings."):
            continue
        raw[f"student.backbone.{k}"] = v.clone()
    # Replace layer 0 q/k/v with fused qkv
    q_w = raw.pop("student.backbone.layer.0.attention.q_proj.weight")
    k_w = raw.pop("student.backbone.layer.0.attention.k_proj.weight")
    v_w = raw.pop("student.backbone.layer.0.attention.v_proj.weight")
    q_b = raw.pop("student.backbone.layer.0.attention.q_proj.bias")
    v_b = raw.pop("student.backbone.layer.0.attention.v_proj.bias")
    raw["student.backbone.blocks.0.attn.qkv.weight"] = torch.cat([q_w, k_w, v_w], dim=0)
    raw["student.backbone.blocks.0.attn.qkv.bias"] = torch.cat([q_b, v_b], dim=0)

    hf_path = tmp_path / "student_360jepa.safetensors"
    save_file(raw, str(hf_path))

    m3 = Static360JepaViT(cfg).eval()
    missing3, unexpected3 = load_safetensors_into_model(m3, hf_path, strict=True)
    assert missing3 == []
    assert unexpected3 == []
    for k, v in m1.state_dict().items():
        assert torch.equal(v, m3.state_dict()[k])
