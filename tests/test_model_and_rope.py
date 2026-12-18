# Copyright 2026 DeepCybo-PhysAI Ecosystem Contributors
# Licensed under the Apache License, Version 2.0
"""Tests for Static-RoPE 360-JEPA / DINOv3 architecture and presets."""

import torch

from jepa360_export import Static360JepaViT, get_config


def test_presets_architecture_specs():
    specs = [
        ("vit_s16", 384, 12, 6, 64),
        ("vit_b16", 768, 12, 12, 64),
        ("vit_l16", 1024, 24, 16, 64),
    ]
    for name, d, layers, heads, head_dim in specs:
        cfg = get_config(name, image_size=(256, 512))
        assert cfg.hidden_size == d
        assert cfg.num_hidden_layers == layers
        assert cfg.num_attention_heads == heads
        assert cfg.head_dim == head_dim
        assert cfg.num_register_tokens == 4
        assert cfg.num_patches == 512
        assert cfg.num_tokens == 517
        assert cfg.rope_theta == 100.0
        assert cfg.layer_norm_eps == 1e-5
        assert cfg.q_bias is True
        assert cfg.k_bias is False
        assert cfg.v_bias is True


def test_static_rope_buffers_and_forward_shapes():
    cfg = get_config("vit_s16", image_size=(256, 512))
    model = Static360JepaViT(cfg, use_sdpa=False).eval()

    assert model.rope_embeddings.cos.shape == (512, 64)
    assert model.rope_embeddings.sin.shape == (512, 64)

    attn0 = model.layer[0].attention
    assert attn0.q_proj.bias is not None
    assert attn0.k_proj.bias is None
    assert attn0.v_proj.bias is not None

    x = torch.randn(2, 3, 256, 512)
    with torch.no_grad():
        tokens = model(x)
        grid = model.forward_patch_features(x)
    assert tokens.shape == (2, 517, 384)
    assert grid.shape == (2, 384, 16, 32)


def test_sdpa_matches_explicit_attention_and_mask_works():
    torch.manual_seed(0)
    cfg = get_config("vit_s16", image_size=(256, 512))
    m_ref = Static360JepaViT(cfg, use_sdpa=False).eval()
    m_sdpa = Static360JepaViT(cfg, use_sdpa=True).eval()
    m_sdpa.load_state_dict(m_ref.state_dict())

    x = torch.randn(1, 3, 256, 512)
    mask = torch.zeros(1, 512, dtype=torch.bool)
    mask[:, :64] = True

    with torch.no_grad():
        y_ref = m_ref(x)
        y_sdpa = m_sdpa(x)
        y_masked = m_ref(x, patch_mask=mask)

    assert (y_ref - y_sdpa).abs().max().item() < 1e-5
    assert y_masked.shape == y_ref.shape
    assert (y_masked - y_ref).abs().max().item() > 1e-3
