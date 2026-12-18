# jepa360-export-bench

Apache-2.0 static-shape **360-JEPA / DINOv3** exporter (**ONNX opset 17/18**, standalone **GGUF v3** `F32`/`F16`/`Q8_0`, and **`.safetensors`**) paired with a live GPU **cross-frame ray adaptation** and **precision/runtime parity** benchmark suite.

## Why Static-RoPE Matters for Edge & Accelerator Compilers

Standard HuggingFace `DINOv3ViTModel` computes 2D Rotary Position Embeddings dynamically (`arange`, `meshgrid`, `cos`, `sin`, `Shape`, `Expand`) inside `forward()`. That fragments or fails compilation on:
- **Ryzen AI VAIML** (`Strix Halo XDNA2` NPU ONNX compiler)
- **NVIDIA TensorRT** (`DGX Spark sm_121a`)
- **AMD MIGraphX** (`Strix Halo gfx1151`)

`jepa360_export` eliminates all runtime coordinate/trig generation by pre-baking 2D axial RoPE as static `[512, head_dim]` `cos`/`sin` buffers (for `256x512` ERP -> `16x32` patches + `1` CLS + `4` register tokens = `517` tokens, `rope_theta=100.0`, `layer_norm_eps=1e-5`, Q/V bias, no K bias, LayerScale, GELU MLP). Exported ONNX graphs contain **zero** `Range`, `Shape`, `Cos`, `Sin`, `GridSample`, `Expand`, `NonZero`, or control-flow ops.

## Quickstart

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe onnx onnxscript "onnxruntime-gpu==1.22.0" safetensors numpy pytest
```

### Run Unit Tests
```powershell
.venv\Scripts\python.exe -m pytest -v
```

### Export Static ONNX, GGUF v3 (`Q8_0`/`F16`), and `.safetensors`
```python
from jepa360_export import (
    get_config,
    Static360JepaViT,
    export_onnx,
    export_gguf,
    save_safetensors,
    load_safetensors_into_model,
)

model = Static360JepaViT(get_config("vit_s16", image_size=(256, 512))).eval()
save_safetensors(model, "vit_s16.safetensors")
audit = export_onnx(model, "vit_s16_static.onnx", batch_size=1, opset_version=17)
assert audit["forbidden_ops_found"] == []

gguf_info = export_gguf(model, "vit_s16_q8_0.gguf", quant_mode="q8_0")
```

### Run Live GPU Cross-Frame Ray Adaptation Benchmark (40 Steps)
```powershell
.venv\Scripts\python.exe bench_adapt_gpu.py --variant vit_s16 --steps 40 --batch-size 4
```

### Run Precision & Runtime Parity Scorecard (`ViT-S/16`, `ViT-B/16`, `ViT-L/16`)
```powershell
.venv\Scripts\python.exe bench_inference.py --variants vit_s16 vit_b16 vit_l16
```

See [REPORT.md](REPORT.md) and [results/scorecard.json](results/scorecard.json) for full hardware measurements on `alienware-builder`.

## License

Apache-2.0 — see [LICENSE](LICENSE).
