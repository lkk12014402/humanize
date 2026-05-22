# Recipe Knowledge Base

Reference for the auto-round-recipe-advisor skill. Contains empirical recipe
recommendations based on model characteristics and deployment targets.

## General Rules of Thumb

### By Model Size

| Model Size | Recommended Bits | Algorithm | iters | nsamples |
|-----------|-----------------|-----------|-------|----------|
| < 1B | W4A16 or W3A16 | SignRound | 200-500 | 128 |
| 1B-7B | W4A16 | SignRound | 200 | 128 |
| 7B-70B | W4A16 | SignRound | 200 | 128 |
| > 70B | W4A16 | SignRound | 100 | 64 |
| Any (speed priority) | W4A16 | RTN (iters=0) | 0 | — |
| Any (FP8 hardware) | FP8_STATIC | — | 0 | — |

### By Model Architecture

| Architecture | Special Handling | Recommended Recipe |
|-------------|-----------------|-------------------|
| Standard LLM | None | Default W4A16 SignRound |
| MoE | Auto-unfuse experts | W4A16, larger nsamples (256) |
| VLM (text-only) | `quant_nontext_module=False` | W4A16, text calibration |
| VLM (full) | `quant_nontext_module=True` | W4A16, multimodal calibration |
| Diffusion (DiT) | `num_inference_steps=5` | W4A16, nsamples=4-8 |
| Hybrid AR+DiT | Both phases | Separate AR and DiT recipes |

### By Deployment Target

| Target | Format | Backend | Extra Flags |
|--------|--------|---------|-------------|
| vLLM (CUDA) | auto_gptq | exllamav2 | — |
| vLLM (auto_round) | auto_round | triton | `VLLM_ENABLE_AR_EXT=1` |
| SGLang | auto_gptq | exllamav2 | — |
| llama.cpp | gguf | — | Choose Q4_K_M or Q5_K_M |
| TGI | auto_gptq | — | — |
| Local (transformers) | auto_round | auto-select | — |
| Intel HPU | auto_round | hpu | `--enable_torch_compile` |
| Intel CPU | auto_round | ark | Install `auto-round-lib` |
| Apple Silicon | mlx | mlx | — |

### By Quality Priority

| Priority | Algorithm | iters | Extra |
|----------|-----------|-------|-------|
| Maximum accuracy | SignRoundV2 | 1000+ | `enable_alg_ext=True`, group_size=64 |
| Good accuracy (default) | SignRound | 200 | Default settings |
| Balanced | SignRound | 100 | — |
| Fast quantization | RTN | 0 | No calibration needed |
| Smallest size | W2A16 | 500 | group_size=32, expect quality loss |
| Best size/quality | W4A16_MIXED | 200 | AutoScheme selects per-layer bits |

## Format Compatibility Matrix

| Scheme | auto_round | auto_gptq | auto_awq | gguf | llm_compressor | mlx |
|--------|-----------|-----------|----------|------|----------------|-----|
| W2A16 | ✅ | ✅ | ❌ | ✅ (Q2_K) | ✅ | ✅ |
| W3A16 | ✅ | ✅ | ❌ | ✅ (Q3_K) | ✅ | ✅ |
| W4A16 | ✅ | ✅ | ✅ | ✅ (Q4_K) | ✅ | ✅ |
| W8A16 | ✅ | ✅ | ❌ | ✅ (Q8_0) | ✅ | ✅ |
| FP8_STATIC | ✅ | ❌ | ❌ | ❌ | ✅ | ❌ |
| FP8_BLOCK | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| NVFP4 | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| MXFP4 | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ |
| W4A16_MIXED | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |

## Common Recipes (Copy-Paste)

### Standard W4A16 (Most Common)
```bash
auto-round \
  --model_name ${MODEL} \
  --scheme W4A16 \
  --iters 200 \
  --nsamples 128 \
  --seed 42 \
  --output_dir ./quantized/${MODEL_SLUG}_w4a16 \
  --format auto_round
```

### Fast RTN (No Calibration)
```bash
auto-round \
  --model_name ${MODEL} \
  --scheme W4A16 \
  --iters 0 \
  --output_dir ./quantized/${MODEL_SLUG}_w4a16_rtn \
  --format auto_round
```

### FP8 Static (Fastest with Good Quality)
```bash
auto-round \
  --model_name ${MODEL} \
  --scheme FP8_STATIC \
  --output_dir ./quantized/${MODEL_SLUG}_fp8 \
  --format auto_round
```

### Maximum Accuracy
```bash
auto-round \
  --model_name ${MODEL} \
  --scheme W4A16 \
  --iters 1000 \
  --nsamples 256 \
  --enable_alg_ext \
  --seed 42 \
  --output_dir ./quantized/${MODEL_SLUG}_w4a16_best \
  --format auto_round
```

### For vLLM Serving
```bash
auto-round \
  --model_name ${MODEL} \
  --scheme W4A16 \
  --iters 200 \
  --nsamples 128 \
  --output_dir ./quantized/${MODEL_SLUG}_w4a16_gptq \
  --format auto_gptq
```

### For llama.cpp
```bash
auto-round \
  --model_name ${MODEL} \
  --scheme Q4_K_M \
  --iters 200 \
  --nsamples 128 \
  --output_dir ./quantized/${MODEL_SLUG}_gguf \
  --format gguf
```

### VLM (Text-Only Quantization)
```bash
auto-round \
  --model_name ${VLM_MODEL} \
  --scheme W4A16 \
  --iters 200 \
  --nsamples 128 \
  --quant_nontext_module false \
  --output_dir ./quantized/${MODEL_SLUG}_w4a16 \
  --format auto_round
```

### Low Memory Mode
```bash
auto-round \
  --model_name ${MODEL} \
  --scheme W4A16 \
  --iters 200 \
  --nsamples 128 \
  --low_gpu_mem_usage \
  --output_dir ./quantized/${MODEL_SLUG}_w4a16 \
  --format auto_round
```

### Intel HPU
```bash
auto-round \
  --model_name ${MODEL} \
  --scheme W4A16 \
  --iters 200 \
  --nsamples 128 \
  --device hpu \
  --enable_torch_compile \
  --output_dir ./quantized/${MODEL_SLUG}_w4a16_hpu \
  --format auto_round
```

## Known Limitations

| Scenario | Limitation | Workaround |
|----------|-----------|------------|
| W2A16 on models < 3B | Significant quality loss | Use W3A16 or W4A16 instead |
| AWQ format | Only supports group_size=128 | Switch to auto_gptq for other sizes |
| GGUF + MoE | May not support all MoE models | Use auto_round format |
| FP8 + older GPU | Requires Ampere+ (SM 80+) | Fall back to INT4 |
| MLX format | Limited scheme support | Use W4A16 only |
| VLM + GGUF | Not supported | Use auto_round format |
