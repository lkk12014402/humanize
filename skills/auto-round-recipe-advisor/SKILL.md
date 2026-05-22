---
name: auto-round-recipe-advisor
description: "Recommend optimal quantization recipes for a given model and hardware target. Analyzes model architecture, hardware constraints, precision requirements, and historical results to suggest the best algorithm, scheme, format, and backend combination. Outputs reproducible CLI commands. Use when starting quantization of a new model or optimizing an existing setup."
---

# AutoRound Recipe Advisor

## Overview

This skill recommends the best quantization recipe given a model, target
hardware, and quality/performance requirements. It eliminates trial-and-error by
leveraging knowledge of the scheme/format/backend compatibility matrix and
historical performance data.

## When to Use

- Starting quantization of a new model (which scheme? which format?)
- Migrating to different hardware (what works on HPU vs CUDA?)
- Optimizing for specific constraints (minimize size? maximize accuracy?)
- Comparing algorithm choices (SignRound vs RTN vs AWQ?)

## Inputs

| Input | Required | Description |
|-------|----------|-------------|
| Model | Yes | HuggingFace model ID or local path |
| Hardware | Yes | Target: `cuda`, `hpu`, `cpu`, `xpu` |
| Priority | No | `accuracy` / `speed` / `size` / `balanced` (default: `balanced`) |
| Max bits | No | Maximum acceptable bit-width (default: 4) |
| Format constraint | No | Required export format (e.g., must use `auto_gptq` for vLLM) |
| Serving framework | No | Target serving: `vllm`, `sglang`, `tgi`, `llamacpp`, `local` |
| Time budget | No | Max acceptable quantization time |

## Outputs

- Ranked list of recommended recipes (top 3)
- Complete CLI commands for each recommendation
- Expected performance/accuracy tradeoffs
- Compatibility warnings

## Workflow

### Phase 1: Model Analysis

Detect model characteristics that affect recipe selection:

```python
from transformers import AutoConfig

config = AutoConfig.from_pretrained(model_id)

model_info = {
    "model_type": config.model_type,
    "num_params": estimate_params(config),
    "is_moe": hasattr(config, "num_local_experts") or "moe" in config.model_type,
    "is_vlm": model_type in SUPPORT_ONLY_TEXT_MODELS or is_mllm_model(model_id),
    "is_diffusion": is_diffusion_model(model_id),
    "vocab_size": config.vocab_size,
    "hidden_size": config.hidden_size,
    "num_layers": getattr(config, "num_hidden_layers", None),
}
```

### Phase 2: Constraint Resolution

Map hardware + serving framework to compatible formats and backends:

**Hardware → Backend mapping:**

| Hardware | Available Backends | Best Format |
|----------|-------------------|-------------|
| CUDA (Ampere+) | exllamav2, triton, marlin, torch | auto_round, auto_gptq |
| CUDA (older) | triton, torch | auto_round |
| HPU (Gaudi2/3) | hpu | auto_round |
| CPU (Intel) | ark, torch | auto_round |
| XPU (Intel) | torch | auto_round |
| Apple Silicon | mlx | mlx |

**Serving framework → Format mapping:**

| Framework | Required Format | Notes |
|-----------|----------------|-------|
| vLLM | auto_gptq, auto_awq, auto_round | Needs `VLLM_ENABLE_AR_EXT=1` for auto_round |
| SGLang | auto_gptq, auto_awq, auto_round | Similar to vLLM |
| llama.cpp | gguf | GGUF quantization types |
| TGI | auto_gptq, auto_awq | Standard GPTQ/AWQ |
| Local (transformers) | auto_round, auto_gptq, auto_awq | All formats work |

**Scheme constraints by format:**

| Format | Supported Schemes |
|--------|------------------|
| auto_round | All (W2-W8, FP8, MXFP, NVFP, GGUF) |
| auto_gptq | INT schemes (W2-W8) |
| auto_awq | W4A16 (group_size=128) |
| gguf | GGUF variants (Q2_K through Q8_0) |
| llm_compressor | INT, FP8 |

### Phase 3: Recipe Ranking

Score candidate recipes based on priority:

**Scoring weights by priority:**

| Priority | Accuracy | Speed | Size | Compatibility |
|----------|----------|-------|------|--------------|
| accuracy | 0.5 | 0.1 | 0.1 | 0.3 |
| speed | 0.1 | 0.5 | 0.1 | 0.3 |
| size | 0.1 | 0.1 | 0.5 | 0.3 |
| balanced | 0.3 | 0.25 | 0.15 | 0.3 |

**Recipe knowledge base (general rules):**

| Condition | Recommended Recipe |
|-----------|-------------------|
| Large model (>7B) + accuracy priority | W4A16 + SignRound (iters=1000) + auto_round format |
| Large model + speed priority | W4A16 + RTN (iters=0) + auto_gptq format (Marlin kernel) |
| Small model (<3B) + accuracy | W4A16 + SignRound (iters=2000) + group_size=64 |
| MoE model | W4A16 + SignRound + handle unfusing |
| VLM + text only | W4A16 + quant_nontext_module=False |
| Serving on vLLM | W4A16 + auto_gptq format (exllamav2 backend) |
| Serving on llama.cpp | GGUF Q4_K_M or Q5_K_M |
| FP8 capable hardware | FP8_STATIC (fastest quant, good accuracy) |
| Memory constrained | W2A16 or W3A16 + group_size=32 |
| Intel HPU | W4A16 + auto_round format + enable_torch_compile |
| Intel CPU | W4A16 + auto_round format + ARK backend |
| Apple Silicon | W4A16 + mlx format |

**Algorithm selection:**

| Algorithm | Best For | Tradeoff |
|-----------|----------|----------|
| SignRound (default) | Best accuracy | Slower (needs calibration iters) |
| RTN (`iters=0`) | Fastest quant | Lower accuracy |
| AWQ (`enable_awq=True`) | vLLM deployment | Good accuracy/speed balance |
| SignRoundV2 (`enable_alg_ext`) | Maximum accuracy | Slowest |
| AutoScheme (mixed) | Best accuracy/size tradeoff | Requires scheme search |

### Phase 4: Generate Commands

Output complete, reproducible CLI commands:

```markdown
## Recommendation #1: W4A16 SignRound (Best accuracy)

**Expected**: ~0.5% accuracy loss, 45s quant time on A100, 0.35GB output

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

**For vLLM serving:**
```bash
# Set env before starting vLLM
export VLLM_ENABLE_AR_EXT=1
vllm serve ./quantized/${MODEL_SLUG}_w4a16 --dtype float16
```

---

## Recommendation #2: FP8_STATIC (Fastest quantization)

**Expected**: ~0.2% accuracy loss, 8s quant time, larger output

```bash
auto-round \
  --model_name ${MODEL} \
  --scheme FP8_STATIC \
  --output_dir ./quantized/${MODEL_SLUG}_fp8 \
  --format auto_round
```

---

## Recommendation #3: W4A16 RTN (No calibration data needed)

**Expected**: ~1.5% accuracy loss, 5s quant time

```bash
auto-round \
  --model_name ${MODEL} \
  --scheme W4A16 \
  --iters 0 \
  --output_dir ./quantized/${MODEL_SLUG}_w4a16_rtn \
  --format auto_gptq
```
```

### Phase 5: Compatibility Warnings

Check for known issues:

| Condition | Warning |
|-----------|---------|
| Model not in tested list | "Untested model: run smoke test first" |
| MoE + GGUF | "GGUF export may not support MoE models" |
| W2A16 + large model | "W2 may have significant accuracy loss for models > 7B" |
| AWQ + group_size != 128 | "AWQ format requires group_size=128" |
| VLM + GGUF | "GGUF does not support VLM export" |
| Diffusion + serving framework | "Diffusion models not supported in vLLM/SGLang" |

## Special Cases

### MoE Models
```bash
auto-round \
  --model_name ${MOE_MODEL} \
  --scheme W4A16 \
  --iters 200 \
  --nsamples 128 \
  --output_dir ./quantized/ \
  --format auto_round
# MoE unfusing is automatic for supported models
```

### VLM Models (text-only quantization)
```bash
auto-round \
  --model_name ${VLM_MODEL} \
  --scheme W4A16 \
  --iters 200 \
  --nsamples 128 \
  --quant_nontext_module false \
  --output_dir ./quantized/ \
  --format auto_round
```

### Diffusion Models
```bash
auto-round \
  --model_name ${DIFFUSION_MODEL} \
  --scheme W4A16 \
  --iters 200 \
  --nsamples 4 \
  --num_inference_steps 5 \
  --output_dir ./quantized/ \
  --format auto_round
```

## Integration with Humanize RLCR

This skill serves as **Phase 0 (Recipe Advisor)** before RLCR:

1. Analyze model and constraints
2. Recommend recipe
3. User confirms or adjusts
4. Feed chosen recipe into benchmark-orchestrator as baseline
5. RLCR loop optimizes from there

## Key Files

| File | Purpose |
|------|---------|
| `auto_round/schemes.py` | PRESET_SCHEMES definitions |
| `auto_round/formats.py` | OutputFormat registry and compatibility |
| `auto_round/inference/backend.py` | BackendInfos capability matrix |
| `auto_round/special_model_handler.py` | Model type detection and special handling |
| `auto_round/utils/model.py` | Model loading, architecture detection |
| `auto_round/__main__.py` | CLI argument reference |

## Checklist

- [ ] Model characteristics analyzed (type, size, MoE, VLM, diffusion)
- [ ] Hardware and serving constraints identified
- [ ] Compatible formats and backends determined
- [ ] Candidate recipes ranked by priority
- [ ] Top 3 recipes with full CLI commands generated
- [ ] Compatibility warnings issued
- [ ] Expected performance/accuracy tradeoffs documented
