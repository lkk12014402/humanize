---
name: auto-round-backend-profiler
description: "Profile and compare inference backends for quantized AutoRound models. Determines which backends are compatible, benchmarks each one, identifies performance bottlenecks, and recommends the optimal backend. Optionally runs torch profiler for kernel-level analysis. Use when optimizing inference performance or debugging slow quantized model serving."
---

# AutoRound Backend Profiler

## Overview

This skill profiles quantized model inference across available backends,
identifies the optimal backend for a given quantization config, and provides
kernel-level performance analysis when needed. It addresses the complexity of
AutoRound's backend matrix (Triton, Marlin/ExLlamaV2, CUDA, Torch, ARK, HPU,
MLX) by automating compatibility checking and comparative benchmarking.

## When to Use

- After quantization: find the fastest inference backend
- Debugging slow inference: identify kernel bottlenecks
- Backend selection: determine why a specific backend wasn't auto-selected
- New backend development: compare against existing backends
- Deployment planning: choose between vLLM-ext, standalone, or framework serving

## Inputs

| Input | Required | Description |
|-------|----------|-------------|
| Model path | Yes | Path to quantized model directory |
| Device | No | Target device (default: auto-detect) |
| Profile depth | No | `quick` / `standard` / `deep` (default: `standard`) |
| Prompt | No | Test prompt for inference (default: standard benchmark prompt) |
| Max new tokens | No | Tokens to generate per run (default: 128) |

## Outputs

- `backend-report.md` — Backend comparison table with recommendations
- `profile-trace.json` — Torch profiler trace (if deep profiling)
- Per-backend metrics: latency, throughput, memory, kernel breakdown

## Workflow

### Phase 1: Model Inspection

Load quantization config and determine what backends are theoretically compatible:

```python
import json
import os
from auto_round.inference.backend import BackendInfos

# Load quantization config
config_path = os.path.join(model_path, "quantize_config.json")
with open(config_path) as f:
    quant_config = json.load(f)

model_quant_info = {
    "bits": quant_config.get("bits", 4),
    "group_size": quant_config.get("group_size", 128),
    "sym": quant_config.get("sym", True),
    "data_type": quant_config.get("data_type", "int"),
    "packing_format": quant_config.get("quant_method", "auto_round"),
    "device": device,
}
```

### Phase 2: Backend Compatibility Check

For each registered backend, verify compatibility:

```python
compatible_backends = []
incompatible_backends = []

for backend_key, info in BackendInfos.items():
    reasons = check_backend_compatibility(info, model_quant_info)
    if not reasons:
        compatible_backends.append(backend_key)
    else:
        incompatible_backends.append((backend_key, reasons))

def check_backend_compatibility(backend_info, quant_info):
    """Return list of incompatibility reasons, or empty list if compatible."""
    reasons = []
    if quant_info["device"] not in backend_info.device:
        reasons.append(f"device {quant_info['device']} not in {backend_info.device}")
    if quant_info["bits"] not in backend_info.bits:
        reasons.append(f"bits={quant_info['bits']} not supported")
    if quant_info["group_size"] not in backend_info.group_size:
        reasons.append(f"group_size={quant_info['group_size']} not supported")
    if quant_info["sym"] not in backend_info.sym:
        reasons.append(f"sym={quant_info['sym']} not supported")
    if quant_info["data_type"] not in backend_info.data_type:
        reasons.append(f"data_type={quant_info['data_type']} not supported")
    if quant_info["packing_format"] not in backend_info.packing_format:
        reasons.append(f"format={quant_info['packing_format']} not supported")
    # Check requirements
    for req in backend_info.requirements:
        if not is_package_available(req):
            reasons.append(f"missing requirement: {req}")
    return reasons
```

**Output compatibility matrix:**

```markdown
### Backend Compatibility

| Backend | Compatible | Priority | Reason if Incompatible |
|---------|-----------|----------|----------------------|
| auto_gptq:exllamav2 | ✅ | 3 | — |
| auto_round:triton_v2 | ✅ | 2 | — |
| auto_round:torch_v2 | ✅ | 1 | — |
| auto_round:marlin | ❌ | — | sym=False not supported |
| auto_round:ark | ❌ | — | device cuda not in [cpu, xpu] |
```

### Phase 3: Backend Benchmarking

Benchmark each compatible backend:

```python
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

results = {}

for backend in compatible_backends:
    # Force specific backend
    os.environ["AR_FORCE_BACKEND"] = backend

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, device_map="auto", torch_dtype=torch.float16
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path)

        # Warmup
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        for _ in range(3):
            model.generate(**inputs, max_new_tokens=32)

        # Benchmark
        torch.cuda.reset_peak_memory_stats()
        latencies = []
        for _ in range(10):
            torch.cuda.synchronize()
            start = time.time()
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
            torch.cuda.synchronize()
            latencies.append(time.time() - start)

        tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
        results[backend] = {
            "latency_mean": sum(latencies) / len(latencies),
            "latency_p50": sorted(latencies)[5],
            "latency_p99": sorted(latencies)[9],
            "throughput": tokens / (sum(latencies) / len(latencies)),
            "peak_vram": torch.cuda.max_memory_allocated() / (1024**3),
            "tokens_generated": tokens,
        }
    except Exception as e:
        results[backend] = {"error": str(e)}
    finally:
        del model
        torch.cuda.empty_cache()
```

### Phase 4: Deep Profiling (Optional)

When `profile_depth=deep`, run torch profiler on the best backend:

```python
from torch.profiler import profile, record_function, ProfilerActivity

best_backend = max(results, key=lambda k: results[k].get("throughput", 0))

os.environ["AR_FORCE_BACKEND"] = best_backend
model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_path)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

# Warmup
for _ in range(3):
    model.generate(**inputs, max_new_tokens=32)

# Profile
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
) as prof:
    model.generate(**inputs, max_new_tokens=max_new_tokens)

# Export trace
prof.export_chrome_trace("profile-trace.json")

# Kernel table
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
```

**Deep profiling output:**

```markdown
### Kernel Analysis (Top 10 by CUDA time)

| Kernel | Calls | CUDA Total | CUDA Avg | % Total |
|--------|-------|-----------|----------|---------|
| triton_quantized_matmul | 384 | 12.5ms | 32.6μs | 45% |
| attention_fwd | 32 | 8.2ms | 256μs | 30% |
| layernorm_fwd | 64 | 2.1ms | 32.8μs | 7.6% |
| ... | | | | |

### Observations
- Quantized matmul dominates (45%) — expected for weight-only quant
- Attention is second (30%) — standard for autoregressive decode
- No obvious bottleneck in dequantization overhead

### Optimization Opportunities
- Consider Marlin kernel for W4A16 (fused dequant+matmul)
- Attention could benefit from FlashAttention integration
- Batch size 1 decode is memory-bound (expected)
```

### Phase 5: Report and Recommendation

```markdown
## Backend Profiler Report

**Model:** ./quantized/Qwen3-0.6B_w4a16
**Config:** W4A16, group_size=128, sym=True, format=auto_round
**Device:** NVIDIA A100 80GB

### Benchmark Results

| Backend | Throughput | Latency (p50) | VRAM | Status |
|---------|-----------|---------------|------|--------|
| auto_gptq:exllamav2 | 187 tok/s | 684ms | 2.1GB | ✅ Best |
| auto_round:triton_v2 | 142 tok/s | 901ms | 2.3GB | ✅ |
| auto_round:torch_v2 | 89 tok/s | 1438ms | 2.4GB | ✅ Fallback |

### Recommendation

**Use `auto_gptq:exllamav2`** for this configuration:
- 31% faster than Triton backend
- 110% faster than Torch fallback
- Lowest memory usage

**To force this backend:**
```python
from auto_round.inference.backend import dynamic_import_inference_linear
# Backend is auto-selected by priority when loading model
# Priority: exllamav2 (3) > triton (2) > torch (1)
```

### Why other backends were excluded

| Backend | Reason |
|---------|--------|
| marlin | Requires sym=True AND specific group_size alignment |
| ark | CPU/XPU only |
| hpu | Requires Gaudi hardware |
```

## Common Backend Issues

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| Falls back to torch backend | Dimension not aligned for triton/exllama | Check in_features % 32 == 0 |
| OOM on load | Multiple backends tried | Set `AR_FORCE_BACKEND` |
| Numerical mismatch | Backend dequant difference | Compare with torch fallback |
| Slow first inference | JIT compilation (triton) | Warmup runs needed |
| Missing package error | Backend dependency not installed | Install: `pip install gptqmodel` / `auto-round-lib` |

## Integration with Humanize RLCR

This skill serves as the **Profiler Gate** in an RLCR loop:

1. After benchmark gate identifies performance gap
2. Backend profiler identifies specific bottleneck
3. Kernel analysis guides optimization direction
4. RLCR loop targets the identified bottleneck

## Key Files

| File | Purpose |
|------|---------|
| `auto_round/inference/backend.py` | `BackendInfos`, `dynamic_import_inference_linear()` |
| `auto_round_extension/cuda/` | CUDA QuantLinear implementations |
| `auto_round_extension/triton/` | Triton QuantLinear + autotune |
| `auto_round_extension/torch/` | Pure PyTorch fallback |
| `auto_round_extension/hpu/` | HPU backends |
| `auto_round_extension/ark/` | Intel ARK backends |
| `auto_round_extension/mlx/` | MLX backend |
| `auto_round_extension/vllm_ext/` | vLLM integration |

## Checklist

- [ ] Quantized model config loaded and parsed
- [ ] All backends checked for compatibility
- [ ] Compatible backends benchmarked (latency, throughput, VRAM)
- [ ] Best backend identified and recommended
- [ ] Incompatible backends documented with reasons
- [ ] Deep profiling run (if requested)
- [ ] Kernel bottlenecks identified (if deep)
- [ ] Optimization opportunities noted
- [ ] Report generated
