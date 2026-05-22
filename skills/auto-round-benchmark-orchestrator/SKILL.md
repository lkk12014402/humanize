---
name: auto-round-benchmark-orchestrator
description: "Run multi-dimensional automated benchmarks for AutoRound across models, schemes, formats, and backends. Measures quantization time, inference latency, memory usage, and output quality. Produces structured comparison reports against baselines. Use when validating performance impact of changes, comparing quantization recipes, or establishing baselines."
---

# AutoRound Benchmark Orchestrator

## Overview

This skill automates multi-dimensional benchmarking across the AutoRound
quantization matrix: models × schemes × export formats × inference backends ×
hardware. It replaces the current narrow benchmark (Qwen3-0.6B, W4A16/FP8 only)
with a configurable, evidence-based performance validation system.

## When to Use

- Validating performance impact of PRs (quantization time, inference speed)
- Comparing new algorithms against existing ones
- Establishing baseline performance for new models
- Finding optimal recipe for a specific model/hardware combination
- CI performance gate (regression detection)

## Inputs

| Input | Required | Description |
|-------|----------|-------------|
| Models | Yes | Model IDs or paths to benchmark |
| Schemes | No | Quantization schemes (default: `W4A16`, `W8A16`, `FP8_STATIC`) |
| Formats | No | Export formats to test (default: `auto_round`) |
| Device | No | Target hardware (default: `cuda`) |
| Baseline ref | No | Git ref for A/B comparison |
| Budget | No | `quick` / `standard` / `full` (controls matrix size) |

## Outputs

- `benchmark-report.md` — Human-readable comparison tables
- `benchmark-results.json` — Machine-readable results (per AI-Infra schema)
- Per-cell metrics: quant_time, peak_ram, peak_vram, inference_latency, output_size

## Workflow

### Phase 1: Matrix Definition

Define the benchmark matrix based on budget:

**Quick (CI gate, ~10 min):**
```yaml
models: ["facebook/opt-125m"]
schemes: ["W4A16", "FP8_STATIC"]
formats: ["auto_round"]
iters: 50
nsamples: 32
```

**Standard (PR validation, ~30 min):**
```yaml
models: ["facebook/opt-125m", "Qwen/Qwen3-0.6B"]
schemes: ["W4A16", "W2A16", "W8A16", "FP8_STATIC", "NVFP4"]
formats: ["auto_round", "auto_gptq"]
iters: 200
nsamples: 128
```

**Full (release validation, ~2h):**
```yaml
models: ["facebook/opt-125m", "Qwen/Qwen3-0.6B", "meta-llama/Llama-3.2-1B"]
schemes: ["W4A16", "W2A16", "W3A16", "W8A16", "FP8_STATIC", "NVFP4", "MXFP4", "W4A16_MIXED"]
formats: ["auto_round", "auto_gptq", "auto_awq"]
iters: 200
nsamples: 128
inference_benchmark: true
```

### Phase 2: Quantization Benchmark

For each (model, scheme) cell:

```python
import time
import tracemalloc
import torch
from auto_round import AutoRound

tracemalloc.start()
torch.cuda.reset_peak_memory_stats()
start_time = time.time()

ar = AutoRound(
    model_name=model,
    scheme=scheme,
    iters=iters,
    nsamples=nsamples,
    seed=42,
)
compressed_model, layer_config = ar.quantize()

quant_time = time.time() - start_time
peak_ram = tracemalloc.get_traced_memory()[1] / (1024**3)  # GB
peak_vram = torch.cuda.max_memory_allocated() / (1024**3)  # GB

# Save in each format
for fmt in formats:
    output_dir = f"./benchmark_output/{model_slug}/{scheme}/{fmt}"
    ar.save_quantized(output_dir=output_dir, format=fmt)
    output_size = get_dir_size(output_dir) / (1024**3)  # GB
```

**Metrics collected per quantization run:**

| Metric | Unit | Tolerance (A/B) |
|--------|------|-----------------|
| `quant_time` | seconds | ±5% |
| `peak_ram` | GB | ±3% |
| `peak_vram` | GB | ±3% |
| `output_size` | GB | ±1% |
| `layers_quantized` | count | exact |

### Phase 3: Inference Benchmark (Optional)

For each saved quantized model, measure inference performance:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import time

model = AutoModelForCausalLM.from_pretrained(output_dir, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(output_dir)

# Warmup
for _ in range(3):
    inputs = tokenizer("Hello world", return_tensors="pt").to(model.device)
    model.generate(**inputs, max_new_tokens=32)

# Benchmark
latencies = []
for _ in range(10):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    torch.cuda.synchronize()
    start = time.time()
    outputs = model.generate(**inputs, max_new_tokens=128)
    torch.cuda.synchronize()
    latencies.append(time.time() - start)

# Metrics
tokens_generated = outputs.shape[1] - inputs["input_ids"].shape[1]
avg_latency = sum(latencies) / len(latencies)
throughput = tokens_generated / avg_latency  # tokens/sec
```

**Inference metrics:**

| Metric | Unit | Description |
|--------|------|-------------|
| `ttft` | ms | Time to first token |
| `throughput` | tokens/sec | Generation throughput |
| `latency_p50` | ms | Median end-to-end latency |
| `latency_p99` | ms | 99th percentile latency |

### Phase 4: A/B Comparison (Optional)

When `baseline_ref` is provided, run the same matrix on baseline:

```bash
# Save current results
mv benchmark_output/ pr_benchmark_output/

# Switch to baseline
git checkout ${BASELINE_REF}
pip install --no-build-isolation -e .

# Run same matrix
# ... (repeat Phase 2-3)

# Compare
python compare_results.py \
  --baseline baseline_benchmark_output/ \
  --current pr_benchmark_output/ \
  --tolerance-time 5 \
  --tolerance-memory 3 \
  --tolerance-size 1
```

**Comparison logic (from existing `performance_ut.sh` pattern):**

```python
def compare_metric(baseline, current, tolerance_pct):
    delta_pct = (current - baseline) / baseline * 100
    if abs(delta_pct) <= tolerance_pct:
        return "PASS", delta_pct
    elif delta_pct > tolerance_pct:
        return "REGRESSED", delta_pct  # slower/larger
    else:
        return "IMPROVED", delta_pct  # faster/smaller
```

### Phase 5: Report Generation

```markdown
## Benchmark Report

**Date:** 2025-05-21
**Hardware:** NVIDIA A100 80GB × 1
**Budget:** standard
**Baseline:** main (abc1234)

### Quantization Performance

| Model | Scheme | Time (s) | VRAM (GB) | Size (GB) | Δ Time | Δ VRAM | Verdict |
|-------|--------|----------|-----------|-----------|--------|--------|---------|
| opt-125m | W4A16 | 12.3 | 1.2 | 0.08 | -2% | 0% | ✅ |
| opt-125m | FP8 | 8.1 | 1.1 | 0.13 | +1% | 0% | ✅ |
| Qwen3-0.6B | W4A16 | 45.2 | 3.8 | 0.35 | +8% | +5% | ❌ |

### Inference Performance (if measured)

| Model | Scheme | Format | Backend | Throughput | TTFT | Δ Throughput |
|-------|--------|--------|---------|-----------|------|-------------|
| opt-125m | W4A16 | auto_round | triton | 142 tok/s | 28ms | +3% |

### Summary
- Total cells: 6
- PASS: 5 | REGRESSED: 1 | IMPROVED: 0
- Regression: Qwen3-0.6B/W4A16 quant time +8% (threshold: 5%)
```

## Smart Matrix Reduction

When running on PRs, reduce the matrix based on changed files:

| Changed Path | Required Benchmarks |
|-------------|-------------------|
| `auto_round/data_type/int.py` | All INT schemes (W2-W8) |
| `auto_round/data_type/fp8.py` | FP8_STATIC, FP8_BLOCK |
| `auto_round/data_type/mxfp.py` | MXFP4, MXFP6, MXFP8 |
| `auto_round/data_type/nvfp.py` | NVFP4 |
| `auto_round/export/export_to_*/` | Specific format only |
| `auto_round/algorithms/` | Full scheme set, representative models |
| `auto_round/calibration/` | Full model set, representative schemes |
| `auto_round_extension/cuda/` | CUDA inference benchmark |
| `auto_round_extension/triton/` | Triton inference benchmark |

## Integration with Humanize RLCR

This skill serves as the **benchmark gate** before entering an RLCR loop:

1. Run baseline benchmark (Phase 0 in RLCR)
2. After RLCR produces patches, re-run benchmark
3. Compare: if regression detected, feed back into loop
4. Final report accompanies PR

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `AR_BENCH_BUDGET` | `standard` | Matrix size: quick/standard/full |
| `AR_BENCH_DEVICE` | `cuda` | Target hardware |
| `AR_BENCH_SEED` | `42` | Random seed for reproducibility |
| `AR_BENCH_OUTPUT` | `./benchmark_output` | Results directory |
| `HF_HOME` | `~/.cache/huggingface` | Model cache |

## Key Files

| File | Purpose |
|------|---------|
| `benchmark_both.py` | Existing A/B comparison infrastructure |
| `performance_ut.sh` | Existing perf baseline pattern |
| `auto_round/schemes.py` | PRESET_SCHEMES definitions |
| `auto_round/formats.py` | Available export formats |
| `auto_round/inference/backend.py` | Backend capability matrix |

## Checklist

- [ ] Matrix defined (models × schemes × formats)
- [ ] Budget level selected (quick/standard/full)
- [ ] Quantization benchmark completed
- [ ] Metrics collected (time, RAM, VRAM, size)
- [ ] Inference benchmark completed (if budget allows)
- [ ] A/B comparison run (if baseline provided)
- [ ] Report generated with verdicts
- [ ] Regressions identified with root cause hypothesis
- [ ] Results saved to artifacts directory
