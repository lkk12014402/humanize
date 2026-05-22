# Benchmark Matrix Presets

Reference for the auto-round-benchmark-orchestrator skill. Defines standard
benchmark matrices for different budget levels.

## Quick Budget (~10 min, CI gate)

```yaml
name: quick
models:
  - facebook/opt-125m
schemes:
  - W4A16
  - FP8_STATIC
formats:
  - auto_round
params:
  iters: 50
  nsamples: 32
  seed: 42
metrics:
  - quant_time
  - peak_vram
  - output_size
  - layers_quantized
tolerances:
  quant_time: 10%   # relaxed for small test
  peak_vram: 5%
  output_size: 1%
```

## Standard Budget (~30 min, PR validation)

```yaml
name: standard
models:
  - facebook/opt-125m
  - Qwen/Qwen3-0.6B
schemes:
  - W4A16
  - W2A16
  - W8A16
  - FP8_STATIC
  - NVFP4
formats:
  - auto_round
  - auto_gptq
params:
  iters: 200
  nsamples: 128
  seed: 42
metrics:
  - quant_time
  - peak_ram
  - peak_vram
  - output_size
  - layers_quantized
tolerances:
  quant_time: 5%
  peak_ram: 3%
  peak_vram: 3%
  output_size: 1%
```

## Full Budget (~2h, release validation)

```yaml
name: full
models:
  - facebook/opt-125m
  - Qwen/Qwen3-0.6B
  - meta-llama/Llama-3.2-1B
schemes:
  - W4A16
  - W2A16
  - W3A16
  - W5A16
  - W8A16
  - FP8_STATIC
  - FP8_BLOCK
  - NVFP4
  - MXFP4
  - MXFP8
  - W4A16_MIXED
formats:
  - auto_round
  - auto_gptq
  - auto_awq
params:
  iters: 200
  nsamples: 128
  seed: 42
inference_benchmark: true
inference_params:
  warmup_runs: 5
  benchmark_runs: 20
  max_new_tokens: 128
  prompt: "The future of artificial intelligence is"
metrics:
  - quant_time
  - peak_ram
  - peak_vram
  - output_size
  - layers_quantized
  - inference_throughput
  - inference_latency_p50
  - inference_latency_p99
  - inference_ttft
tolerances:
  quant_time: 5%
  peak_ram: 3%
  peak_vram: 3%
  output_size: 1%
  inference_throughput: 5%
  inference_latency_p50: 5%
```

## Smart Reduction Rules

When benchmarking a PR, reduce the matrix based on changed files:

| Changed Area | Models | Schemes | Formats |
|-------------|--------|---------|---------|
| `data_type/int.py` | opt-125m, Qwen3-0.6B | W2-W8 INT | auto_round |
| `data_type/fp8.py` | opt-125m, Qwen3-0.6B | FP8_STATIC, FP8_BLOCK | auto_round |
| `data_type/mxfp.py` | opt-125m | MXFP4, MXFP8 | auto_round |
| `data_type/nvfp.py` | opt-125m | NVFP4 | auto_round |
| `export/export_to_autogptq/` | opt-125m | W4A16 | auto_gptq |
| `export/export_to_awq/` | opt-125m | W4A16 | auto_awq |
| `algorithms/` | opt-125m, Qwen3-0.6B | W4A16, W2A16, FP8 | auto_round |
| `calibration/` | opt-125m, Qwen3-0.6B | W4A16 | auto_round |
| `auto_round_extension/triton/` | opt-125m | W4A16 | auto_round (+ inference) |
| `auto_round_extension/cuda/` | opt-125m | W4A16 | auto_gptq (+ inference) |

## Results Schema

```json
{
  "metadata": {
    "date": "2025-05-21T14:00:00Z",
    "budget": "standard",
    "hardware": "NVIDIA A100 80GB",
    "auto_round_version": "0.5.0",
    "baseline_ref": "main@abc1234",
    "pr_ref": "feature-branch@def5678"
  },
  "results": [
    {
      "model": "Qwen/Qwen3-0.6B",
      "scheme": "W4A16",
      "format": "auto_round",
      "metrics": {
        "quant_time": 45.2,
        "peak_ram_gb": 4.1,
        "peak_vram_gb": 3.8,
        "output_size_gb": 0.35,
        "layers_quantized": 24
      },
      "baseline_metrics": { "..." },
      "deltas": {
        "quant_time": "+3.2%",
        "peak_vram_gb": "+1.1%"
      },
      "verdict": "PASS"
    }
  ]
}
```
