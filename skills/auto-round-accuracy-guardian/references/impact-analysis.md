# Impact Analysis Reference

This document maps source file changes to their accuracy/performance impact
scope, used by the accuracy-guardian and benchmark-orchestrator skills.

## File → Impact Mapping

### Core Quantization (highest impact)

| Path Pattern | Impact | Test Priority |
|-------------|--------|---------------|
| `auto_round/algorithms/quantization/*.py` | All algorithms affected | P0: full scheme test |
| `auto_round/data_type/int.py` | INT schemes (W2-W8) | P0 |
| `auto_round/data_type/fp8.py` | FP8_STATIC, FP8_BLOCK | P0 |
| `auto_round/data_type/mxfp.py` | MXFP4, MXFP6, MXFP8 | P0 |
| `auto_round/data_type/nvfp.py` | NVFP4 | P0 |
| `auto_round/data_type/gguf.py` | GGUF variants | P1 |
| `auto_round/data_type/utils.py` | All data types | P0 |

### Calibration (medium-high impact)

| Path Pattern | Impact | Test Priority |
|-------------|--------|---------------|
| `auto_round/calibration/llm.py` | All LLM quantization | P0 |
| `auto_round/calibration/mllm.py` | VLM quantization | P1 |
| `auto_round/calibration/diffusion.py` | Diffusion quantization | P1 |

### Schemes and Routing

| Path Pattern | Impact | Test Priority |
|-------------|--------|---------------|
| `auto_round/schemes.py` | Scheme definitions | P0: affected schemes |
| `auto_round/auto_scheme/*.py` | Mixed-precision | P1 |
| `auto_round/autoround.py` | Model routing | P0 |
| `auto_round/compressors/entry.py` | Compressor routing | P0 |

### Export (format-specific impact)

| Path Pattern | Impact | Test Priority |
|-------------|--------|---------------|
| `auto_round/export/export_to_autoround/` | auto_round format | P1 |
| `auto_round/export/export_to_autogptq/` | auto_gptq format | P1 |
| `auto_round/export/export_to_awq/` | auto_awq format | P1 |
| `auto_round/export/export_to_gguf/` | GGUF format | P1 |
| `auto_round/export/export_to_llmcompressor/` | llm_compressor format | P2 |
| `auto_round/formats.py` | Format registry | P1 |

### Model Support

| Path Pattern | Impact | Test Priority |
|-------------|--------|---------------|
| `auto_round/special_model_handler.py` | Affected model types | P1 |
| `auto_round/modeling/fused_moe/` | MoE models | P1 |
| `auto_round/compressors/mllm/` | VLM models | P1 |
| `auto_round/compressors/diffusion/` | Diffusion models | P2 |

### Inference Backends (performance impact)

| Path Pattern | Impact | Test Priority |
|-------------|--------|---------------|
| `auto_round/inference/backend.py` | Backend selection | P1 |
| `auto_round_extension/cuda/` | CUDA inference | P1: inference bench |
| `auto_round_extension/triton/` | Triton inference | P1: inference bench |
| `auto_round_extension/hpu/` | HPU inference | P2 |
| `auto_round_extension/ark/` | ARK inference | P2 |
| `auto_round_extension/torch/` | Torch fallback | P1 |

### Low Impact (documentation, CI, tests)

| Path Pattern | Impact | Test Priority |
|-------------|--------|---------------|
| `docs/` | No accuracy impact | Skip |
| `test/` | No accuracy impact | Skip |
| `.azure-pipelines/` | No accuracy impact | Skip |
| `.github/` | No accuracy impact | Skip |
| `README*.md` | No accuracy impact | Skip |

## Model Selection by Impact

### P0 Models (always test)
- `facebook/opt-125m` — fast, catches basic regressions
- `Qwen/Qwen3-0.6B` — main CI model, good coverage

### P1 Models (test when relevant)
- `meta-llama/Llama-3.2-1B` — standard LLM
- `Qwen/Qwen2-VL-2B-Instruct` — VLM (when VLM paths affected)
- MoE model TBD — (when MoE paths affected)

### P2 Models (full validation only)
- Larger models for release validation
- Diffusion models (when diffusion paths affected)

## Scheme Groups

| Group | Schemes | Test When |
|-------|---------|-----------|
| INT core | W4A16, W2A16, W8A16 | Core algorithm changes |
| FP8 | FP8_STATIC, FP8_BLOCK | FP8 data type changes |
| MXFP | MXFP4, MXFP8 | MXFP data type changes |
| NVFP | NVFP4 | NVFP data type changes |
| Mixed | W4A16_MIXED | AutoScheme changes |
| GGUF | Q4_K_M, Q5_K_M | GGUF changes |
| All | Full PRESET_SCHEMES | Release validation |
