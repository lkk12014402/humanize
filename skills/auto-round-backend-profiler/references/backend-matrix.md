# Backend Compatibility Matrix

Reference for the auto-round-backend-profiler skill. Documents the full
backend capability matrix from `auto_round/inference/backend.py`.

## Backend Overview

| Backend Key | Device | Kernel Type | Priority | Best For |
|-------------|--------|-------------|----------|----------|
| `auto_gptq:exllamav2` | CUDA | CUDA/Marlin | 3 | Fastest INT4 inference |
| `auto_round:triton_v2` | CUDA | Triton JIT | 2 | Flexible, good perf |
| `auto_round:triton_asym` | CUDA | Triton JIT | 2 | Asymmetric quant |
| `auto_round:torch_v2` | CUDA/CPU | PyTorch | 1 | Universal fallback |
| `auto_round:ark` | CPU/XPU | Intel lib | 2 | Intel platforms |
| HPU backends | HPU | Gaudi | 2 | Habana Gaudi |
| `auto_round:mlx` | MPS | MLX | 2 | Apple Silicon |

## Compatibility Constraints

### ExLlamaV2 / Marlin
- Requires: `gptqmodel` or `auto-gptq` package
- bits: [4]
- group_size: [32, 64, 128] (must align with tensor dims)
- sym: [True, False]
- data_type: ["int"]
- in_features and out_features must be divisible by 32
- Packing format: auto_gptq

### Triton
- Requires: `triton` package
- bits: [2, 4, 8]
- group_size: [32, 64, 128, -1]
- sym: [True] (triton_v2), [False] (triton_asym)
- data_type: ["int"]
- in_features must be divisible by group_size
- Packing format: auto_round

### Torch Fallback
- No extra requirements
- bits: [2, 3, 4, 5, 6, 7, 8]
- group_size: any
- sym: [True, False]
- data_type: ["int", "nv_fp", "mx_fp"]
- Always available as last resort
- Packing format: auto_round

### ARK (Intel)
- Requires: `auto-round-lib` package
- Device: CPU, XPU
- bits: [4]
- group_size: [32, 64, 128]
- Optimized for Intel platforms

### HPU
- Requires: Habana runtime
- Device: HPU (Gaudi2, Gaudi3)
- bits: [4]
- data_type: ["int"]

## Selection Priority Rules

AutoRound selects the highest-priority backend that:
1. Supports the device
2. Supports the quantization config (bits, group_size, sym, data_type)
3. Has all requirements installed
4. Passes all checker functions (dimension alignment etc.)

If multiple backends match with same priority, the first registered wins.

## Performance Expectations

| Backend | Relative Speed | Memory Overhead | Notes |
|---------|---------------|----------------|-------|
| exllamav2/Marlin | 1.0x (fastest) | Lowest | Fused dequant+matmul |
| Triton | ~0.7-0.8x | Low | JIT compiled, flexible |
| Torch | ~0.4-0.5x | Medium | No kernel fusion |
| ARK (CPU) | Varies | Low | CPU-optimized |

## Troubleshooting

| Issue | Diagnosis | Fix |
|-------|-----------|-----|
| Falls back to torch | Print selected backend | Check dim alignment |
| exllamav2 not selected | Package missing | `pip install gptqmodel` |
| Triton OOM | Autotune cache | Set `TRITON_CACHE_DIR` |
| Numerical diff between backends | Expected | Compare with torch as reference |
