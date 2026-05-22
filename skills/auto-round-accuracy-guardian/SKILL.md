---
name: auto-round-accuracy-guardian
description: "Detect accuracy regression in AutoRound PRs and commits. Analyzes code changes to determine impact scope, selects appropriate model/task/scheme test matrix, runs lm_eval comparison between baseline and PR branch, and produces structured PASS/REGRESSED/INCONCLUSIVE reports. Use when reviewing PRs, validating algorithm changes, or as a gate before merge."
---

# AutoRound Accuracy Guardian

## Overview

This skill detects accuracy regressions by analyzing what code changed, mapping
changes to affected quantization paths, running targeted `lm_eval` comparisons,
and reporting structured results. It replaces ad-hoc manual accuracy checks with
a repeatable, evidence-based workflow.

## When to Use

- Before merging PRs that touch quantization algorithms, schemes, or export logic
- After refactoring core quantization paths
- When adding new data types that might affect existing schemes
- As a gate in RLCR loops that modify quantization behavior
- When investigating reported accuracy drops

## Inputs

| Input | Required | Description |
|-------|----------|-------------|
| Change scope | Yes | PR diff, commit SHA, or list of changed files |
| Baseline ref | Yes | Branch or commit to compare against (default: `main`) |
| Hardware | No | Target device: `cuda`, `cpu`, `hpu` (default: `cuda`) |
| Models override | No | Explicit model list (skips auto-detection) |
| Tasks override | No | Explicit lm_eval tasks (skips auto-detection) |
| Threshold | No | Accuracy delta tolerance (default: 0.02 = 2%) |

## Outputs

- `accuracy-report.md` — Structured comparison table with PASS/REGRESSED/INCONCLUSIVE per cell
- `accuracy-details.json` — Machine-readable results for CI integration
- Per-model/scheme/task breakdown with baseline vs PR accuracy

## Workflow

### Phase 1: Impact Analysis

Analyze the changed files to determine which quantization paths are affected.

**Impact mapping rules:**

| Changed Path Pattern | Impact Scope |
|---------------------|--------------|
| `auto_round/data_type/*.py` | Data type: test all schemes using that dtype |
| `auto_round/algorithms/quantization/` | Algorithm: test SignRound, RTN across representative models |
| `auto_round/export/export_to_*` | Export format: test roundtrip for that format |
| `auto_round/schemes.py` | Schemes: test affected preset schemes |
| `auto_round/auto_scheme/` | AutoScheme: test mixed-precision paths |
| `auto_round/calibration/` | Calibration: test across model types |
| `auto_round/compressors/` | Compressor: test affected model categories |
| `auto_round/special_model_handler.py` | Model support: test affected model types |
| `auto_round/modeling/fused_moe/` | MoE: test MoE models specifically |
| `auto_round/compressors/mllm/` | VLM: test VLM models |
| `auto_round/compressors/diffusion/` | Diffusion: test diffusion models |
| `auto_round_extension/*/qlinear_*.py` | Backend kernel: test inference accuracy on that backend |
| `auto_round/inference/backend.py` | Backend selection: test all backends |

### Phase 2: Test Matrix Selection

Based on impact scope, select the minimum test matrix.

**Representative models by category:**

| Category | Model | Size | Notes |
|----------|-------|------|-------|
| Small LLM | `facebook/opt-125m` | 125M | Fast smoke test |
| Medium LLM | `Qwen/Qwen3-0.6B` | 0.6B | Main CI model |
| MoE | `deepseek-ai/DeepSeek-V2-Lite` | — | If MoE paths affected |
| VLM | `Qwen/Qwen2-VL-2B-Instruct` | 2B | If VLM paths affected |

**Scheme selection by impact:**

| Impact | Schemes to Test |
|--------|----------------|
| Core algorithm | `W4A16`, `W2A16`, `W8A16`, `FP8_STATIC` |
| Specific data type | Schemes using that data type |
| Export only | `W4A16` (representative) |
| Calibration | `W4A16`, `W4A16_MIXED` |

**Evaluation tasks:**

| Task | Metric | Use When |
|------|--------|----------|
| `lambada_openai` | `acc` | Always (primary) |
| `piqa` | `acc` | Core algorithm changes |
| `hellaswag` | `acc_norm` | When budget allows |

### Phase 3: Run Accuracy Comparison

For each cell in the test matrix:

```bash
# 1. Quantize with baseline
git checkout ${BASELINE_REF}
pip install --no-build-isolation -e .
auto-round \
  --model_name ${MODEL} \
  --scheme ${SCHEME} \
  --output_dir ./baseline_output/${MODEL_SLUG}_${SCHEME} \
  --format auto_round \
  --iters 200 \
  --nsamples 128

# 2. Evaluate baseline
auto-round-eval \
  --model ./baseline_output/${MODEL_SLUG}_${SCHEME} \
  --tasks ${TASKS} \
  --batch_size auto \
  --output ./baseline_results/${MODEL_SLUG}_${SCHEME}.json

# 3. Quantize with PR branch
git checkout ${PR_REF}
pip install --no-build-isolation -e .
auto-round \
  --model_name ${MODEL} \
  --scheme ${SCHEME} \
  --output_dir ./pr_output/${MODEL_SLUG}_${SCHEME} \
  --format auto_round \
  --iters 200 \
  --nsamples 128

# 4. Evaluate PR
auto-round-eval \
  --model ./pr_output/${MODEL_SLUG}_${SCHEME} \
  --tasks ${TASKS} \
  --batch_size auto \
  --output ./pr_results/${MODEL_SLUG}_${SCHEME}.json
```

**Shortcut for fast validation:**

```python
from auto_round import AutoRound
from test.helpers import evaluate_accuracy

# Quick single-model check
ar = AutoRound(model_name, scheme=scheme, iters=200, nsamples=128)
ar.quantize()
ar.save_quantized(output_dir=output_dir, format="auto_round")
evaluate_accuracy(output_dir, task="lambada_openai", threshold=0.25)
```

### Phase 4: Compare and Report

**Verdict logic:**

```
For each (model, scheme, task) cell:
  delta = pr_accuracy - baseline_accuracy
  if delta >= -threshold:
    verdict = "PASS"
  elif delta < -threshold and delta >= -(threshold * 2):
    verdict = "INCONCLUSIVE"  # needs more samples or larger model
  else:
    verdict = "REGRESSED"
```

**Report format:**

```markdown
## Accuracy Guardian Report

**Change scope:** algorithm/quantization
**Baseline:** main (abc1234)
**PR:** feature-branch (def5678)
**Threshold:** ±2%

### Results

| Model | Scheme | Task | Baseline | PR | Delta | Verdict |
|-------|--------|------|----------|-----|-------|---------|
| opt-125m | W4A16 | lambada | 0.379 | 0.381 | +0.002 | ✅ PASS |
| Qwen3-0.6B | W4A16 | lambada | 0.612 | 0.583 | -0.029 | ❌ REGRESSED |
| Qwen3-0.6B | FP8_STATIC | lambada | 0.658 | 0.655 | -0.003 | ✅ PASS |

### Summary
- Total cells: 6
- PASS: 5
- REGRESSED: 1
- INCONCLUSIVE: 0

### Regression Details
- **Qwen3-0.6B / W4A16 / lambada**: -2.9% (threshold: 2%)
  - Likely cause: changes to `auto_round/data_type/int.py` affect INT4 quantization
  - Suggested investigation: check scale computation in `quant_tensor_int()`
```

## Integration with Humanize RLCR

This skill can serve as a **stop-hook accuracy gate** in an RLCR loop:

1. After Claude implements changes in a round
2. Before Codex review, run accuracy guardian on the diff
3. If REGRESSED: feed regression details into next round prompt
4. If PASS: proceed to Codex review

**Stop-hook integration pattern:**

```
Round N summary written
  → Accuracy Guardian runs on diff vs base_commit
  → If REGRESSED: inject regression report into round-(N+1)-prompt.md
  → If PASS: proceed to normal Codex review
```

## Thresholds and Tolerances

| Model Size | Default Threshold | Rationale |
|-----------|-------------------|-----------|
| < 500M | 3% (0.03) | Small models have higher variance |
| 500M–3B | 2% (0.02) | Standard tolerance |
| > 3B | 1% (0.01) | Large models should be stable |

**Quantization parameters for reproducibility:**

- `iters=200` (sufficient for convergence on small models)
- `nsamples=128` (enough for stable calibration)
- `seed=42` (fixed for reproducibility)
- `batch_size=8` (consistent memory usage)

## Key Files

| File | Purpose |
|------|---------|
| `auto_round/eval/evaluation.py` | `simple_evaluate_user_model()`, lm_eval wrapper |
| `test/helpers.py` | `evaluate_accuracy()` helper |
| `auto_round/schemes.py` | `PRESET_SCHEMES` registry |
| `auto_round/data_type/` | All data type implementations |
| `auto_round/algorithms/quantization/` | Quantization algorithms |
| `performance_ut.sh` | Existing perf comparison pattern |
| `benchmark_both.py` | A/B comparison infrastructure |

## Failure Modes and Mitigations

| Issue | Mitigation |
|-------|-----------|
| OOM on large models | Use `--low_gpu_mem_usage` or reduce `nsamples` |
| Flaky results (small delta near threshold) | Increase `nsamples`, add second task |
| Model download timeout | Use cached models in CI, set `HF_HOME` |
| lm_eval version mismatch | Pin `lm_eval` version in requirements |
| Scheme not applicable to model | Skip cell, mark as N/A |

## Checklist

- [ ] Changed files identified and mapped to impact scope
- [ ] Test matrix selected (models × schemes × tasks)
- [ ] Baseline quantized and evaluated
- [ ] PR branch quantized and evaluated
- [ ] Results compared with threshold logic
- [ ] Report generated with per-cell verdicts
- [ ] Any REGRESSED cells investigated with root cause hypothesis
- [ ] Report saved to artifacts directory
