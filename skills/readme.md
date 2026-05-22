# Claude Skills for AutoRound

This directory contains Claude Code skills maintained for the `auto-round`
repository. These skills capture repeatable workflows for common contributor
tasks such as adding quantization data types, export formats, VLM model support,
inference backends, pull request review, and automated quality assurance.

## Directory Structure

Each skill lives in its own directory under `.claude/skills/`. A skill may
include:

- `SKILL.md`: the main workflow and operating instructions
- `references/`: focused reference material used by the skill

## Available Skills

### Code Scaffolding Skills

- `add-quantization-datatype`: guides integration of a new quantization data
  type (e.g., INT, FP8, MXFP, NVFP) into the `auto_round/data_type/` registry
- `add-export-format`: covers addition of a new model export format (e.g.,
  auto_round, auto_gptq, auto_awq, gguf, llm_compressor)
- `add-vlm-model`: walks through adding support for a new Vision-Language Model,
  including template, calibration dataset, and block handler registration
- `add-inference-backend`: guides integration of a new hardware inference backend
  (e.g., CUDA, HPU, Triton)
- `adapt-new-llm`: guides adaptation for new LLM architectures that don't work
  out-of-the-box (block detection, MoE, custom forwards)
- `adapt-new-diffusion-model`: guides adaptation for new diffusion model
  architectures (DiT, UNet, hybrid AR+DiT)

### Quality Assurance & Automation Skills

- `auto-round-accuracy-guardian`: detects accuracy regression in PRs by
  analyzing change impact, selecting test matrices, and running lm_eval
  comparisons between baseline and PR branches
- `auto-round-benchmark-orchestrator`: runs multi-dimensional automated
  benchmarks across models, schemes, formats, and backends with A/B comparison
- `auto-round-recipe-advisor`: recommends optimal quantization recipes given
  model, hardware, and quality/performance requirements
- `auto-round-backend-profiler`: profiles and compares inference backends for
  quantized models, identifies bottlenecks, recommends optimal backend

### Review Skills

- `review-pr`: provides a structured workflow for reviewing pull requests,
  including Chinese translation verification

## Humanize RLCR Integration

The QA/automation skills are designed to work together in a Humanize RLCR loop:

```
Recipe Advisor (Phase 0) → Benchmark Gate (Phase 1) → Profiler Gate (Phase 2)
    → RLCR Loop [with Accuracy Guardian as stop-hook gate] → Final Report
```

## Maintenance Guidelines

- Keep skill names short and task-oriented.
- Prefer repository-local paths, commands, and examples.
- Avoid hardcoding fast-changing support matrices unless the skill is actively
  maintained alongside those changes.
- Treat skills as contributor tooling: optimize for clarity, actionability, and
  low maintenance overhead.
- QA skills should reference `auto_round/schemes.py` PRESET_SCHEMES rather than
  hardcoding scheme lists.
