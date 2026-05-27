#!/bin/bash
# Deep Research Agent - Quick Start Examples
# ===========================================

# Set your API keys
export TAVILY_API_KEY="tvly-YOUR_KEY_HERE"
export OPENAI_API_KEY="sk-YOUR_OPENAI_KEY"

# ============================================================
# Example 1: Single Pipeline (fastest, most economical)
# ============================================================
python -m deep_research "中国新能源汽车产业的发展趋势与全球竞争格局" \
  --tavily-key "$TAVILY_API_KEY" \
  --openai-key "$OPENAI_API_KEY" \
  --researcher-model minimax-m2.7 \
  --researcher-api-base http://10.239.15.43/v1 \
  --researcher-api-key sk-XZrfiPGmZaGLZFPNUpy6ww \
  --reviewer-model minimax-m2.7 \
  --reviewer-api-base http://10.239.15.43/v1 \
  --reviewer-api-key sk-XZrfiPGmZaGLZFPNUpy6ww \
  --output output/test_single.md \
  -v

# ============================================================
# Example 2: Ensemble Mode (higher quality, 2x cost/time)
# ============================================================
# python -m deep_research "AI对医疗行业的革命性影响" \
#   --ensemble \
#   --tavily-key "$TAVILY_API_KEY" \
#   --openai-key "$OPENAI_API_KEY" \
#   --researcher-model minimax-m2.7 \
#   --researcher-api-base http://10.239.15.43/v1 \
#   --researcher-api-key sk-XZrfiPGmZaGLZFPNUpy6ww \
#   --output output/test_ensemble.md \
#   -v

# ============================================================
# Example 3: All GPT (maximum quality, higher cost)
# ============================================================
# python -m deep_research "量子计算的最新进展及商业化前景" \
#   --tavily-key "$TAVILY_API_KEY" \
#   --openai-key "$OPENAI_API_KEY" \
#   --planner-model gpt-4.1 \
#   --researcher-model gpt-4.1 \
#   --writer-model gpt-4.1 \
#   --output output/test_allgpt.md \
#   -v

# ============================================================
# Example 4: Using config file
# ============================================================
# python -m deep_research "你的研究问题" \
#   --config config_example.json

# ============================================================
# Example 5: Batch evaluation on DRB
# ============================================================
# python -m deep_research.batch_runner \
#   /data/lkk/agent_imp/deep_research_bench/data/tasks.jsonl \
#   --config config_example.json \
#   --output output/drb_results.jsonl \
#   --concurrency 2 \
#   -v
