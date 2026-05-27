#!/bin/bash
# =============================================================
# 测试脚本：GPT-5.2 + minimax-m2.7 混合模式 (Agent v0.3)
# =============================================================
# 模型分配策略 (Agent Mode):
#   Orchestrator (主编排): GPT-5.2   (需要强推理来驱动tool-calling + plan_research)
#   Reviewer (审查):      minimax-m2.7 (审查不需最高推理)
#   Rewriter (增强):      GPT-5.2   (证据恢复需要强理解力)
#
# API:
#   minimax-m2.7 → http://10.239.15.43/v1 (来自 t.sh)
#   GPT-5.2      → https://api.openai.com/v1 (OpenAI 官方)
#
# P0+P1 Features:
#   - Retry with exponential backoff (5 retries)
#   - Pipeline timeout (600s)
#   - Parallel search via multi_search tool
#   - plan_research tool for structured TOC
#   - Multi-perspective enforcement (6 perspectives)
# =============================================================

set -e

cd /data/lkk/agent_imp

# ---- minimax 配置 (来自 t.sh) ----
MINIMAX_API_BASE="http://xxx/v1"
MINIMAX_API_KEY="sk-xxxxx"
MINIMAX_MODEL="minimax-m2.7"

# ---- OpenAI 配置 ----
OPENAI_API_KEY="${OPENAI_API_KEY:-FILL_YOUR_OPENAI_KEY_HERE}"
GPT_MODEL="gpt-5.2"

# ---- Tavily 搜索配置 ----
TAVILY_KEY="${TAVILY_API_KEY:-tvly-dev-Jxxx}"

# ---- 输出目录 ----
mkdir -p output

# ---- 运行单条任务 (DRB 第1条: 中国9阶层收入) ----
echo "============================================================"
echo " Deep Research Agent v0.3 - 混合模式 (GPT-5.2 + minimax)"
echo " P0: retry(5x) + timeout(600s) + parallel search"
echo " P1: plan_research + multi-perspective + middleware"
echo " Orchestrator: $GPT_MODEL (OpenAI)"
echo " Reviewer:     $MINIMAX_MODEL (本地)"
echo " Rewriter:     $GPT_MODEL (OpenAI)"
echo " Search budget: 20 queries"
echo " Query: 中国9阶层实际收入和财务状况..."
echo "============================================================"

python -m deep_research \
  "收集整理目前中国9阶层实际收入和财务状况，特别研究得出中国的中产有哪些特点，实际中产人数，财力等等" \
  --mode agent \
  --tavily-key "$TAVILY_KEY" \
  --orchestrator-model "$GPT_MODEL" \
  --orchestrator-api-key "$OPENAI_API_KEY" \
  --reviewer-model "$MINIMAX_MODEL" \
  --reviewer-api-base "$MINIMAX_API_BASE" \
  --reviewer-api-key "$MINIMAX_API_KEY" \
  --rewriter-model "$GPT_MODEL" \
  --rewriter-api-key "$OPENAI_API_KEY" \
  --search-budget 20 \
  --max-iterations 30 \
  --max-revisions 2 \
  --timeout 600 \
  --retry-max 5 \
  --output output/test_agent_mixed_v03.md \
  --format markdown \
  -v

echo ""
echo "============================================================"
echo "完成! 报告: output/test_agent_mixed_v03.md"
echo "============================================================"
