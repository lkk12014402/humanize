#!/bin/bash
# =============================================================
# 测试脚本：纯 minimax-m2.7 运行一条 DeepResearch Bench 任务
# =============================================================
# 使用 v0.4 多Agent模式 (Multi-Specialist Architecture)
# 所有角色均使用 minimax-m2.7 (经济模式)
# API: http://10.239.15.43/v1
# 搜索: Tavily (带 retry + parallel search)
# =============================================================

set -e

cd /data/lkk/agent_imp

# ---- 配置 ----
API_BASE="http://xx/v1"
API_KEY=""
MODEL="minimax-m2.7"

# Tavily key: 从环境变量读取，或直接填写在此处
TAVILY_KEY="${TAVILY_API_KEY:-tvly-dev-xxx}"

# ---- 输出目录 ----
mkdir -p output

# ---- 运行单条任务 (DRB 第1条: 中国9阶层收入) ----
echo "============================================================"
echo " Deep Research Agent v0.4 - Multi-Agent Mode (minimax-m2.7)"
echo " Phase 1: Plan → Phase 2: Specialists × N → Phase 3: Synthesize → Phase 4: RLCR"
echo " Query: 中国9阶层实际收入和财务状况..."
echo "============================================================"

python -m deep_research \
  "收集整理目前中国9阶层实际收入和财务状况，特别研究得出中国的中产有哪些特点，实际中产人数，财力等等" \
  --mode agent \
  --tavily-key "$TAVILY_KEY" \
  --api-base "$API_BASE" \
  --api-key "$API_KEY" \
  --model "$MODEL" \
  --search-budget 20 \
  --max-iterations 30 \
  --max-revisions 2 \
  --timeout 3600 \
  --api-timeout 600 \
  --retry-max 5 \
  --rewriter-max-tokens 16384 \
  --output output/test_agent_minimax_v04.md \
  --format markdown \
  -v

echo ""
echo "============================================================"
echo "完成! 报告: output/test_agent_minimax_v04.md"
echo "============================================================"
