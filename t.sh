cat > plan.md << 'EOF'
# 量化 Qwen/Qwen3.5-35B-A3B (RTN, NVFP4)

## Goal
量化模型并评估精度。如果 auto-round 代码有 bug，直接修复源码。

## Steps
1. 运行 auto_round 量化
2. 如果报错，分析是参数问题还是代码 bug
3. 如果是代码 bug → edit_file 修复 auto-round 源码 → 重试
4. 用 lm_eval 评估 mmlu, piqa

## Constraints
- auto-round 源码路径: /data/lkk/agent_imp/auto-round
- 你有权限修改 auto-round 的 Python 源码
- 修复 bug 后要确认量化能跑通
EOF
humanize-loop run plan.md -i minimax-m2.7:high -r minimax-m2.7:medium \
  --api-base http://10.239.15.43/v1 --api-key xxxxxx \
  --skills .claude/skills/ \
  --ac "量化成功完成" --ac "lm_eval评估出精度数据" \
  --max 10 -vv
