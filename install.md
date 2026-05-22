# Humanize-Loop 从零部署教程

> 完整的从零开始部署指南，适用于新环境、新机器。

---

## 1. 环境要求

| 依赖 | 版本 | 必需 | 说明 |
|------|------|------|------|
| Python | ≥ 3.11 | ✅ | asyncio + dataclass 特性 |
| pip | 最新 | ✅ | 安装依赖 |
| git | 任意 | 可选 | CommitManager 自动提交需要 |
| GPU/CUDA | 按需 | 可选 | agent 跑量化/推理任务时需要 |

---

## 2. 安装 nanobot（Agent 基础设施）

humanize-loop 的 Agent 模式依赖 nanobot 提供 AgentRunner + ToolRegistry。

```bash
# 从 PyPI 安装
pip install nanobot-ai>=0.2.0

# 或从源码安装（需要最新功能时）
git clone https://github.com/nanobot-ai/nanobot.git
cd nanobot && pip install -e .
```

验证：
```bash
python -c "import nanobot; print(nanobot.__version__)"
# 应输出 0.2.0 或更高
```

nanobot 会自动安装所有依赖（openai, anthropic, httpx, typer, rich 等）。

---

## 3. 安装 humanize-loop

```bash
# 克隆代码
cd /data/lkk/agent_imp
git clone <你的仓库地址>/humanize-loop.git
cd humanize-loop

# 开发模式安装（可编辑）
pip install -e .

# 如需运行测试
pip install -e ".[dev]"
```

验证：
```bash
humanize-loop --help
# 应显示完整 CLI 帮助信息

humanize-loop providers
# 显示可用 provider 列表
```

---

## 4. 配置 LLM Provider

humanize-loop 支持任何 OpenAI 兼容 API。通过 `--api-base` + `--api-key` 传入。

### 4.1 测试 API 连通性

```bash
# 替换为你的 API 地址和密钥
API_BASE="http://10.239.15.43/v1"
API_KEY="sk-XZrfiPGmZaGLZFPNUpy6ww"

# 列出可用模型
curl -s ${API_BASE}/models \
  -H "Authorization: Bearer ${API_KEY}" | python -m json.tool
```

### 4.2 支持的 Provider 类型

| 场景 | --api-base | --api-key | 示例 |
|------|-----------|-----------|------|
| 本地 vLLM/SGLang | `http://localhost:8000/v1` | `not-needed` | 本机部署的模型 |
| 公司内网 API | `http://10.239.15.43/v1` | `sk-xxx` | 共享推理服务 |
| OpenAI 官方 | `https://api.openai.com/v1` | `sk-proj-xxx` | GPT-4/5 系列 |
| Anthropic | 不需要 | `ANTHROPIC_API_KEY` 环境变量 | Claude 系列（自动路由） |

### 4.3 Provider 自动路由规则

humanize-loop 根据模型名自动选择 Provider：

| 模型名匹配 | 路由到 | 需要 |
|------------|--------|------|
| `gpt-*`, `o*` | OpenAI | `--api-key` 或 `OPENAI_API_KEY` |
| `claude-*`, `sonnet*`, `opus*` | Anthropic | `ANTHROPIC_API_KEY` 环境变量 |
| `copilot/*` | GitHub Copilot | GitHub 登录 |
| 其他任意名称 | OpenAI-Compatible | `--api-base` + `--api-key` |

### 4.4 环境变量（可选）

```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export HUMANIZE_LOOP_API_BASE="http://10.239.15.43/v1"
export HUMANIZE_LOOP_API_KEY="sk-XZrfiPGmZaGLZFPNUpy6ww"
```

---

## 5. 准备 Skills 目录（知识库）

Skills 是让 Agent 知道"怎么做"的知识文件。没有 skills，Agent 只能靠通用能力。

### 5.1 目录结构

```
your-project/
├── .claude/skills/              ← 默认 skills 路径
│   ├── quantization-guide/
│   │   ├── SKILL.md             ← 必需：技能描述文件
│   │   └── references/          ← 可选：参考代码/配置
│   │       ├── example.py
│   │       └── config.json
│   ├── evaluation-recipes/
│   │   └── SKILL.md
│   └── readme.md                ← 可选：skills 目录说明
```

### 5.2 SKILL.md 格式

每个 skill 是一个目录，包含一个 `SKILL.md` 文件（YAML frontmatter + Markdown）：

```markdown
---
name: quantization-guide
description: "auto-round 量化操作指南：模型加载、参数配置、评估流程"
always: true
---

# Auto-Round 量化指南

## Overview
指导 agent 完成大模型量化任务，包括模型选择、量化配置、评估验证。

## When to Use
- 需要量化新模型时
- 需要评估量化精度时
- 需要选择量化参数时

## 基本用法

```bash
python -m auto_round \
  --model Qwen/Qwen3.5-35B-A3B \
  --bits 4 --group_size 128 \
  --format auto_round \
  --output_dir ./output
```

## 评估

```bash
lm_eval --model hf \
  --model_args pretrained=./output \
  --tasks mmlu,piqa \
  --batch_size 8
```

## 注意事项
- 大模型量化耗时较长（30-60分钟），这是正常的
- 确保 GPU 显存充足
- 评估前确认模型路径正确
```

### 5.3 关键字段说明

| 字段 | 必需 | 说明 |
|------|------|------|
| `name` | ✅ | Skill 唯一标识（kebab-case） |
| `description` | ✅ | Agent 判断是否需要加载此 skill 的依据 |
| `always` | ❌ | `true` = 每次对话都注入全文；`false`（默认）= 按需加载 |

### 5.4 Skills 加载机制

```
Agent 模式（默认）:
  ├── always=true 的 skill → 全文注入到 system prompt
  ├── 其他 skill → 只注入 name + description（列表摘要）
  └── Agent 运行时 → read_file("skills/xxx/SKILL.md") 按需加载

Chat 模式 (--no-agent):
  └── 所有 skill 全文注入到 prompt（消耗更多 token）
```

### 5.5 自定义 skills 路径

```bash
# 默认读取项目下 .claude/skills/
humanize-loop run plan.md ...

# 手动指定
humanize-loop run plan.md --skills /path/to/my/skills/ ...

# 共享团队 skills
humanize-loop run plan.md --skills /shared/team-skills/ ...
```

---

## 6. 编写 Plan 文件（任务描述）

Plan 文件是告诉 Agent "做什么"的任务书。

```bash
cat > plan.md << 'EOF'
# 量化 Qwen/Qwen3.5-35B-A3B

## Goal
使用 auto-round RTN + NVFP4 方案量化 Qwen3.5-35B-A3B，并用 lm_eval 评估精度。

## Steps
1. 确认模型路径（本地缓存或下载）
2. 运行 auto_round 量化（NVFP4 格式）
3. 用 lm_eval 评估 mmlu, piqa 精度

## Constraints
- 使用 NVFP4 格式
- 在本机 GPU 运行
- 评估 batch_size 根据显存自动调整
EOF
```

---

## 7. 运行

### 7.1 基本运行命令

```bash
humanize-loop run plan.md \
  -i minimax-m2.7:high \
  -r minimax-m2.7:medium \
  --api-base http://10.239.15.43/v1 \
  --api-key sk-XZrfiPGmZaGLZFPNUpy6ww \
  --skills .claude/skills/ \
  --ac "获取到mmlu,piqa的精度数据，lm_eval成功评估出来" \
  --max 10 -v
```

### 7.2 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `plan.md` | Plan 文件路径 | （必需） |
| `-i MODEL:EFFORT` | Implementer（执行者）模型 | `gpt-5.5:high` |
| `-r MODEL:EFFORT` | Reviewer（评审者）模型 | `copilot/gpt-4.1:medium` |
| `--api-base` | API 地址 | 无 |
| `--api-key` | API 密钥 | 无 |
| `--skills` | Skills 目录路径 | `.claude/skills/` |
| `--ac` | 验收标准（可重复） | 无 |
| `--max` | 最大 RLCR 循环轮数 | 10 |
| `--exec-timeout` | 进程空闲超时秒数 | 300（5分钟无输出才 kill） |
| `-v` | 显示详细日志 | 关闭 |
| `-vv` / `--debug` | 显示完整模型响应 | 关闭 |
| `--no-commit` | 禁止自动 git commit | 允许 |
| `--no-contract` | 禁止 Round Contract | 启用 |
| `--no-finalize` | 禁止结束总结阶段 | 启用 |
| `--team` | 启用多 Agent 并行执行 | 关闭 |
| `--team-concurrent` | 并行 Agent 数量上限 | 4 |
| `--no-agent` | 使用简单 Chat 模式 | Agent 模式 |

### 7.3 Effort 级别

| 级别 | 含义 | 适用场景 |
|------|------|----------|
| `low` | 快速、简洁 | 简单任务 |
| `medium` | 平衡 | 评审、反馈 |
| `high` | 深度思考 | 复杂实现 |

### 7.4 快速测试（验证部署是否成功）

```bash
cat > /tmp/test-plan.md << 'EOF'
# 测试任务
运行 `echo hello` 和 `nvidia-smi`，报告输出。
EOF

humanize-loop run /tmp/test-plan.md \
  -i minimax-m2.7:high \
  -r minimax-m2.7:medium \
  --api-base http://10.239.15.43/v1 \
  --api-key sk-XZrfiPGmZaGLZFPNUpy6ww \
  --no-commit --no-finalize --no-methodology \
  --max 1 -v
```

---

## 8. 实时监控执行

运行后，打开另一个终端查看实时进度：

### 8.1 使用内置命令

```bash
# 跟踪最新 session 日志
humanize-loop logs -f
```

### 8.2 直接 tail 文件

```bash
# 日志目录
SESSION_DIR=".humanize/rlcr/$(ls -t .humanize/rlcr/ | head -1)"

# 看运行状态（tool 调用、质量事件）
tail -f $SESSION_DIR/session.log

# 看完整 Agent ↔ Model 对话（JSON 格式）
tail -f $SESSION_DIR/agent-live.jsonl
```

### 8.3 日志内容说明

**session.log** 示例：
```
18:00:01 [INFO] ═══ Round 1/10 ═══
18:00:01 [INFO] → implementer (minimax-m2.7)
18:00:05 [INFO]   🔧 exec(command='nvidia-smi')
18:00:06 [INFO]   ✓ exec → RTX 6000D, 85GB...
18:00:08 [INFO]   🔧 exec(command='python -m auto_round ...')
18:00:08 [DEBUG]  [exec] Loading model...
18:00:15 [DEBUG]  [exec] Quantizing layer 1/64...
18:00:22 [DEBUG]  [exec] Quantizing layer 2/64...
...
18:30:00 [INFO]   ✓ exec → Quantization complete. Exit code: 0
18:30:02 [INFO] ← implementer done (1800.1s)
18:30:03 [INFO] → reviewer (minimax-m2.7)
18:30:10 [INFO] ← reviewer: COMPLETE
```

**agent-live.jsonl** — 每行一条 JSON 消息，包含完整对话历史（system/user/assistant/tool_call/tool_result）。

---

## 9. 进程超时机制

humanize-loop 使用**进程空闲超时**（不是固定超时）：

| 行为 | 说明 |
|------|------|
| 进程持续输出 | ✅ 永不 kill（量化打印进度 → 安全） |
| 进程 5 分钟无输出 | ⚠️ 判定卡死 → kill |
| 绝对上限 | 4 小时强制终止（安全兜底） |

这意味着：
- 量化 30 分钟（持续输出进度）→ **不会被杀**
- 模型下载（有进度条）→ **不会被杀**
- 真正卡死的进程 → 5 分钟后自动终止

调整空闲超时：
```bash
# 允许 10 分钟无输出（某些静默操作）
humanize-loop run plan.md --exec-timeout 600 ...
```

---

## 10. 核心执行流程

```
humanize-loop run plan.md
    │
    ├── 1. 加载 Plan + Skills
    ├── 2. 初始化质量保障（GoalTracker, BitLesson, DriftDetector...）
    │
    ├── ═══ Round 1 ═══
    │   ├── Implementer Agent 执行
    │   │   ├── 读取 skills
    │   │   ├── 调用 exec() 执行命令
    │   │   ├── 调用 edit_file() 修改代码
    │   │   └── 输出执行总结
    │   │
    │   ├── Stop-Hook 检查（是否真正执行了命令？）
    │   │   ├── 已执行 → 放行
    │   │   └── 未执行 → 注入反馈要求执行
    │   │
    │   ├── Reviewer 评审
    │   │   ├── COMPLETE → 结束循环 ✓
    │   │   ├── STOP → 强制结束
    │   │   └── 反馈 → 进入下一轮
    │   │
    │   └── 质量更新（BitLesson、GoalTracker、DriftDetector）
    │
    ├── ═══ Round 2 ═══ （如果 Reviewer 给了反馈）
    │   └── ... 基于反馈修正 ...
    │
    └── 结束
        ├── FinalizePhase（可选：总结输出）
        └── MethodologyAnalysis（可选：方法论分析）
```

---

## 11. 输出文件结构

运行完成后，所有产出在 `.humanize/rlcr/<timestamp>/`：

```
.humanize/rlcr/2026-05-21_18-00-00/
├── session.log              ← 完整运行日志
├── agent-live.jsonl         ← 实时 Agent 对话
├── agent-messages.jsonl     ← 完整消息历史（运行后）
├── state.md                 ← 循环状态（轮次、verdict）
├── goal-tracker.md          ← 验收标准完成情况
├── round-0-summary.md       ← 第 1 轮执行总结
├── round-0-review.md        ← 第 1 轮评审结果
├── round-1-summary.md       ← 第 2 轮执行总结（如有）
├── round-1-review.md        ← 第 2 轮评审结果（如有）
└── .state.lock              ← 并发锁
```

---

## 12. 常见问题

### Q: 安装报错 `nanobot-ai` 找不到？
```bash
pip install --upgrade pip
pip install nanobot-ai>=0.2.0 --index-url https://pypi.org/simple/
```

### Q: `humanize-loop` 命令找不到？
```bash
# 确认安装路径在 PATH 中
pip show humanize-loop | grep Location
# 或直接用 python -m
python -m humanize_loop.cli run plan.md ...
```

### Q: API 连接失败？
```bash
# 检查网络
curl -v http://your-api-base/v1/models

# 检查 API key 是否有效
curl http://your-api-base/v1/chat/completions \
  -H "Authorization: Bearer your-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"your-model","messages":[{"role":"user","content":"hi"}]}'
```

### Q: Agent 只输出计划不执行？
这是 Stop-Hook 机制要解决的问题。确保使用最新版本的 humanize-loop，Stop-Hook 会检测到未执行并注入反馈强制执行。

### Q: 长时间运行的命令被 kill？
默认空闲超时 300 秒。如果命令有较长静默阶段（如模型加载），增加超时：
```bash
humanize-loop run plan.md --exec-timeout 600 ...
```
只要命令持续有输出，就不会被 kill。

### Q: 如何查看 Agent 正在做什么？
```bash
# 新终端中
tail -f .humanize/rlcr/$(ls -t .humanize/rlcr/ | head -1)/session.log
```

---

## 13. 一键部署脚本

将以下保存为 `setup.sh` 并执行：

```bash
#!/bin/bash
set -e

echo "=== Step 1: 安装 nanobot ==="
pip install nanobot-ai>=0.2.0

echo "=== Step 2: 安装 humanize-loop ==="
cd /data/lkk/agent_imp/humanize-loop
pip install -e .

echo "=== Step 3: 验证安装 ==="
humanize-loop --help > /dev/null && echo "✅ humanize-loop 安装成功"
python -c "import nanobot" && echo "✅ nanobot 安装成功"

echo "=== Step 4: 运行测试 ==="
cat > /tmp/test-plan.md << 'EOF'
# 测试任务
运行 echo hello 和 pwd 命令，报告结果。
EOF

echo "=== 部署完成！==="
echo ""
echo "运行示例："
echo "  humanize-loop run /tmp/test-plan.md \\"
echo "    -i minimax-m2.7:high -r minimax-m2.7:medium \\"
echo "    --api-base http://10.239.15.43/v1 \\"
echo "    --api-key sk-XZrfiPGmZaGLZFPNUpy6ww \\"
echo "    --no-commit --max 1 -v"
```

---

## 14. 进阶配置

### 多 Agent 并行（Agent Teams）
```bash
humanize-loop run plan.md --team --team-concurrent 4 ...
```

### 禁用特定质量机制
```bash
--no-contract       # 禁用 Round Contract
--no-bitlesson      # 禁用经验教训积累
--no-drift          # 禁用漂移检测
--no-finalize       # 禁用结束总结
--no-methodology    # 禁用方法论分析
```

### 调整漂移检测阈值
```bash
--drift-threshold 5  # 连续 5 轮无进展才触发（默认 3）
```

### 使用 Chat 模式（无 Agent 工具）
```bash
humanize-loop run plan.md --no-agent ...
# Agent 不调用工具，只输出文本建议
```
