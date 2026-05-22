# Humanize Loop — 多 Agent RLCR 循环控制器

> Humanize 的完整 Python 实现，支持 34+ LLM Provider，3,398 行代码覆盖原版 45,378 行的全部 24 项功能。

## 概述

`humanize-loop` 是 [Humanize](https://github.com/humanize-ai/humanize) RLCR (Review-Loop-Correct-Repeat) 循环的跨 provider 实现。基于 [nanobot](https://github.com/nanobot-ai/nanobot) 的 Agent 基础设施构建，Implementer 拥有完整工具链（能真正执行命令、读写文件），不再局限于 Claude + Codex。

## 核心架构

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          humanize-loop CLI                                │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │              RLCRController (核心编排器)                             │  │
│  │                                                                    │  │
│  │  ┌─── 质量保障 ───────────────────────────────────────────┐       │  │
│  │  │ BitLesson · GoalTracker · DriftDetector                │       │  │
│  │  │ RoundContract · PlanMonitor                            │       │  │
│  │  └────────────────────────────────────────────────────────┘       │  │
│  │                                                                    │  │
│  │  ┌─── 高级功能 ───────────────────────────────────────────┐       │  │
│  │  │ FinalizePhase · MethodologyAnalysis · OpenQuestions     │       │  │
│  │  │ AgentTeams (多Agent并行) · CommitManager               │       │  │
│  │  └────────────────────────────────────────────────────────┘       │  │
│  └──────────────┬────────────────────────────────┬───────────────────┘  │
│                 │                                │                       │
│  ┌──────────────▼──────────────┐     ┌───────────▼───────────────────┐  │
│  │     Implementer (Agent)      │     │       Reviewer (Chat)         │  │
│  │                              │     │                               │  │
│  │  nanobot AgentRunner         │     │  provider_chat()              │  │
│  │  + ToolRegistry (8 tools)    │     │  评审 + AC_DONE/LESSON 标记   │  │
│  │  + ContextBuilder            │     │  输出: COMPLETE/STOP/反馈     │  │
│  │  + Progressive Skills        │     │                               │  │
│  │                              │     │                               │  │
│  │  或 AgentTeams (并行):       │     │                               │  │
│  │  ┌────┐ ┌────┐ ┌────┐      │     │                               │  │
│  │  │Sub1│ │Sub2│ │Sub3│      │     │                               │  │
│  │  └────┘ └────┘ └────┘      │     │                               │  │
│  └──────────────────────────────┘     └───────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
```

### Stop-Hook 机制（与 Humanize 一致）

与 Humanize 的 `loop-codex-stop-hook.sh` 等价实现。利用 nanobot `injection_callback`：

```
Agent 自由执行 → 尝试退出 → Stop-Hook 检查 → 未满足条件则注入反馈继续
```

| 检查项 | 触发条件 | 注入反馈 |
|--------|---------|----------|
| 执行检测 | Agent 未调用 exec/edit_file/write_file | "你必须实际执行命令" |
| 上限保护 | 已阻止 2 次 | 放行（防死循环） |

这确保 Agent 不会只输出计划/文档就停止——必须真正执行。

## 功能全景

### 质量保障（5 项）

| 机制 | 说明 | CLI 开关 |
|------|------|----------|
| **BitLesson** | 每轮提取经验教训，注入后续轮次防止重复犯错 | `--no-bitlesson` |
| **GoalTracker** | 显式跟踪 Acceptance Criteria 完成状态 | 始终启用 |
| **DriftDetector** | 连续 N 轮无进展 → 触发恢复或自动 STOP | `--no-drift` |
| **RoundContract** | 执行后通过 stop-hook 验证：做了什么/改了哪些文件/如何验证 | `--no-contract` |
| **PlanMonitor** | SHA256 监控 plan 文件，外部修改时阻塞确认 | 始终启用 |

### 高级功能（5 项）

| 功能 | 说明 | CLI 开关 |
|------|------|----------|
| **FinalizePhase** | COMPLETE 后执行代码质量审查 + 简化建议 | `--no-finalize` |
| **MethodologyAnalysis** | 循环结束后的效率分析（浪费轮次、根因、评分） | `--no-methodology` |
| **OpenQuestions** | 遇到歧义自动暂停，交互式询问用户 | 始终启用 |
| **AgentTeams** | 多 sub-agent 并行执行独立子任务 | `--team` |
| **CommitManager** | 每轮自动 commit + push + 注入 git history | `--no-commit` |

### 运维特性（3 项）

| 特性 | 说明 |
|------|------|
| **State Locking** | fcntl 文件锁 + 原子写（tmp → rename） |
| **Corruption Detection** | State 文件 SHA256 校验，损坏时告警 |
| **Cancel/Resume** | `humanize-loop cancel` 安全取消 |

## Skills 加载机制

两种模式：

| 模式 | 加载方式 | Token 消耗 |
|------|---------|-----------|
| **Agent 模式**（默认） | 渐进式：系统提示只含摘要，Agent 用 `read_file` 按需加载 | 低 |
| **Chat 模式**（`--no-agent`） | 全量注入：所有 skill 内容塞入 prompt | 高 |

Agent 模式下的加载流程：
```
System Prompt:
  ├── always=true 的 skills → 全文注入
  ├── 其他 skills → 名称 + 描述（列表）
  └── "Use read_file to load skill details when needed"

Runtime:
  └── Agent 决定: read_file("skills/recipe-advisor/SKILL.md")
      → 仅在需要时加载，省 token
```

## 部署指南（新环境）

### 前置要求

| 依赖 | 版本 | 说明 |
|------|------|------|
| Python | ≥ 3.11 | 使用 asyncio + dataclass 特性 |
| pip | 最新 | 用于安装依赖 |
| git | 任意 | CommitManager 需要（可选） |
| CUDA/GPU | 可选 | 如果 agent 要跑量化等 GPU 任务 |

### Step 1: 安装 nanobot

```bash
# 方式 A: 从 PyPI
pip install nanobot-ai>=0.2.0

# 方式 B: 从源码安装（如需最新功能）
git clone https://github.com/nanobot-ai/nanobot.git
cd nanobot && pip install -e .
```

nanobot 会自动安装所有依赖（openai, anthropic, httpx, typer, rich 等）。

### Step 2: 安装 humanize-loop

```bash
git clone <your-repo-url>/humanize-loop.git
cd humanize-loop
pip install -e .

# 验证安装
humanize-loop --help
humanize-loop providers
```

### Step 3: 配置 LLM Provider

humanize-loop 通过 `--api-base` + `--api-key` 连接任何 OpenAI 兼容 API：

```bash
# 本地 vLLM / SGLang
--api-base http://localhost:8000/v1 --api-key not-needed

# 远程 API（如公司内网）
--api-base http://10.239.15.43/v1 --api-key sk-XZrfiPGmZaGLZFPNUpy6ww

# OpenAI 官方
--api-base https://api.openai.com/v1 --api-key sk-proj-xxxx

# Anthropic (通过模型名自动路由)
-i claude-sonnet-4.6:high  # 自动使用 ANTHROPIC_API_KEY 环境变量
```

**Provider 路由规则**（nanobot_bridge.py 自动识别）：

| 模型名匹配 | 路由到 Provider | 需要 |
|------------|----------------|------|
| `gpt-*`, `o*` | OpenAI / Codex | `--api-key` 或 `OPENAI_API_KEY` |
| `claude-*`, `sonnet*`, `opus*` | Anthropic | `ANTHROPIC_API_KEY` |
| `copilot/*` | GitHub Copilot | GitHub 登录 |
| 其他任意名称 | OpenAI-Compatible | `--api-base` + `--api-key` |

**无 nanobot 也能用**：如果只有 `openai` 包，humanize-loop 自动使用 FallbackProvider（轻量 OpenAI-compat 客户端），功能完整但不支持 Agent Teams 里的 nanobot 特有功能。

### Step 4: 准备 Skills 目录

Skills 是 humanize-loop 的"知识库"，让 LLM 知道"怎么做"。

**目录结构**：
```
your-project/
├── .claude/skills/          ← 默认 skills 路径
│   ├── my-skill-1/
│   │   ├── SKILL.md         ← 必需：技能描述文件
│   │   └── references/      ← 可选：参考文件
│   │       ├── example.py
│   │       └── schema.json
│   ├── my-skill-2/
│   │   └── SKILL.md
│   └── readme.md            ← 可选：skills 目录说明
```

**SKILL.md 格式**（YAML frontmatter + Markdown body）：
```markdown
---
name: my-skill-name
description: "一句话描述这个 skill 做什么"
always: false          # true = 始终注入 system prompt; false = 按需加载
---

# Skill Title

## Overview
详细描述这个 skill 的用途和能力...

## When to Use
- 场景 1
- 场景 2

## Inputs / Outputs
...

## Examples
...
```

**关键字段说明**：

| 字段 | 必需 | 说明 |
|------|------|------|
| `name` | ✅ | Skill 唯一标识符（kebab-case） |
| `description` | ✅ | 用于 Agent 决策是否加载（出现在系统提示摘要中） |
| `always` | ❌ | 默认 `false`。设为 `true` 则全文注入每次对话 |

**Skill 读取流程**：

```
humanize-loop 启动
    │
    ├── 扫描 --skills 目录下所有 */SKILL.md
    │
    ├── Agent 模式（默认）:
    │   ├── always=true 的 skill → 全文注入到 system prompt
    │   ├── 其他 skill → 只注入 name + description（列表摘要）
    │   └── Agent 运行时 → 通过 read_file 工具按需加载完整内容
    │
    └── Chat 模式 (--no-agent):
        └── 所有 skill 全文注入到 system prompt（消耗 token 多）
```

**自定义 skills 路径**：
```bash
# 默认读取项目下 .claude/skills/
humanize-loop run plan.md -i model:high ...

# 手动指定其他路径
humanize-loop run plan.md --skills /path/to/my/skills/ ...

# 可以指向共享 skills 目录
humanize-loop run plan.md --skills /shared/team-skills/ ...
```

### Step 5: 验证完整性

```bash
# 1. 确认 CLI 可用
humanize-loop --help

# 2. 确认 API 连通性
curl -s http://your-api-base/v1/models \
  -H "Authorization: Bearer your-api-key" | python -m json.tool

# 3. 确认 skills 可被发现
ls your-project/.claude/skills/*/SKILL.md

# 4. （可选）运行 humanize-loop 内置测试
cd humanize-loop && pip install -e ".[dev]" && pytest tests/ -q
```

### 完整安装命令（一键脚本）

```bash
#!/bin/bash
# 一键部署 humanize-loop

# 1. 安装 nanobot + humanize-loop
pip install nanobot-ai>=0.2.0
git clone <repo>/humanize-loop.git && cd humanize-loop
pip install -e .

# 2. 验证
humanize-loop --help && echo "✅ 安装成功"

# 3. 首次运行测试
cat > /tmp/test-plan.md << 'EOF'
# Test: 验证安装是否正常
Echo hello world
EOF

humanize-loop run /tmp/test-plan.md \
  -i your-model:high \
  -r your-model:medium \
  --api-base http://your-api/v1 \
  --api-key your-key \
  --no-commit --no-finalize --no-methodology \
  --max 1 -v
```

### 环境变量（可选）

可以通过环境变量避免命令行传参：

```bash
export HUMANIZE_API_BASE="http://10.239.15.43/v1"
export HUMANIZE_API_KEY="sk-XZrfiPGmZaGLZFPNUpy6ww"
export HUMANIZE_MODEL="GLM-4.5-Air-FP8"
export OPENAI_API_KEY="sk-..."         # OpenAI 官方
export ANTHROPIC_API_KEY="sk-ant-..."  # Anthropic Claude
```

---

## 运行时可观测性

### 统一日志架构

humanize-loop 将**所有**运行信息（包括 nanobot agent 的工具调用）统一到一个 session 目录：

```
.humanize/rlcr/<timestamp>/
├── session.log              ← 统一运行日志（时间戳 + 所有事件）
├── agent-messages.jsonl     ← nanobot Agent 完整对话（每轮追加）
├── state.md                 ← 循环状态
├── round-1-summary.md       ← 每轮 Implementer 最终输出
├── round-1-review.md        ← 每轮 Reviewer 评审
├── round-1-contract.md      ← 每轮 Round Contract
├── lessons.md               ← BitLesson 积累的经验
└── methodology-report.md    ← 循环结束后的效率分析
```

**nanobot 的日志不会分散存储**。我们通过自定义 `LoggingHook` 拦截 nanobot AgentRunner 的每次工具调用，统一写入 `session.log`；同时将 nanobot 返回的完整 messages 数组保存为 `agent-messages.jsonl`。

**日志来源对照**：

| 事件 | session.log 中记录 | agent-messages.jsonl |
|------|-------------------|---------------------|
| 模型请求/响应 | ✅ (时间 + 摘要) | ✅ (完整内容) |
| 工具调用 (read_file, exec 等) | ✅ (名称 + 参数 + 结果预览) | ✅ (完整参数和返回) |
| Reviewer 评审 | ✅ (时间 + 内容) | — |
| 质量事件 (lesson, drift, AC) | ✅ | — |
| Git commit | ✅ | — |

### 实时查看日志

**实时 tail 日志**：
```bash
# 方法 1: 使用内置命令（自动找到最新 session）
humanize-loop logs -f

# 方法 2: 手动 tail
tail -f .humanize/rlcr/*/session.log
```

**查看历史日志**：
```bash
# 最近 50 行
humanize-loop logs

# 最近 200 行
humanize-loop logs -n 200

# 指定项目目录
humanize-loop logs -C /data/lkk/agent_imp/auto-round
```

### Verbosity 级别

| 级别 | CLI 参数 | 控制台输出 | 日志文件 |
|------|---------|-----------|---------|
| 0 (quiet) | 无 | 仅 Round 开始/结束 | 完整记录 |
| 1 (normal) | `-v` | + 工具调用 + 响应预览 + 质量事件 | 完整记录 |
| 2 (debug) | `-vv` 或 `--debug` | + 完整模型响应 + 完整 prompt | 完整记录 |

```bash
# 安静模式（只看结果）
humanize-loop run plan.md -i model:high -r model:medium ...

# 正常详细（推荐，能看到工具调用）
humanize-loop run plan.md -i model:high -r model:medium ... -v

# 调试模式（看完整对话）
humanize-loop run plan.md -i model:high -r model:medium ... -vv
```

### session.log 日志内容示例

```
17:03:01 [INFO] === Session started ===
17:03:01 [INFO] Plan: plan-nvfp4-qwen35.md
17:03:01 [INFO] Implementer: minimax-m2.7 (effort=high)
17:03:02 [INFO] ━━━ Round 1/10 ━━━
17:03:02 [DEBUG] [implementer] → minimax-m2.7: # Task: 量化 Qwen/Qwen3.5-35B-A3B...
17:03:15 [INFO] [implementer] ← (13.2s, 2847 chars)
17:03:15 [INFO]   🔧 read_file(skills/recipe-advisor/SKILL.md)
17:03:15 [INFO]   ✓ read_file → ---\nname: auto-round-recipe-advisor...
17:03:16 [INFO]   🔧 exec(python -m auto_round --model Qwen/Qwen3.5-35B-A3B ...)
17:03:45 [INFO]   ✓ exec → Loading model... Quantizing layer 1/32...
17:03:46 [INFO]   📋 Contract R1: Will run NVFP4 quantization and eval...
17:03:46 [DEBUG] [reviewer] → minimax-m2.7: Review the following implementation...
17:03:52 [INFO] [reviewer] ← (5.8s, 523 chars)
17:03:52 [INFO]   📝 LESSON: Use --group_size 64 for MoE models to avoid OOM
17:03:52 [INFO]   Round 1 → continue (50.1s, tools=[read_file, exec])
17:03:53 [INFO]   📦 a3f7c21: round-1
17:03:53 [INFO] ━━━ Round 2/10 ━━━
...
17:05:30 [INFO] === Session ended: complete (rounds=3) ===
```

### 查看每轮详细内容

```bash
# 查看某一轮的 Implementer 完整输出
cat .humanize/rlcr/*/round-1-summary.md

# 查看某一轮的 Reviewer 完整评审
cat .humanize/rlcr/*/round-1-review.md

# 查看所有轮次摘要
for f in .humanize/rlcr/*/round-*-summary.md; do
  echo "=== $(basename $f) ==="; head -5 "$f"; echo
done
```

---

## 快速使用

### 基本用法

```bash
humanize-loop run plan.md \
  -i GLM-4.5-Air-FP8:high \
  -r GLM-4.5-Air-FP8:medium \
  --api-base http://10.239.15.43/v1 \
  --api-key sk-XZrfiPGmZaGLZFPNUpy6ww \
  --skills .claude/skills/ \
  --max 8 -v
```

### 完整示例：Qwen3.5-35B-A3B NVFP4 量化

```bash
cd /data/lkk/agent_imp/auto-round

# 1. 创建 plan 文件
cat > plan-qwen35-nvfp4.md << 'EOF'
# Task: Qwen/Qwen3.5-35B-A3B NVFP4 Quantization

## Goal
使用 auto-round 对 Qwen/Qwen3.5-35B-A3B 进行 NVFP4 量化并评估精度。

## Steps
1. 运行 NVFP4 量化（format=fake, quant_type=nvfp4）
2. 使用 lm_eval 评估 lambada_openai 精度
3. 确认精度不低于 baseline 的 99%
4. 保存量化模型到 ./output/Qwen3.5-35B-A3B-nvfp4/

## Constraints
- GPU: 8x RTX 6000D (85GB each)
- 使用 auto_round CLI 或 Python API
- 评估使用 lm_eval (lambada_openai, 5-shot)
EOF

# 2. 运行 humanize-loop
humanize-loop run plan-qwen35-nvfp4.md \
  -i GLM-4.5-Air-FP8:high \
  -r GLM-4.5-Air-FP8:medium \
  --api-base http://10.239.15.43/v1 \
  --api-key sk-XZrfiPGmZaGLZFPNUpy6ww \
  --skills .claude/skills/ \
  --ac "Quantization completes without OOM or errors" \
  --ac "lambada_openai accuracy >= 0.60" \
  --ac "Output model saved to ./output/Qwen3.5-35B-A3B-nvfp4/" \
  --team --team-concurrent 2 \
  --drift-threshold 4 \
  --max 8 -v
```

**执行过程说明：**
1. Implementer 会自动加载 `auto-round-recipe-advisor` skill 确定参数
2. 执行 `python -m auto_round --model Qwen/Qwen3.5-35B-A3B --format fake --quant_type nvfp4 ...`
3. 执行 `lm_eval --model hf --model_args ... --tasks lambada_openai --num_fewshot 5`
4. Reviewer 对照 AC 列表判断是否 COMPLETE
5. 如有问题（如 OOM），Implementer 根据反馈调整（如加 `--group_size 64`）

### 管理命令

```bash
humanize-loop status -C /data/lkk/agent_imp/auto-round    # 查看活跃循环
humanize-loop cancel -C /data/lkk/agent_imp/auto-round    # 取消循环
humanize-loop providers                                     # 列出可用 provider
```

## 执行流程

```
Plan → 初始化质量机制 → 循环开始
                          │
                          ▼
  ┌─────── Round N ──────────────────────────────────────┐
  │                                                      │
  │  1. PlanMonitor: 检查 plan 完整性                   │
  │  2. DriftDetector: 检查是否停滞                     │
  │  3. RoundContract: 要求声明本轮承诺                 │
  │  4. Implementer: 执行（单 agent 或 team 并行）      │
  │  5. OpenQuestions: 检查是否有歧义需人类确认         │
  │  6. Reviewer: 评审 + 标记 AC_DONE / LESSON          │
  │  7. GoalTracker: 更新 AC 状态                       │
  │  8. BitLesson: 存储本轮教训                         │
  │  9. DriftDetector: 评估本轮是否有进展               │
  │  10. CommitManager: 自动 commit                     │
  │                                                      │
  │  Verdict: COMPLETE → Finalize + Methodology          │
  │           STOP → Methodology                         │
  │           continue → next round                      │
  └──────────────────────────────────────────────────────┘
```

## Agent Teams 详解

当启用 `--team` 时，第一轮使用多 agent 并行执行：

```
Plan → TaskSplitter (LLM 拆分)
         │
         ▼
    ┌─────────────────────────────────┐
    │  SubTask 1     SubTask 2        │
    │  (files: a.py) (files: b.py)    │  ← 文件所有权隔离
    │       │              │          │
    │  ┌────▼────┐  ┌─────▼─────┐    │
    │  │ Agent 1  │  │  Agent 2   │    │  ← asyncio 并发
    │  │ (tools)  │  │  (tools)   │    │
    │  └────┬────┘  └─────┬─────┘    │
    │       ▼              ▼          │
    │  result 1       result 2        │
    └─────────────────────────────────┘
         │
         ▼
    TeamCoordinator: 聚合结果 + 冲突检测
```

**安全保障：**
- 每个 sub-agent 有独立的 ToolRegistry（文件状态隔离）
- 文件所有权验证（不允许修改非分配文件）
- 冲突自动检测（多 agent 修改同一文件时报警）
- 依赖拓扑排序（有依赖的任务自动排队）

## nanobot 基础设施复用

| humanize-loop 需要的 | nanobot 提供的 |
|---|---|
| LLM 调用 | `LLMProvider` ABC + 34 个 provider |
| 工具执行 | `ToolRegistry` + `ToolLoader` (8 tools) |
| Agent 循环 | `AgentRunner` (tool-use loop with retry) |
| Skill 发现 | `SkillsLoader` (workspace + builtin) |
| Context 构建 | `ContextBuilder` (progressive loading) |
| Hook 系统 | `AgentHook` (before/after iteration) |
| Context 管理 | `AutoCompact` + `Memory` + `Dream` |

## 文件结构

```
humanize-loop/
├── pyproject.toml
├── README.md
├── humanize_loop/
│   ├── __init__.py
│   ├── controller.py       # 800 行 — RLCR 编排器（全功能集成）
│   ├── quality.py          # 536 行 — BitLesson + GoalTracker + DriftDetector + RoundContract + PlanMonitor
│   ├── agent_teams.py      # 569 行 — TaskSplitter + TeamManager + TeamCoordinator
│   ├── advanced.py         # 411 行 — FinalizePhase + MethodologyAnalysis + OpenQuestions
│   ├── git_ops.py          # 197 行 — CommitManager (commit/push/history)
│   ├── state.py            # 179 行 — 状态管理（文件锁 + 校验和 + cancel）
│   ├── cli.py              # 332 行 — CLI (typer + rich, 15+ flags)
│   ├── skill_inject.py     #  81 行 — Chat 模式 skill 注入
│   ├── adapters/
│   │   └── nanobot_bridge.py  # 147 行 — Provider 路由 + fallback
│   └── hooks/
│       └── rlcr_hook.py    # 141 行 — nanobot AgentHook
└── tests/
    ├── test_controller.py     # 13 tests
    ├── test_quality.py        # 20 tests
    ├── test_advanced.py       # 36 tests
    └── test_agent_teams.py    # 16 tests
                               # Total: 85 tests ✅
```

## 与 Humanize 原版全面对比

### 核心循环

| # | 功能 | Humanize (Bash, 45K 行) | humanize-loop (Python, 3.4K 行) | 状态 |
|---|------|------------------------|-------------------------------|------|
| 1 | RLCR 循环编排 | `loop-codex-stop-hook.sh` (2221行) | `controller.py` (800行) | ✅ |
| 2 | 状态持久化 | `.humanize/rlcr/<ts>/state.md` | `state.py` (格式兼容) | ✅ |
| 3 | Round summary | `round-N-summary.md` | `state.save_round()` | ✅ |
| 4 | Review 记录 | `round-N-review-result.md` | `state.save_round()` | ✅ |

### 质量保障

| # | 功能 | Humanize | humanize-loop | 状态 |
|---|------|----------|---------------|------|
| 5 | BitLesson 经验积累 | `bitlesson-validate-delta.sh` | `quality.py: BitLesson` | ✅ |
| 6 | Goal Tracker 目标追踪 | `goal-tracker.md` + AC 矩阵 | `quality.py: GoalTracker` | ✅ |
| 7 | Drift Detection 漂移检测 | `drift_status` 状态机 | `quality.py: DriftDetector` | ✅ |
| 8 | Round Contract 每轮承诺 | `round-N-contract.md` (强制) | `quality.py: RoundContract` | ✅ |
| 9 | Full Alignment Review | 每 N 轮全面目标对齐审查 | `full_review_round` 配置 | ✅ |

### 执行能力

| # | 功能 | Humanize | humanize-loop | 状态 |
|---|------|----------|---------------|------|
| 10 | Provider 支持 | 2 个 (Claude + Codex) | **34+** (任何 LLM) | ✅ 远超 |
| 11 | 工具执行 | 依赖 Claude/Codex 内置 | AgentRunner + 8 工具 | ✅ 远超 |
| 12 | Skills 加载 | 全量注入 | 渐进式 (按需 read_file) | ✅ 更优 |

### 高级功能

| # | 功能 | Humanize | humanize-loop | 状态 |
|---|------|----------|---------------|------|
| 13 | Finalize Phase | `codex review` + code-simplifier | `advanced.py: FinalizePhase` | ✅ |
| 14 | Methodology Analysis | Opus 分析 + 匿名化报告 | `advanced.py: MethodologyAnalysis` | ✅ |
| 15 | Agent Teams (多Agent) | Task tool + team_name 分派 | `agent_teams.py: TeamCoordinator` | ✅ |
| 16 | Open Questions | `AskUserQuestion` 阻塞等人 | `advanced.py: OpenQuestionHandler` | ✅ |
| 17 | Commit 管理 | 强制 commit + git clean 检查 | `git_ops.py: CommitManager` | ✅ |
| 18 | Push Every Round | 每轮推送 git | `--push` flag | ✅ |

### 上下文管理

| # | 功能 | Humanize | humanize-loop | 状态 |
|---|------|----------|---------------|------|
| 19 | Context Window | 靠 Claude Code 内置 | nanobot AutoCompact | ✅ |
| 20 | Memory 跨 session | 无 | nanobot Memory + Dream | ✅ 更优 |
| 21 | Commit History 注入 | `git log --oneline` | `CommitManager.get_commit_history()` | ✅ |

### 运维特性

| # | 功能 | Humanize | humanize-loop | 状态 |
|---|------|----------|---------------|------|
| 22 | 状态健壮性 | 文件锁 + corrupt 检测 | fcntl + SHA256 + atomic write | ✅ |
| 23 | Cancel/Resume | `cancel-rlcr-loop.sh` | `humanize-loop cancel` + `find_active()` | ✅ |
| 24 | Plan 文件变更检测 | checksum 阻塞 | `PlanMonitor` (SHA256) | ✅ |

### 总结

```
功能覆盖: 24/24 (100%)
代码量:   3,398 行 vs 45,378 行 (7.5%, 13.3x 更简洁)
测试:     85 个测试全部通过
Provider: 34+ vs 2 (17x 更多选择)
```

## Python API

```python
import asyncio
from humanize_loop.controller import RLCRConfig, RLCRController
from humanize_loop.adapters.nanobot_bridge import ProviderConfig

config = RLCRConfig(
    plan_file="plan.md",
    skills_dir=".claude/skills/",
    max_iterations=8,
    implementer=ProviderConfig(
        model="GLM-4.5-Air-FP8",
        api_base="http://10.239.15.43/v1",
        api_key="sk-XZrfiPGmZaGLZFPNUpy6ww",
    ),
    reviewer=ProviderConfig(
        model="GLM-4.5-Air-FP8",
        api_base="http://10.239.15.43/v1",
        api_key="sk-XZrfiPGmZaGLZFPNUpy6ww",
    ),
    acceptance_criteria=[
        "Quantization completes without errors",
        "lambada_openai accuracy >= baseline * 0.99",
    ],
    enable_agent_teams=True,
    team_concurrent=3,
)

controller = RLCRController(config)
result = asyncio.run(controller.run())

print(f"Status: {result.status}")  # complete / stopped / timeout
print(f"Rounds: {result.rounds_used}")
print(f"Lessons: {result.lessons}")
```

## CLI 参数参考

```
humanize-loop run <plan> [OPTIONS]

必需:
  plan                   Plan 文件路径
  -i, --implementer      Implementer 模型:推理级别 (如 GLM-4.5-Air-FP8:high)
  -r, --reviewer         Reviewer 模型:推理级别 (如 GLM-4.5-Air-FP8:medium)
  --api-base             API base URL
  --api-key              API key

可选:
  --skills               Skills 目录路径 (.claude/skills/)
  --max                  最大迭代轮次 (默认 10)
  -v, --verbose          详细输出
  -C, --cwd              工作目录

质量控制:
  --ac                   Acceptance Criteria (可重复多次)
  --no-bitlesson         禁用 BitLesson
  --no-contract          禁用 Round Contract
  --no-drift             禁用 Drift Detection
  --drift-threshold      漂移阈值 (默认 3 轮)
  --no-finalize          禁用 Finalize Phase
  --no-methodology       禁用 Methodology Analysis

Agent Teams:
  --team                 启用多 agent 并行
  --team-concurrent      并发 agent 数量 (默认 3)

Git:
  --no-commit            禁用自动 commit
  --push                 每轮自动 push
  --base-branch          base 分支名 (默认 main)

模式:
  --no-agent             Chat 模式 (不使用工具, 仅规划)
```

## License

MIT
