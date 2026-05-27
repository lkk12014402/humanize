# Deep Research Agent v0.4.0

**多Agent并行研究架构** — 基于 humanize-loop/nanobot AgentRunner 构建，实现AI-Q级的Specialist并行。

## 版本演进

| 版本 | 架构 | 关键特性 |
|------|------|----------|
| v0.1 | 预编排式管线 | 固定流程: Plan→Research→Write→Review |
| v0.2 | Tool-calling Agent + RLCR | LLM自主决策 + AI-Q nudge验证 |
| v0.3 | Agent + P0鲁棒性 + P1深度 | 并行搜索 + 规划工具 + 6视角强制 + 重试/超时 |
| v0.3.1 | Bugfix + Rewriter增强 | 修复Rewriter截断 + 可配max_tokens + AI-Q安全兜底 |
| v0.3.2 | 中间质量强制 | Brief验证 + 搜索相关性 + 工具名修正 + 覆盖率监控 |
| **v0.4.0** | **多Agent Specialist并行** | **Plan→Specialist×N并行→Synthesize→RLCR** |

## v0.4 新特性: 多Agent Specialist架构

### 核心升级

```
Phase 1: Planning      → Orchestrator: 2-3次search + plan_research → 结构化TOC
Phase 2: Execution     → N个Specialist并行 (各自独立context/tools/budget)
Phase 3: Synthesis     → Orchestrator合成所有Brief → 完整报告
Phase 4: Quality       → RLCR: Review → Rewrite (保留v0.3行为)
```

### Specialist设计

| 视角 | 职责 | 典型搜索策略 |
|------|------|-------------|
| **Evidence** | 查找具体数据、统计数字、权威来源 | 数据报告、官方统计 |
| **Mechanism** | 分析因果关系、底层机制 | 学术论文、专家解释 |
| **Comparison** | 对比分析、基准测试、排名 | 评测报告、对比文章 |
| **Critique** | 局限性、反论点、失败案例 | 批评性文章、争议报道 |
| **Horizon** | 前沿趋势、新兴发展 | 最近6-12月的发展 |

### 关键特性

- **独立Context**: 每个Specialist有独立的AgentRunner（不共享对话历史）
- **独立预算**: 每个Specialist独立search budget (默认8次)
- **并行执行**: asyncio.gather + Semaphore控制并发 (默认max=4)
- **容错**: 单个Specialist失败不影响其他 (已收集的briefs仍可用)
- **自动分配**: 从plan sections自动推导Specialist数量和分工

### 使用方式

```bash
# 默认: 多Agent模式 (推荐)
python -m deep_research --query "量子计算的商业化前景" \
  --api-key $API_KEY --tavily-key $TAVILY_KEY

# 指定并发数
python -m deep_research --query "..." --max-specialists 5

# 禁用多Agent (回退到v0.3单Agent模式)
python -m deep_research --query "..." --no-specialist
```
python -m deep_research "query" --api-key sk-xxx --tavily-key tvly-xxx

# GPT-5.2 等支持128K输出的模型
python -m deep_research "query" --rewriter-max-tokens 128000 ...

# JSON配置
{"models": {"rewriter": {"model": "gpt-5.2", "max_tokens": 128000}}}
```

---

### v0.3.2: 中间内容质量强制 (AI-Q Level)

**目标**: 将中间研究过程的质量检测提升到AI-Q水平。

| 组件 | 类 | 说明 |
|------|------|------|
| **Brief质量验证** | `BriefQualityValidator` | 拒绝: 太短(<200字) / 无证据(无[N]引用/数字/URL) / 重复(>70%相似) |
| **搜索相关性过滤** | `SearchResultFilter` | 过滤短内容 + 相关性评分(🟢🟡🔴) + UGC源警告 |
| **工具名自动修正** | `ToolNameSanitizer` | 修正LLM幻觉工具名(如 "search"→"web_search", "save_brief"→"write_brief") |
| **覆盖率监控** | `CoverageEnforcer` | 迭代里程碑检查: briefs数量 + 视角覆盖率 |
| **Agent Hook** | `ResearchAgentHook` | 自定义nanobot AgentHook: 工具拦截修正 + 迭代日志 |
| **进度检查增强** | `CheckProgressTool` | 强制性覆盖差距警告(如 "⚠️ 4个section无证据") |

**工作流**:
```
Agent 调用 web_search → SearchResultFilter 过滤/评分 → 返回带相关性标记的结果
Agent 调用 save_brief → ToolNameSanitizer → 修正为 write_brief
Agent 调用 write_brief → BriefQualityValidator → 通过/拒绝+反馈
Agent 调用 check_progress → 强制性覆盖警告(迫使Agent继续搜索)
每N次迭代 → CoverageEnforcer 日志警告
```

---

## 架构设计

```
┌─────────────────────────────────────────────────────────────────┐
│                        CLI / Config                              │
│  --timeout 600  --retry-max 5  --search-budget 20               │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│              OrchestratorAgent (orchestrator.py)                  │
│                                                                  │
│  ┌─── TimeoutWrapper (P0: 600s) ─────────────────────────────┐  │
│  │                                                            │  │
│  │  Phase 1: Agent Execution (AgentRunner + Nudge Loop)       │  │
│  │  ┌──────────────────────────────────────────────────────┐  │  │
│  │  │  LLM (Orchestrator) with 6 registered tools:         │  │  │
│  │  │                                                      │  │  │
│  │  │  ┌────────────┐ ┌──────────────┐ ┌───────┐          │  │  │
│  │  │  │ web_search │ │ multi_search │ │ think │          │  │  │
│  │  │  │ (retry+    │ │ (parallel    │ │       │          │  │  │
│  │  │  │  budget)   │ │  2-5 async)  │ │       │          │  │  │
│  │  │  └────────────┘ └──────────────┘ └───────┘          │  │  │
│  │  │                                                      │  │  │
│  │  │  ┌───────────────┐ ┌─────────────┐ ┌────────────┐   │  │  │
│  │  │  │ plan_research │ │ write_brief │ │check_prog. │   │  │  │
│  │  │  │ (TOC+视角)    │ │ (累积证据)  │ │(覆盖度)    │   │  │  │
│  │  │  └───────────────┘ └─────────────┘ └────────────┘   │  │  │
│  │  │                                                      │  │  │
│  │  │  Workflow:                                           │  │  │
│  │  │  think → web_search×2 → plan_research               │  │  │
│  │  │  → multi_search(3 queries) → write_brief            │  │  │
│  │  │  → check_progress → gap-fill → write report         │  │  │
│  │  └──────────────────────────────────────────────────────┘  │  │
│  │                          │                                 │  │
│  │                          ▼                                 │  │
│  │  Nudge Loop (NudgeValidator):                              │  │
│  │  ┌──────────────────────────────────────────────────────┐  │  │
│  │  │ report → validate → OK? → Phase 2                    │  │  │
│  │  │                   → 问题? → 注入针对性nudge → 续写   │  │  │
│  │  │ (最多3次, 无需额外LLM调用)                           │  │  │
│  │  └──────────────────────────────────────────────────────┘  │  │
│  │                          │                                 │  │
│  │                          ▼                                 │  │
│  │  Phase 2: RLCR Quality Loop (retry-wrapped)                │  │
│  │  ┌──────────────────────────────────────────────────────┐  │  │
│  │  │ StructuralValidator → 硬问题? → auto-fail            │  │  │
│  │  │ Reviewer LLM → PASS? → Done                          │  │  │
│  │  │              → FAIL? → Rewriter LLM → Loop           │  │  │
│  │  │ (evidence recovery: cross-check briefs vs report)     │  │  │
│  │  └──────────────────────────────────────────────────────┘  │  │
│  │                                                            │  │
│  └────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## 6视角研究模型

参照 AI-Q 的6-Specialist设计，通过prompt + plan_research工具实现：

| 视角 | 关注点 | 搜索策略示例 |
|------|--------|-------------|
| 📊 Evidence | 具体数据、统计、事实 | "X market size 2024 statistics" |
| ⚙️ Mechanism | 因果解释、原理 | "why does X cause Y mechanism" |
| ⚖️ Comparison | 对比、基准、替代方案 | "X vs Y benchmark comparison" |
| 🔍 Critique | 局限性、风险、反对意见 | "X limitations criticism problems" |
| 🔮 Horizon | 趋势、预测、新兴信号 | "X future outlook 2025 trends" |
| 🧩 Synthesis | 跨维度整合、新见解 | (由Agent综合前5个视角) |

`check_progress` 会显示每个视角的覆盖状态，Agent在写报告前必须确认全部覆盖。

---

## 快速开始

### 安装依赖

```bash
pip install nanobot-ai openai httpx
# humanize-loop 已在 /data/lkk/agent_imp/humanize-loop/
```

### Agent 模式（默认，推荐）

```bash
# 纯 minimax-m2.7 (经济模式)
python -m deep_research \
  "中国新能源汽车产业的发展趋势" \
  --tavily-key tvly-YOUR_KEY \
  --api-base http://10.239.15.43/v1 \
  --api-key sk-YOUR_KEY \
  --model minimax-m2.7 \
  --search-budget 20 \
  --timeout 600 \
  --retry-max 5 \
  -o output/report.md -v

# 混合模式 (GPT-5.2 orchestrator + minimax reviewer)
python -m deep_research \
  "AI对医疗行业的影响" \
  --orchestrator-model gpt-5.2 --orchestrator-api-key sk-OPENAI_KEY \
  --reviewer-model minimax-m2.7 --reviewer-api-base http://10.239.15.43/v1 \
  --rewriter-model gpt-5.2 --rewriter-api-key sk-OPENAI_KEY \
  --tavily-key tvly-YOUR_KEY \
  --search-budget 20 \
  --timeout 600 \
  -o output/report_mixed.md -v
```

### 使用配置文件

```bash
python -m deep_research "研究问题" --config config_example.json
```

### Legacy 模式（向后兼容）

```bash
python -m deep_research "研究问题" --mode legacy \
  --tavily-key tvly-KEY --openai-key sk-KEY
```

---

## CLI 完整参数

```
用法: python -m deep_research [query] [options]

位置参数:
  query                     研究问题/主题

搜索:
  --tavily-key KEY          Tavily API key (或 TAVILY_API_KEY 环境变量)
  --search-depth {basic,advanced}  搜索深度 (default: advanced)
  --max-results N           每次搜索返回结果数 (default: 5)
  --search-budget N         最大搜索总次数 (default: 20)

模型 (共享默认值):
  --openai-key KEY          OpenAI API key
  --api-base URL            默认 API base URL
  --api-key KEY             默认 API key
  --model NAME              所有角色默认模型

角色模型覆盖:
  --orchestrator-model / --orchestrator-api-base / --orchestrator-api-key
  --reviewer-model / --reviewer-api-base / --reviewer-api-key
  --rewriter-model / --rewriter-api-base / --rewriter-api-key

管线:
  --mode {agent,legacy}     运行模式 (default: agent)
  --max-iterations N        Agent最大tool-call轮数 (default: 30)
  --max-revisions N         RLCR最大修订次数 (default: 2)
  --timeout SECONDS         管线超时 (default: 600)
  --retry-max N             API最大重试次数 (default: 5)
  --rewriter-max-tokens N   Rewriter最大输出tokens (default: 65536)

输出:
  --output / -o PATH        输出文件路径
  --output-dir DIR          输出目录 (default: ./output)
  --format {markdown,jsonl} 输出格式
  --verbose / -v            详细日志
```

---

## Agent 模式工作原理

Orchestrator Agent 通过 function calling 自主执行研究：

```
1. think         → 分析问题，识别研究维度
2. web_search×2  → 初步探索，了解landscape
3. plan_research → 创建结构化TOC + 6视角覆盖规划
4. multi_search  → 并行搜索多个独立维度 (2-5x 加速)
5. write_brief   → 保存研究发现 + citations
6. check_progress→ 确认所有section和perspective已覆盖
7. web_search×N  → 针对性补gap
8. 最终输出      → 5000-8000字完整研究报告
```

**关键**: LLM **自己决定**每一步做什么和做几次，不是代码预先规定。

### 质量保障 (五层防护 — v0.3.2)

**Layer 0: 输入质量 (v0.3.2新增)**
- **SearchResultFilter**: 过滤短内容 + 相关性评分 + UGC源标记
- **ToolNameSanitizer**: 自动修正LLM工具名幻觉 (via ResearchAgentHook)

**Layer 1: 中间产出质量 (v0.3.2新增)**
- **BriefQualityValidator**: 拒绝<200字/无证据/重复>70%的brief
- **CoverageEnforcer**: 迭代里程碑检查 + 强制覆盖警告
- **CheckProgressTool增强**: "⚠️ 4/6视角缺失！必须补充"

**Layer 2: Nudge Loop** (in-loop, 无额外LLM cost):
   - 报告太短 / 截断 / 缺Sources → 注入针对性续写指令
   - 最多3次, 模型自动补全

**Layer 3: StructuralValidator** (rule-based):
   - 检测截断、缺Sources节、字数不足 → 自动fail review

**Layer 4: RLCR** (LLM-based):
   - Reviewer评分7维度 → Rewriter基于反馈+原始briefs改写
   - Evidence recovery: 确保不丢失搜索到的关键数据
   - 安全兜底 (AI-Q pattern): rewrite < 90%原文 → 保留原文, 防止截断替换好内容

---

## 模型配置

| 角色 | 功能 | 推荐模型 | 说明 |
|------|------|----------|------|
| Orchestrator | 主Agent (规划+搜索+写作) | GPT-5.2 | 需强推理驱动tool-calling |
| Reviewer | 质量审查 | minimax-m2.7 | 审查不需最高推理 |
| Rewriter | 证据恢复增强 | GPT-5.2 | 需强理解力做evidence recovery |

所有模型通过 `--xxx-model` / `--xxx-api-base` / `--xxx-api-key` 配置，支持任意 OpenAI 兼容 API。

---

## 与 humanize-loop 的集成

| humanize-loop / nanobot 组件 | 在本项目中的用途 |
|---|---|
| `AgentRunner` + `AgentRunSpec` | **核心执行引擎** — 驱动 Orchestrator Agent |
| `ToolRegistry` + `Tool` 基类 | 注册6个研究工具 |
| `ProviderConfig` + `create_provider` | 创建 LLM 提供者 (支持任意 OpenAI API) |
| `provider_chat()` | Reviewer / Rewriter 的 LLM 调用 (wrapped with retry) |
| `AgentHook` → `ResearchAgentHook` | **v0.3.2**: 工具名修正 + 覆盖率监控 |

---

## DRB 评测

```bash
# 批量运行
python -m deep_research.batch_runner \
  /path/to/tasks.jsonl \
  --config config_example.json \
  --output results.jsonl \
  --concurrency 2

# 评测
cd /data/lkk/agent_imp/deep_research_bench
python main.py --input ../deep_research/results.jsonl --model gpt-4.1
```

---

## 项目结构

```
deep_research/
├── __init__.py          # 包入口 (v0.3.0)
├── __main__.py          # python -m 入口
├── cli.py               # CLI 参数解析 + 配置构建
├── config.py            # 配置: ModelsConfig, PipelineConfig, timeout, retry
├── orchestrator.py      # ⭐ Agent 核心: OrchestratorAgent + Nudge + RLCR
├── agent_tools.py       # ⭐ 6个工具: web_search, multi_search, think,
│                        #    plan_research, write_brief, check_progress
├── middleware.py        # ⭐ P0+P1: RetryConfig, TimeoutWrapper,
│                        #    NudgeValidator, StructuralValidator, BudgetTracker
├── prompts/
│   └── __init__.py      # Agent prompt (6视角) + Reviewer + Rewriter + 专家
├── llm.py               # LLM 客户端 (legacy)
├── web_search.py        # Tavily 搜索 (standalone, legacy mode)
├── pipeline.py          # Legacy 模式: 预编排管线
├── planner.py           # Legacy: Scout + Architect
├── researcher.py        # Legacy: 多专家并行
├── writer.py            # Legacy: 报告撰写
├── reviewer.py          # Legacy: 审查
├── rewriter.py          # Legacy: 增强
├── ensemble.py          # Ensemble 模式
├── batch_runner.py      # DRB 批量评测
├── utils/
│   └── __init__.py      # 格式转换
├── config_example.json  # Agent 模式配置示例
├── config_ensemble.json # Ensemble 配置示例
├── test_one.sh          # minimax-m2.7 测试脚本
├── test_one_mixed.sh    # GPT-5.2 + minimax 混合测试
├── COMPARISON.md        # v0.1→v0.2 升级对比
├── COMPARISON_AIQ_vs_OURS.md  # 与 AI-Q 详细对比分析
└── README.md            # 本文件
```

---

## 与 AI-Q 对比

详见 `COMPARISON_AIQ_vs_OURS.md`。

| 维度 | AI-Q | deep_research v0.3 |
|---|---|---|
| 研究深度/上限 | ⭐⭐⭐⭐⭐ (三层6-Specialist) | ⭐⭐⭐⭐ (6视角prompt + plan_research) |
| 部署友好 | ⭐⭐ (NVIDIA全家桶) | ⭐⭐⭐⭐⭐ (pip install × 3) |
| 成本效率 | ⭐⭐ (45-75次LLM调用) | ⭐⭐⭐⭐⭐ (12-25次) |
| 鲁棒性 | ⭐⭐⭐⭐ (10次retry) | ⭐⭐⭐⭐ (5次retry + timeout) |
| 自我纠错 | ⭐⭐⭐ (通用nudge) | ⭐⭐⭐⭐ (精准nudge + RLCR) |
| 可维护性 | ⭐⭐ (9中间件+3层) | ⭐⭐⭐⭐⭐ (3核心文件) |
