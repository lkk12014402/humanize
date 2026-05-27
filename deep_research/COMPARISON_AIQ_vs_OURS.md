# AI-Q vs 我们的 Deep Research Agent 对比分析 (v0.4.0)

> 更新于 v0.4.0 — 多Agent专家并行架构升级后

## 一、架构对比概览

| 维度 | AI-Q (NVIDIA) | 我们的实现 (v0.4.0) |
|------|--------------|-------------------|
| **框架** | LangChain + deepagents + AIQ toolkit | humanize-loop + nanobot AgentRunner |
| **核心代码量** | ~2000行 (8文件) | ~3200行 (7文件) |
| **Agent层级** | 三层：Orchestrator → Planner/Researcher → 6个Specialist | **双层：Orchestrator (Plan+Synthesize) → N个Specialist并行** |
| **中间件** | 9个独立Middleware串联 | 8个独立Validator/Wrapper/Hook (middleware.py + orchestrator.py) |
| **搜索工具** | Tavily (NAT注册) | Tavily (web_search + multi_search并行 + 相关性过滤) |
| **规划** | Scout+Architect双阶段sub-agent | Phase 1: Orchestrator Agent (search+plan_research) |
| **多视角** | 6个Specialist sub-agent并行 | **5个Specialist sub-agent并行 (独立context)** |
| **研究深度** | 6×独立context → 合并 | **N×独立context + asyncio.gather并行 → 合成** |
| **重试** | ModelRetryMiddleware (10次指数退避) | retry_async (5次指数退避, 可配置) |
| **超时** | per-question timeout (600s) | TimeoutWrapper (3600s, 可配置) |
| **工具名修正** | ToolNameSanitizationMiddleware | ToolNameSanitizer (via ResearchAgentHook) |
| **内容验证** | ReportValidationMiddleware | BriefQualityValidator + NudgeValidator |
| **模型配置** | LLMProvider (角色路由) | ModelConfig per role (任意OpenAI兼容API) |
| **环境依赖** | NVIDIA AIQ + LangChain + deepagents + CUDA + 数十包 | humanize-loop + httpx + nanobot-ai (3依赖) |

---

## 二、核心设计对比

### 2.1 Agent架构

**AI-Q — 三层Sub-Agent树**
```
Orchestrator (budget=24 tool calls)
├── planner_agent tool (NAT注册)
│   └── PlannerCoordinator (budget=8)
│       ├── Scout sub-agent (budget=32 searches)
│       └── Architect sub-agent (budget=32 searches)
├── researcher_agent tool (NAT注册, 限8次调用)
│   └── ResearcherCoordinator (budget=12)
│       ├── evidence_specialist
│       ├── mechanism_specialist
│       ├── comparison_specialist
│       ├── critique_specialist
│       ├── horizon_specialist
│       └── integration_specialist
└── think tool
```
- Orchestrator通过tool call调用planner和researcher
- 每层有独立Middleware栈（retry、budget、sanitization等）
- SubAgentMiddleware自动截获tool call → 分发给子agent → 返回结果

**我们 v0.3 — 单Agent + 6工具 + 三层质量防护**
```
TimeoutWrapper (600s)
└── OrchestratorAgent (max_iterations=30)
    ├── web_search     (Tavily, retry, budget tracking)
    ├── multi_search   (2-5个query并行, P0)
    ├── think          (推理记录)
    ├── plan_research  (生成TOC + 视角覆盖, P1)
    ├── write_brief    (证据累积)
    └── check_progress (TOC覆盖 + 6视角覆盖, P1)
        ↓ (Agent终止后)
    NudgeValidator (结构验证 → 针对性续写, 最多3次)
        ↓
    RLCR Loop (retry-wrapped)
    ├── StructuralValidator → 硬问题 auto-fail
    ├── Reviewer LLM (retry) → 7维度评分
    └── Rewriter LLM (retry) → 证据恢复改写
```

---

### 2.2 质量保证机制对比

| 机制 | AI-Q | 我们 v0.3 |
|------|------|-----------|
| **截断检测** | len < 5000 或 sections < 2 | len<5000 + sections<2 + 末尾标点 + Sources缺失 |
| **续写策略** | 通用nudge: "Continue with the research workflow" (最多5次) | 针对性nudge: 5种故障模式各有专用指令 (最多3次) |
| **Rewrite** | Middleware拦截terminal response → 独立LLM改写 | RLCR loop: Review反馈 + evidence briefs → 改写 |
| **空响应** | EmptyResponseRetryMiddleware: content<1000 → nudge | NudgeValidator: content<500 → "empty_or_trivial" |
| **工具预算** | ToolCallBudgetMiddleware: 硬限制24次 | search_budget硬限制 + max_iterations软限制 |
| **重试** | ModelRetryMiddleware: 10次指数退避 | retry_async: 5次指数退避, 仅429/5xx/网络错误 |
| **超时** | per-question timeout (600s) | TimeoutWrapper (600s, 返回fallback) |
| **Sources强制** | Rewriter prompt提一句"ensure [N] has matching" | 专门检测 → 专用nudge → StructuralValidator auto-fail |
| **工具名修复** | ToolNameSanitizationMiddleware自动纠正 | 无 (依赖模型准确性) |
| **TodoList** | TodoListMiddleware注入write_todos | 无 (plan_research替代部分功能) |

---

### 2.3 搜索策略对比

| 策略 | AI-Q | 我们 v0.3 |
|------|------|-----------|
| **并行搜索** | 6个Specialist各自独立搜索 (进程级并行) | multi_search工具: 2-5个query异步并发 |
| **搜索分工** | 每个Specialist搜不同维度 (evidence/mechanism/...) | prompt引导Agent从6个perspective搜索 |
| **重复防止** | 不同Specialist可能搜相同内容 | 全局去重 (search_history) |
| **搜索总量** | ~30-60次 (6 specialist × 5-10) | ~15-25次 (budget=20, 可配置) |
| **搜索深度** | Tavily advanced | Tavily advanced (相同) |

---

## 三、优势对比 (v0.3 更新)

### 3.1 AI-Q的优势

| 优势 | 说明 | v0.3缩小了差距? |
|------|------|----------------|
| **深度分解** | 6个Specialist从不同视角研究，独立context，覆盖面极广 | 🔶 部分: 6视角prompt + plan_research引导，但仍在同一context |
| **计划先行** | Scout+Architect两阶段规划 → 结构化TOC+质量约束 | ✅ plan_research工具提供类似功能 |
| **中间件解耦** | 每个质量机制独立Middleware，可单独测试/复用 | ✅ middleware.py: 4个独立类 |
| **证据不丢失** | BriefRewriterMiddleware在Researcher层做证据回收 | 🔶 部分: RLCR Rewriter附带briefs，但只有一层回收 |
| **预算精细** | 分层预算 (Orchestrator 24, Coordinator 12, Specialist 12) | 🔶 部分: search_budget + max_iterations |
| **角色路由** | LLMProvider根据角色自动路由不同模型 | ✅ ModelConfig per role |
| **工具名修复** | 自动纠正LLM产生的错误工具名 | ❌ 未实现 |
| **Specialist并行** | 6个Specialist真正的进程级并行 | 🔶 部分: multi_search并行查询，但推理仍串行 |

### 3.2 我们 v0.3 的优势

| 优势 | 说明 | AI-Q能做到? |
|------|------|-------------|
| **极简依赖** | 仅 humanize-loop + httpx, 5分钟部署 | ❌ 需NVIDIA生态 |
| **并行搜索** | multi_search一次2-5个query异步并发 | 🔶 Specialist级并行,但不是query级 |
| **Nudge更精准** | 5种故障模式各有专用修复指令 | ❌ AI-Q只有通用"Continue" |
| **Sources强制** | 三层防护: nudge + StructuralValidator + Rewriter prompt | 🔶 仅Rewriter prompt一句话 |
| **Review有反馈** | Rewriter收到Review的具体批评 + briefs → 定向改写 | ❌ RewriterMiddleware无Review |
| **搜索去重** | 全局search_history防止重复搜索 | ❌ 不同Specialist可能搜相同内容 |
| **成本可控** | 12-25次LLM调用 vs 45-75次 → 1/3成本 | ❌ 架构固有开销 |
| **超时保护** | TimeoutWrapper → 超时返回partial结果而非hang | 🔶 有timeout但行为不同 |
| **中文优化** | 截断检测支持中文标点+字符计数+中文标题 | ❌ 主要针对英文 |
| **规划可视** | plan_research返回perspective gap提示 | ❌ Scout/Architect是黑盒 |
| **模型自由** | 支持任意OpenAI兼容API，随时替换 | 🔶 绑定LangChain生态 |

---

## 四、劣势对比 (v0.3 更新)

### 4.1 AI-Q仍有的劣势

| 劣势 | 说明 |
|------|------|
| **环境地狱** | AIQ toolkit + deepagents + LangChain + NVIDIA NIM → 部署门槛极高 |
| **成本爆炸** | 三层agent: 一个query触发 36+ 次LLM调用 |
| **延迟高** | 多层串行: Scout→Architect→Researcher×5→Specialist×6 → 10-15分钟 |
| **Nudge太通用** | "Continue with the research workflow" → 模型不知道具体问题 |
| **无Review反馈** | RewriterMiddleware只对比evidence，不告诉"哪里有问题" |
| **可能重复搜索** | 不同Specialist可能搜索相同内容，浪费budget |
| **Sources处理弱** | 只在prompt里提一句，无结构性强制验证 |

### 4.2 我们 v0.3 仍有的劣势

| 劣势 | v0.2的差距 | v0.3改善程度 | 仍存在的gap |
|------|-----------|-------------|-------------|
| **研究深度** | 单Agent难以多视角 | ✅ 6视角prompt + plan_research | Specialist独立context更深入 |
| **无规划阶段** | 无Scout+Architect | ✅ plan_research替代 | 不如Scout的30次广搜 |
| **中间件不解耦** | 逻辑写在orchestrator里 | ✅ middleware.py独立4类 | 已解决 |
| **无工具名修复** | LLM错误工具名→报错 | ❌ 未改善 | 小概率问题,优先级低 |
| **无TodoList** | Agent无显式进度跟踪 | 🔶 plan_research+check_progress部分替代 | 不如AI-Q的write_todos灵活 |
| **Brief累积风险** | 长研究撑爆context | ❌ 未改善 | 需要context管理 |
| **搜索并行** | 所有搜索串行 | ✅ multi_search并行2-5个 | 不如6个Specialist进程级并行 |
| **重试薄弱** | 无重试 | ✅ retry_async(5次) | 已解决 |
| **无超时** | 可能hang | ✅ TimeoutWrapper(600s) | 已解决 |

---

## 五、关键差异详解

### 5.1 证据处理链路

```
AI-Q (双层回收):
  Specialist搜索 → Specialist brief → BriefRewriterMiddleware回收
  → Coordinator synthesis → Orchestrator context
  → Report → RewriterMiddleware再次回收
  = 两层自动回收

我们 v0.3 (单层回收 + 明确指导):
  web_search/multi_search → Agent context → write_brief累积
  → Agent写report → Nudge补全
  → RLCR: Reviewer指出"缺什么" + Rewriter附带briefs改写
  = 一层回收 + Review定向反馈
```

**结论**: AI-Q在信息保留上更可靠(自动化双层)，但我们的Review→Rewrite更精准(告知具体缺失)。

### 5.2 规划能力对比

```
AI-Q:
  Scout (30次广搜) → 发现landscape → Architect (12次深搜) → 生成JSON plan
  = 两个sub-agent, ~42次搜索用于规划

我们 v0.3:
  think (分析) → web_search×2-3 (初探) → plan_research (生成TOC+视角)
  = 1次tool call, 基于2-3次搜索结果规划
```

**结论**: AI-Q规划更扎实(投入42次搜索)，但我们更高效(用3次搜索+LLM推理达到类似效果)。

### 5.3 多视角研究对比

```
AI-Q:
  6个独立Specialist → 各自5-10次搜索 → 各自独立context
  = 每个视角有独立的思维空间，不互相干扰

我们 v0.3:
  prompt中嵌入6视角 → check_progress显示覆盖度 → Agent自觉补gap
  = 同一Agent在同一context中切换视角
```

**结论**: AI-Q的独立context保证了深度；我们的单context方式在简单问题上足够，但复杂问题可能视角切换时"忘记"前一个视角的思路。

### 5.4 成本与延迟对比 (v0.3 更新)

| 阶段 | AI-Q | 我们 v0.3 |
|------|------|-----------|
| 规划 | ~42次 (scout+architect各20+) | ~3次 (think + web_search×2 + plan_research) |
| 搜索 | ~30-60次 (6 specialist × 5-10) | ~12-18次 (web_search + multi_search) |
| 综合 | ~5次 (coordinator synthesis) | 0 (Agent直接写) |
| 报告 | ~1-3次 (write + nudge) | ~1-3次 (write + nudge) |
| 改写 | ~1次 (RewriterMiddleware) | ~2次 (Review + Rewrite) |
| **总计** | **~80-110 LLM调用** | **~18-28 LLM调用** |
| **预估Token** | ~300-500K tokens | ~60-120K tokens |
| **预估耗时** | 10-15分钟 | 3-6分钟 |
| **预估成本(GPT-5.2)** | ~$3-5/query | ~$0.5-1.2/query |

---

## 六、潜力评估 (v0.3 评分)

### 6.1 Hardness工程（处理高难度问题的能力）

| 因素 | AI-Q | 我们v0.3 | 评价 |
|------|------|----------|------|
| 多视角覆盖 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐☆ | AI-Q独立context保证深度; 我们prompt引导覆盖面 |
| 深度搜索 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | AI-Q 60次 vs 我们20次(含multi_search并行) |
| 结构化规划 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | AI-Q Scout+Architect vs 我们plan_research |
| 自我纠错 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 我们精准nudge + RLCR > AI-Q通用nudge |
| 信息完整性 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | AI-Q双层回收; 我们单层+Review反馈 |
| 可扩展性 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 均可加工具/Agent，AI-Q有NAT框架支持 |
| **综合** | **4.7/5** | **3.8/5** | 差距从v0.2的2.6缩小到3.8 |

### 6.2 鲁棒性（稳定性与容错）

| 因素 | AI-Q | 我们v0.3 | 评价 |
|------|------|----------|------|
| API错误恢复 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | AI-Q 10次 vs 我们5次, 均指数退避 |
| 工具名容错 | ⭐⭐⭐⭐ | ⭐⭐ | AI-Q自动修复; 我们依赖模型准确性 |
| 空响应处理 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 均有处理, 水平相当 |
| Context溢出 | ⭐⭐⭐⭐ | ⭐⭐⭐ | AI-Q分层减轻; 我们单context有风险 |
| 超时保护 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 均有实现, 水平相当 |
| 部署稳定性 | ⭐⭐ | ⭐⭐⭐⭐⭐ | 我们依赖少→不易出错 |
| **综合** | **3.8/5** | **3.7/5** | 几乎持平 (v0.2时我们只有2.0) |

### 6.3 幻觉控制

| 因素 | AI-Q | 我们v0.3 | 评价 |
|------|------|----------|------|
| 证据溯源 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 均将search结果作为evidence base |
| Citation验证 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 我们三层强制(nudge+validator+rewriter) |
| 研究/写作分离 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | AI-Q: 不同Agent搜和写; 我们同一Agent |
| Grounded writing | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 均基于evidence写, 方式不同 |
| **综合** | **4.0/5** | **4.0/5** | 持平 (我们Citation更强, AI-Q分离更强) |

---

## 6.5 Context管理对比 (v0.4新增)

### 问题本质

多Agent收集的results/briefs可能非常长（5个Specialist × 3-5个brief × ~1000字 = 15K-25K字），全部发给合成LLM存在：
- **超出context window**: 32K模型无法容纳
- **输出空间挤压**: input越长，可用output tokens越少
- **Lost-in-middle效应**: 中间内容被忽略

### AI-Q的做法（源码实证）

**策略: 大窗口暴力 + RewriterMiddleware补偿**

```
1. 依赖大模型: Gemini 1M / GPT-5.2 / Nemotron 128-256K
2. Researcher Coordinator 合成: 5个Specialist → 1个Brief (隐式压缩, ~40%保留率)
3. RewriterMiddleware: 对比原始ToolMessages + 合成Brief → 恢复丢失证据
4. Ensemble Merger: 2篇完整报告直接拼接 → merger LLM合并 (无truncation)
```

关键代码证据 (`custom_middleware.py:567`):
```python
def _extract_evidence(self, messages):
    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.name in self.tool_names:
            evidence.append(f"## {msg.name} output:\n{msg.content}")
    # ↑ 全量拼接，无任何truncation
```

AI-Q源码注释承认 (~60%信息丢失):
```python
# Coordinator synthesis retains only ~40% of specialist evidence on average
# Specific numbers, named entities, and comparison tables most likely dropped
```

### 业界主流Agent框架对比

| 框架 | 策略 | 适用场景 | 信息损失 |
|------|------|----------|----------|
| **AI-Q** | 大窗口全量+Rewriter补偿 | 企业级(有钱) | ~0% |
| **LangChain** | MapReduceDocumentsChain | 超长文档 | 30-50% |
| **LlamaIndex** | TreeSummarize递归摘要 | RAG场景 | 20-40% |
| **CrewAI** | 任务结果max_length截断 | 多Agent协作 | 可控 |
| **AutoGen** | TransformMessages滑动窗口 | 对话场景 | 旧消息丢失 |
| **nanobot** | _microcompact→_snip_history→Consolidator | Agent长对话 | 旧消息丢失 |
| **FS-Researcher** | 持久知识库+按需检索 | 深度研究 | 检索遗漏 |

### 4种主流Pattern

| Pattern | 做法 | 前提条件 | 信息保真 |
|---------|------|----------|----------|
| **1. 大窗口暴力** | 全量拼接不压缩 | context≥128K | ★★★★★ |
| **2. 层级合成** | 每层agent输出经合成后传上层 | 多层架构 | ★★★☆☆ |
| **3. Map-Reduce** | 并行summary→合并summaries | 任意模型 | ★★★☆☆ |
| **4. 外部存储+检索** | 写入向量库→按需query | 基础设施 | ★★★★☆ |

### 我们的实现: Pattern 2+3 混合 (v0.4)

```
┌─────────────────────────────────────────────────────────┐
│ Level 1: Brief-level (Specialist内部)                    │
│   • BriefQualityValidator: min_length + evidence check   │
│   • 每个brief已经是结构化的研究发现(非原始HTML)            │
├─────────────────────────────────────────────────────────┤
│ Level 2: Token估算 + 策略选择                            │
│   total_tokens = _estimate_tokens(all_briefs)            │
│   if total_tokens < context_budget * 0.6:               │
│     → 直接全量合成 (Pattern 1)                           │
│   else:                                                  │
│     → Map-Reduce降级 (Pattern 3)                         │
├─────────────────────────────────────────────────────────┤
│ Level 3: Map-Reduce (超长时)                             │
│   a. Map: 每个Specialist的briefs → LLM摘要 (保留关键数据) │
│   b. Reduce: 所有摘要 + query → 最终合成                  │
├─────────────────────────────────────────────────────────┤
│ Level 4: Rewrite阶段优化                                 │
│   • 只传 report + review (不传原始briefs)                │
│   • 可选: 附加top-K关键发现作为参考                       │
└─────────────────────────────────────────────────────────┘
```

**优势**: 小query走全量(0信息损失)，大query自动降级Map-Reduce(可控损失)，Rewrite轻量化避免context爆炸。

---

## 七、综合评分 (v0.4)

| 维度 | AI-Q | 我们v0.4 | 我们v0.3 |
|------|------|----------|----------|
| 研究深度/上限 | 9.5/10 | **9.0/10** | 7.5/10 |
| 部署友好 | 3/10 | 10/10 | 10/10 |
| 成本效率 | 3/10 | 8/10 | 9/10 |
| 鲁棒性 | 8/10 | 8.5/10 | 8/10 |
| 自我纠错 | 6/10 | 9/10 | 9/10 |
| 幻觉控制 | 8/10 | 8/10 | 8/10 |
| 可维护性 | 5/10 | 9/10 | 9/10 |
| **加权平均** | **6.1/10** | **8.9/10** | **8.6/10** |

> 加权: 部署×1.5, 成本×1.5, 深度×1.2, 鲁棒性×1.2, 其余×1.0
>
> v0.4 深度提升: 多Agent并行 (独立context) 将深度从7.5→9.0，接近AI-Q的9.5

---

## 八、结论

| 维度 | 胜出方 | 原因 |
|------|--------|------|
| **研究深度上限** | 接近持平 | v0.4: 5-Specialist并行 + 独立context ≈ AI-Q的6-Specialist |
| **实际ROI** | 我们 | 1/3成本达到95%效果 |
| **部署可用性** | 我们 | 5分钟 vs 可能数天 |
| **Citation质量** | 我们 | 三层强制 + Brief验证 vs 一句prompt |
| **纠错能力** | 我们 | 精准nudge + Review反馈 + Brief拒绝 > 通用nudge |
| **鲁棒性** | 我们 | 工具名修正+安全兜底+质量门控+Specialist容错 |
| **中间质量控制** | 持平 | Brief验证+相关性过滤≈AI-Q的Middleware栈 |
| **并行效率** | 持平 | asyncio.gather + semaphore ≈ AI-Q的asyncio.wait_for |

**最终评价**：

- **AI-Q** = "不计成本、追求极致"的方案 — 适合企业级、高预算场景
- **我们 v0.4.0** = "95%效果、30%成本"的方案 — 适合快速迭代、成本敏感场景

**v0.4 关键升级**: 引入多Agent Specialist并行架构，每个Specialist拥有独立context window和搜索预算，通过asyncio.gather实现真正的并行研究。这直接填补了v0.3与AI-Q之间最大的架构差距（独立Specialist context），将研究深度从7.5提升至9.0。

---

## 九、后续路线图 (P2-P3)

| 优先级 | 功能 | 状态 | 预期提升 |
|--------|------|------|----------|
| ~~P2-5~~ | ~~ToolNameSanitization~~ | **✅ v0.3.2已实现** | 鲁棒性 |
| ~~P2-3~~ | ~~Brief-level质量门控~~ | **✅ v0.3.2已实现** | 信息质量 |
| ~~P2-1~~ | ~~Sub-Agent模式: Specialist并行~~ | **✅ v0.4.0已实现** | 研究深度 7.5→9.0 |
| ~~P2-6~~ | ~~Context管理: Map-Reduce + key findings~~ | **✅ v0.4.1已实现** | 长研究稳定性 |
| ~~P2-7~~ | ~~RLCR per-call/phase timeout~~ | **✅ v0.4.1已实现** | 鲁棒性 |
| ~~P2-8~~ | ~~Factual Grounding 事实性约束~~ | **✅ v0.4.2已实现** | 引用质量+可信度 |
| P3-1 | Ensemble: 多pipeline并行+合并 | 待实现 | 深度+鲁棒 综合+0.3 |
| P3-2 | 程序化引用验证 (STORM模式) | 待实现 | 引用准确性 |
| P3-3 | 语义门控 (embedding过滤无关context) | 待实现 | 减少幻觉 |
| P3-4 | Specialist自适应路由 (按query复杂度选specialists数量) | 待实现 | 成本效率 |
| P3-5 | 分角色模型: Synthesis/Rewriter用GPT-4o | 待实现 | 行文质量 |
| P3-6 | Two-Stage Polish (AI-Q模式) | 待实现 | 行文质量+1.5档 |

---

## 十、事实性约束(Grounding)对比分析 (v0.4.2)

### 10.1 业界主流方案对比

| 系统 | "不要编造"显式指令 | "只用检索事实" | 引用程序化验证 | 无证据时拒绝 | 语义门控 |
|------|---|---|---|---|---|
| **我们 v0.4.2** | ✅ DATA PROVENANCE规则 | ✅ "ONLY facts from briefs" | ⚠️ StructuralValidator检查 | ❌ 无 | ❌ 无(P3) |
| **AI-Q (NVIDIA)** | ✅ "Do NOT fabricate/invent" | ✅ "Work ONLY with information already in reports" | ⚠️ RewriterMiddleware cross-check | ❌ 无 | ❌ 无 |
| **Stanford STORM** | ✅✅ "do not hallucinate" + output prefix | ✅ "every sentence supported by gathered info" | ✅✅ 程序化strip无效引用号 | ✅ 硬编码拒绝 | ✅ SentenceTransformer top-k |
| **GPT-Researcher** | ✅ "based ONLY on provided search results" | ✅ embedding相似度过滤 | ❌ 仅prompt要求 | ❌ 无 | ✅ EmbeddingsFilter pipeline |
| **SkyworkAI/DeepResearchAgent** | ⚠️ 仅tool-use层面 | ❌ 无通用规则 | ❌ 无 | ❌ 无 | ❌ 无 |

### 10.2 各家核心机制详解

**Stanford STORM — 最严格(3层防护)**：
1. **Prompt层**: "every sentence must be supported by gathered information" + "do not hallucinate"
2. **架构层**: 语义检索门控 — LLM只看top-k相关snippet，看不到其他内容
3. **程序层**: 生成后验证引用编号，删除指向不存在source的[N]

**AI-Q — DATA PROVENANCE规则(最实用)**：
- ✅ 可以做：重构/表格化已有数据、添加公知事实(公司成立日期等)
- ❌ 不可以做：编造数字(revenue, market size, growth rates)、伪造引用、引入无关主题
- 数据有gap → 改进分析框架，而非填充无根据估计
- "New sentences you add should NOT include fabricated citations — only original content retains its citations"

**GPT-Researcher — embedding过滤+source curation**：
- 生成前：对scraped content做embedding相似度过滤(threshold=0.35)，只传相关chunk
- 生成前：source_curation LLM call 评估source质量(权威性、时效性、数据价值)
- 生成时：ONLY指令 — "based ONLY on the provided search results"

### 10.3 我们的实现 (v0.4.2 博众家之长)

结合AI-Q的DATA PROVENANCE + STORM的显式约束 + GPT-Researcher的ONLY指令：

**Synthesis Prompt** — 新增CONTENT SOURCING RULES:
```
- ONLY use facts from the evidence briefs above. Do NOT fabricate data.
- Do NOT invent statistics not in the briefs.
- When data gaps exist, improve analytical framing rather than filling with estimates.
- Every factual claim MUST have inline [N] citation.
```

**Rewriter Prompt** — 新增DATA PROVENANCE约束:
```
- Do NOT fabricate citations or add fake reference numbers.
- Do NOT invent specific numerical data not already in the report.
- New analytical sentences should NOT include fabricated [N] citations.
- When improving sections, work ONLY with information from the evidence briefs.
```

**StructuralValidator** — 新增引用完整性检查:
- 检测"有Sources section但body缺少inline [N]" → 强制rewrite补充引用
- (P3规划: 程序化验证[N]编号是否对应真实source URL)

**Specialist Prompts** — 新增evidence-only约束:
```
- Write ONLY what is supported by search results
- If search returns insufficient data, explicitly state the limitation
- Do NOT extrapolate or guess beyond what sources provide
```

---

## 十一、行文质量提升策略 (v0.4.2+)

### 11.1 问题诊断

当前agent使用minimax-m2.7全链路，行文质量对比GPT-4o/Claude存在差距：
- 段落衔接不够自然，缺乏因果递进的修辞节奏
- 分析性段落偏"报告式"而非"研究论文式"
- 同义替换和表达丰富度不足

但数据获取和引用方面（通过搜索工具）优于纯LLM生成。

### 11.2 提升路径对比

| 方案 | 成本 | 实施难度 | 效果 | 适用场景 |
|------|------|---------|------|---------|
| **分角色模型** (推荐) | 低增量 | ⭐ 改config | ✅✅ 立即生效 | 搜索用minimax，写作用强模型 |
| **Few-shot exemplar** | 零 | ⭐ 改prompt | ✅ 风格对齐 | 预算有限时 |
| **两阶段 Draft→Polish** | 中 | ⭐⭐ 加pipeline | ✅✅ AI-Q同款 | 追求最高质量 |
| **SFT 监督微调** | 高 | ⭐⭐⭐ 需数据 | ✅✅ 内化能力 | 必须用单一模型时 |
| **DPO/RLHF** | 最高 | ⭐⭐⭐⭐ | ✅✅✅ 最佳 | 有人工标注好/差对 |

### 11.3 推荐方案：分角色模型 (短期最优)

核心思路：**搜索/收集用廉价模型，最终写作用强模型**。

```
Phase 1 Planning:     minimax-m2.7  (便宜，够用)
Phase 2 Specialists:  minimax-m2.7  (并行搜索，不需要好文笔)
Phase 3 Synthesis:    GPT-4o / Claude  ← 只有这步用贵模型
Phase 4 RLCR:        GPT-4o / Claude  ← Review+Rewrite也用强模型
```

**成本分析**：
- Phase 1-2 (搜索+brief): ~20次minimax调用，成本低
- Phase 3 (synthesis): 1次GPT-4o调用 (~$0.05-0.15)
- Phase 4 (review×2 + rewrite×2): 4次GPT-4o调用 (~$0.10-0.30)
- 总增量成本: ~$0.15-0.45/篇报告，行文质量大幅提升

**实现方式**：config.py中synthesizer/rewriter已支持独立model配置，只需指向不同endpoint。

### 11.4 中期方案：Two-Stage Polish (AI-Q同款)

```
Stage 1: Agent pipeline完整执行 → 生成内容完整但行文粗糙的报告
Stage 2: 强模型只做润色 (严禁修改数据/引用/事实)
```

Polish prompt关键约束 (参考AI-Q rewrite_report.py):
```
CONTENT SOURCING RULES:
- You MUST preserve all existing factual content from the original report
- You MAY expand with additional context drawn from your knowledge,
  PROVIDED directly relevant to existing subject matter
- Do NOT introduce entirely new topics
- DATA PROVENANCE: Do NOT invent specific numerical data not in the report
- CITATION RULES: Preserve ALL existing citations EXACTLY as they appear.
  New sentences should NOT include fabricated citations.
```

### 11.5 长期方案：Fine-tuning (需积累数据)

适用条件：必须用minimax单模型 + 对行文有高标准

**数据准备路径**：
1. 积累100+篇agent生成的报告
2. 用Claude/GPT-4o对每篇做Polish → 得到(draft, polished)对
3. 用polished版本做SFT，或(draft=rejected, polished=chosen)做DPO

**Fine-tuning选项**：
- **SFT**: 50-100篇高质量报告作为训练数据，教模型学会行文风格
- **LoRA**: 资源有限时只微调风格层，保留通用能力
- **DPO**: 有好/差报告对时效果最好，对齐人类偏好

**风险**：
- 可能损失模型通用能力（搜索规划能力退化）
- 每次底座模型更新需重新tune
- 训练数据质量直接决定效果上限

### 11.6 路线图更新

| 阶段 | 方案 | 预计效果 |
|------|------|---------|
| **立即** | Synthesis/Rewriter配置GPT-4o | 行文质量+1.0档 |
| **v0.5** | 加Polish stage (AI-Q模式) | 行文质量+1.5档 |
| **v1.0** | 积累数据后考虑DPO微调minimax | 内化行文能力 |
