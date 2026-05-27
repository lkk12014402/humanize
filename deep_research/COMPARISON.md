# Deep Research Agent 实现对比分析

## 与 humanize-loop 的关系 + 与 AI-Q 的对比

---

## 1. 当前 deep_research 如何调用 humanize-loop

### 实际使用的组件

| humanize-loop 组件 | 使用方式 | 使用深度 |
|---|---|---|
| `ProviderConfig` | 配置模型参数 | ✅ 完整使用 |
| `create_provider()` | 自动路由到正确的 Provider（OpenAI/Compat/Anthropic） | ✅ 完整使用 |
| `provider_chat()` | 所有 LLM 调用的统一入口 | ✅ 完整使用 |
| `SubTask` / `SubTaskResult` / `TeamResult` | Researcher 并行任务的数据结构 | ⚠️ 仅用数据结构 |
| Agent Teams 并行模式 | 参照其 Semaphore + 波次执行设计 | ⚠️ 重写了逻辑 |

### 未使用的 humanize-loop 能力

| 组件 | 功能 | 为什么没用 |
|---|---|---|
| `RLCRController` | 完整 Implement→Review→Loop 循环 | 自己实现了简化版循环 |
| `AgentRunner` + 工具系统 | Agent 模式（read_file, exec, edit_file） | 研究任务不需要文件操作 |
| `BitLesson` | 跨轮次经验积累 | 未集成 |
| `GoalTracker` | AC 跟踪 | 未集成 |
| `DriftDetector` | 偏移检测 + 恢复 | 未集成 |
| `RoundContract` | 每轮承诺 | 未集成 |
| `CommitManager` | Git 自动提交 | 研究不产生代码 |
| `PlanMonitor` | Plan 文件完整性 | 未集成 |
| `FinalizePhase` | 收尾阶段 | 用 Rewriter 替代 |
| `OpenQuestionHandler` | 人机交互 | 未集成 |

### 诚实评价

**当前的集成是浅层的**：主要用了 Provider 层（模型路由）和数据结构。核心的 RLCR 循环、质量控制机制、Agent 工具系统都没有真正用上。本质上是"借了 humanize-loop 的 LLM 连接器"，研究逻辑完全是独立实现的。

---

## 2. 与 AI-Q 的功能对比

### 2.1 Agent 架构

| 维度 | AI-Q | 我们的 deep_research |
|---|---|---|
| **Agent 模式** | ✅ 真正的 Tool-calling Agent（LLM 自主决定搜索什么） | ❌ 预编排式（代码硬编码执行流程） |
| **工具调用** | LLM 通过 function calling 调用 search/think/write_todos | 代码直接调 Tavily API |
| **迭代搜索** | Agent 自主判断"搜够了没"，动态决定再搜还是综合 | 固定 3-4 次搜索后综合 |
| **规划-执行分离** | Orchestrator Agent 动态调度 Planner/Researcher | 代码硬编码 Plan→Research→Write 顺序 |
| **自主性** | 高：LLM 自己决定何时停止、搜什么、问什么 | 低：流程完全由代码控制 |

### 2.2 鲁棒性工程

| 维度 | AI-Q | 我们的 deep_research |
|---|---|---|
| **工具名容错** | ✅ ToolNameSanitizationMiddleware（修复幻觉工具名） | ❌ 不涉及（没有 tool calling） |
| **空响应重试** | ✅ EmptyResponseRetryMiddleware | ⚠️ 仅基础 retry（网络层） |
| **预算控制** | ✅ ToolCallBudgetMiddleware（限制总调用次数） | ⚠️ 硬编码 max_search_calls |
| **报告长度验证** | ✅ ReportValidationMiddleware（<5000字自动重试） | ⚠️ 简单 if 判断 + 1次扩展 |
| **模型重试** | ✅ ModelRetryMiddleware（指数退避，10次重试） | ⚠️ 3次重试 |
| **工具调用限流** | ✅ ToolCallLimitMiddleware（per-tool 限制） | ❌ 无 |
| **Todo 追踪** | ✅ write_todos 工具让 Agent 自我管理进度 | ❌ 无 |
| **Hallucination 防护** | ✅ 多层 middleware 拦截/修复 | ❌ 无特殊处理 |

### 2.3 幻觉控制

| 策略 | AI-Q | 我们 |
|---|---|---|
| **搜索结果作为约束** | Agent 看到搜索结果后才综合 | ✅ 同样 |
| **禁止 URL 作为查询** | ✅ prompt 里明确禁止 | ✅ prompt 有提及但非强制 |
| **禁止重复搜索** | ✅ prompt + think 工具验证 | ❌ 无机制防止 |
| **工具名幻觉修复** | ✅ Middleware 自动修正 | ❌ 不涉及 |
| **Citation 验证** | ⚠️ RewriterMiddleware 保留引用 | ⚠️ prompt 要求但无验证 |
| **Evidence 交叉检验** | ✅ Rewriter 对比 briefs vs report | ✅ Rewriter 同样策略 |
| **Think 工具** | ✅ 让 Agent 先思考再行动 | ❌ 无（预编排不需要） |

### 2.4 Hardness 工程（让 Agent 更强的技巧）

| 技巧 | AI-Q | 我们 |
|---|---|---|
| **多专家视角** | ✅ 5种专家 + generalist | ✅ 5种专家 |
| **Ensemble 双管线** | ✅ 两条独立管线 + 合并 | ✅ 有实现 |
| **Rewrite 增强** | ✅ Claude Opus 4.6 重写（+50% 内容） | ✅ 有实现 |
| **Brief Rewriter** | ✅ 每个 Researcher brief 也做一次 rewrite | ❌ 仅最终报告做 |
| **Scout+Architect 两阶段规划** | ✅ 先探索再设计 | ✅ 有实现 |
| **搜索语言策略** | ✅ prompt 要求多语言搜索 | ✅ prompt 有要求 |
| **动态专家分配** | ✅ Orchestrator Agent 根据需要决定调哪个专家 | ❌ 预先分配 |
| **递归深挖** | ✅ Agent 可以多次调 researcher | ❌ 固定一轮研究 |
| **进度追踪** | ✅ write_todos 让 Agent 管理自己的进度 | ❌ 无 |

---

## 3. 核心差距：预编排 vs Agent 自主

这是最本质的区别：

### AI-Q 的模式（Agent 自主）
```
User Query → Orchestrator Agent (有 tools) → 
  自己决定: "先调 planner_agent 分析..." →
  看到结果: "需要更多证据，调 researcher_agent(evidence-gatherer)..." →
  再看: "数据不够，再调一次 researcher_agent(comparator)..." →
  最终: "够了，开始写报告..."
```

LLM 在运行时**自主决策**搜什么、搜几次、何时停止。

### 我们的模式（预编排）
```
User Query → 代码固定流程:
  1. 调 LLM 生成搜索词 (固定3-4个)
  2. 调 Tavily 搜索 (固定次数)
  3. 调 LLM 综合 (一次)
  4. 代码合并所有 brief
  5. 调 LLM 写报告
```

执行流程由 Python 代码**硬编码**决定。

### 影响

| 维度 | Agent 自主 (AI-Q) | 预编排 (我们) |
|---|---|---|
| **简单问题** | 可能浪费调用（Agent 还是搜了5次） | 高效（固定流程快速完成） |
| **复杂问题** | 强：可以追溯、递归深挖 | 弱：固定搜索次数可能不够 |
| **意外情况** | 强：Agent 可以自适应 | 弱：只有预设的错误处理 |
| **成本控制** | 需要 middleware 强制限制 | 天然可控（代码写死） |
| **可调试性** | 难（Agent 行为不确定） | 易（流程确定） |
| **一致性** | 低（每次运行可能不同路径） | 高（确定性流程） |

---

## 4. 如何真正深度集成 humanize-loop

如果要让 deep_research 真正利用 humanize-loop 的能力，应该这样做：

### 方案：将 Orchestrator 做成真正的 Agent

```python
# 使用 humanize-loop 的 RLCRController 作为核心循环
from humanize_loop.controller import RLCRController, RLCRConfig

config = RLCRConfig(
    plan_file="research_plan.md",          # 动态生成的研究计划
    implementer=ProviderConfig(model="gpt-5.2"),
    reviewer=ProviderConfig(model="minimax-m2.7"),
    agent_mode=True,                        # 关键：启用 Agent 模式
    max_iterations=8,
    enable_bitlesson=True,                  # 积累研究教训
    enable_goal_tracker=True,               # 跟踪报告各 section 完成度
    enable_drift_detection=True,            # 防止研究跑偏
    acceptance_criteria=[
        "报告 >= 5000 字",
        "所有 TOC section 都有内容",
        "包含 inline [N] 引用",
        "有 Sources 章节",
    ],
)

# 注册研究专用工具
tools = ToolRegistry()
tools.register(TavilySearchTool(...))       # web_search
tools.register(ThinkTool())                  # think/推理
tools.register(WriteBriefTool(...))          # 保存研究简报
tools.register(CheckProgressTool(...))       # 检查进度

controller = RLCRController(config)
result = await controller.run(plan=research_plan)
```

这样做的好处：
- **Implementer Agent** 自己决定搜索策略（像 AI-Q 一样）
- **BitLesson** 在多轮迭代中积累经验（"上一轮漏掉了统计数据"）
- **GoalTracker** 自动检查 AC 是否满足
- **DriftDetector** 如果 Agent 在无效搜索上打转，触发恢复
- **Reviewer** 像 AI-Q 的 ReportValidationMiddleware 一样检查质量

---

## 5. 总结评价

| 维度 | AI-Q | 当前 deep_research | 差距 |
|---|---|---|---|
| **功能完整度** | 9/10 | 6/10 | 缺少 Agent 自主性、动态调度 |
| **Agent 潜力** | 9/10 | 3/10 | 预编排无法应对复杂场景 |
| **鲁棒性** | 9/10 | 5/10 | 缺少 middleware 层的系统性容错 |
| **幻觉控制** | 8/10 | 5/10 | 缺少 think 工具、禁止重复搜索机制 |
| **问题解决能力** | 8/10 | 6/10 | 简单问题够用，复杂问题深度不足 |
| **环境依赖** | 3/10 (复杂) | 9/10 (简单) | 我们优势 |
| **可调试性** | 5/10 | 8/10 | 我们优势 |
| **运行速度** | 6/10 | 7/10 | 预编排并行更高效 |
| **成本可控性** | 7/10 | 9/10 | 固定流程天然可控 |

### 核心结论

**当前实现是一个"结构正确但深度不足"的版本**：
- ✅ 架构设计参照了 AI-Q 的精髓（三层、多专家、ensemble、rewrite）
- ✅ 环境极简，能跑起来
- ❌ 但与 humanize-loop 的集成是**表层的**（仅用了 Provider 连接器）
- ❌ 核心差距是**没有 Agent 自主性**——AI-Q 的 Agent 能自己思考、决策、迭代，我们的是代码写死的流水线

### 提升路径（优先级排序）

1. **【高优先】把 Orchestrator 改为真正的 Tool-calling Agent**
   - 使用 humanize-loop 的 `AgentRunner` + 注册 search/think 工具
   - 让 LLM 自主决定搜什么、搜几次、何时停止
   - 这是从 6/10 → 8/10 的关键一步

2. **【高优先】集成 humanize-loop 的 RLCR 循环**
   - Reviewer 不满意 → 自动给 feedback → Writer 修改
   - 而不是简单的 "if too short, expand once"

3. **【中优先】加入 Middleware 层**
   - 报告长度验证（自动重试）
   - 搜索预算控制
   - 空响应检测

4. **【中优先】集成 BitLesson + GoalTracker**
   - 跨迭代积累经验
   - 明确的 AC 完成度追踪

5. **【低优先】Brief-level Rewrite**
   - 每个专家的 brief 也做一次 rewrite（AI-Q 的做法）

---

## 6. 升级完成 — v0.2.0 Agent 模式

### 已实现 ✅

上述路径 1-3 已在 v0.2.0 中实现：

#### 6.1 真正的 Tool-calling Agent (orchestrator.py)

```
User Query → OrchestratorAgent
  → AgentRunner(tools=[web_search, think, write_brief, check_progress])
  → LLM 自主决定: 搜什么 → 存 brief → 检查进度 → 再搜 → 写报告
  → RLCR Review Loop (Reviewer → Rewriter with evidence recovery)
```

**关键改变**：
- ❌ 旧：Python 代码硬编码流程（Plan→Research→Write）
- ✅ 新：LLM 通过 function calling 自主驱动所有决策

#### 6.2 使用 nanobot AgentRunner

```python
from nanobot.agent.runner import AgentRunner, AgentRunSpec
runner = AgentRunner(provider)
result = await runner.run(AgentRunSpec(
    tools=registry,  # web_search, think, write_brief, check_progress
    max_iterations=30,
    ...
))
```

不再是"借了 humanize-loop 的 LLM 连接器"——真正使用了其 Agent 执行引擎。

#### 6.3 自定义研究工具 (agent_tools.py)

| 工具 | 功能 | AI-Q 对标 |
|---|---|---|
| `web_search` | Tavily 搜索 + 去重 + URL 防护 | researcher_agent |
| `think` | 推理/规划/gap 分析 | think |
| `write_brief` | 保存研究发现 + citations | 内置 brief 系统 |
| `check_progress` | 检查 TOC 覆盖度 | write_todos |

内置防护机制：
- 禁止 URL 作为查询 ✅
- 禁止重复搜索 ✅
- 搜索预算追踪 ✅

#### 6.4 RLCR Quality Loop

```
Report → Reviewer (评分 + 反馈) → 
  PASS? → 结束
  FAIL? → Rewriter (evidence recovery + 问题修复) → 回到 Reviewer
```

最多 max_revisions (默认 2) 轮迭代。

### 升级后评分

| 维度 | AI-Q | deep_research v0.1 | deep_research v0.2 |
|---|---|---|---|
| **功能完整度** | 9/10 | 6/10 | **8/10** |
| **Agent 潜力** | 9/10 | 3/10 | **8/10** |
| **鲁棒性** | 9/10 | 5/10 | **7/10** |
| **幻觉控制** | 8/10 | 5/10 | **7/10** |
| **问题解决能力** | 8/10 | 6/10 | **7.5/10** |
| **环境依赖** | 3/10 | 9/10 | **8/10** (需nanobot-ai) |
| **可调试性** | 5/10 | 8/10 | **7/10** |

### 仍然缺少的

| 特性 | 状态 | 影响 |
|---|---|---|
| BitLesson（跨轮经验） | ❌ | 多轮改进时无法学习教训 |
| Brief-level Rewrite | ❌ | 每条 brief 的质量不稳定 |
| 完整 Middleware 栈 | ⚠️ 部分 | 工具名容错等未做 |
| Ensemble + Agent 结合 | ⚠️ | 有 ResearcherSubAgent 框架 |
