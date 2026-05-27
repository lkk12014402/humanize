"""Deep Research Agent — Autonomous deep research report generation.

Architecture (v0.4.2 — Multi-Agent + Factual Grounding):
- True tool-calling Agent using nanobot's AgentRunner (via humanize-loop)
- v0.4: Parallel specialist sub-agents (like AI-Q's 6-Specialist architecture)
  - Phase 1: Orchestrator plans research (quick searches → structured TOC)
  - Phase 2: Specialist sub-agents execute in parallel (independent contexts)
  - Phase 3: Orchestrator synthesizes all findings into final report
  - Phase 4: RLCR quality loop (Review → Rewrite)
- v0.4.1: Context management (Map-Reduce + key findings) + timeout fixes
- v0.4.2: Factual grounding (DATA PROVENANCE rules, anti-hallucination prompts,
  citation enforcement in StructuralValidator)
- Fallback single-agent mode (--no-specialist) retains v0.3 behavior

Key Features:
- 5-perspective specialist system: evidence, mechanism, comparison, critique, horizon
- Independent context per specialist (no cross-contamination)
- asyncio.gather parallelism with configurable concurrency
- Full quality enforcement pipeline (v0.3.2 features retained)
- Configurable timeouts: pipeline-level (3600s) + per-request (3600s)
- AI-Q nudge pattern for in-loop quality validation
- RLCR: Review → Rewrite with evidence recovery

CLI:
  --specialist (default on)   Enable multi-agent mode
  --no-specialist             Use single-agent mode
  --max-specialists N         Max concurrent specialists (default 4)
  --timeout N                 Pipeline timeout (default 3600s)
  --api-timeout N             Per-request timeout (default 3600s)

Built on:
- humanize-loop/nanobot AgentRunner — tool-calling agent execution
- humanize-loop's ProviderConfig + create_provider — LLM connectivity
- AI-Q's architectural patterns — autonomous orchestrator, evidence recovery

Dependencies:
- nanobot-ai — agent runner, tool registry
- humanize-loop (../humanize-loop) — provider layer
- openai — LLM API client
- httpx — Tavily web search
"""

__version__ = "0.4.2"
