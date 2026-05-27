"""Orchestrator Agent — The brain of Deep Research.

This is a TRUE tool-calling Agent (like AI-Q) using humanize-loop's AgentRunner.
The LLM autonomously decides:
- How many searches to make
- What to search for
- When it has enough evidence
- How to structure the final report

Unlike the old pipeline.py (pre-orchestrated code path), this lets the LLM
drive all decisions through tool calls.

v0.3 Upgrades (P0+P1):
- P0: Retry with exponential backoff on all LLM/API calls
- P0: Pipeline-level timeout protection
- P0: Parallel search via multi_search tool
- P1: plan_research tool for structured TOC generation
- P1: Multi-perspective enforcement in prompts
- P1: Decoupled middleware (NudgeValidator, StructuralValidator, RetryConfig)
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, Optional

from nanobot.agent.runner import AgentRunner, AgentRunSpec
from nanobot.agent.hook import AgentHook

import sys
sys.path.insert(0, "/data/lkk/agent_imp/humanize-loop")
from humanize_loop.adapters.nanobot_bridge import (
    ProviderConfig,
    create_provider,
    provider_chat,
)

from .agent_tools import create_research_tools, WebSearchTool, WriteBriefTool, CheckProgressTool, PlanResearchTool
from .config import DeepResearchConfig, ModelConfig
from .middleware import (
    RetryConfig,
    retry_async,
    TimeoutWrapper,
    NudgeValidator,
    StructuralValidator,
    ToolNameSanitizer,
    CoverageEnforcer,
)
from .prompts import ORCHESTRATOR_AGENT_PROMPT, REVIEWER_PROMPT, REWRITER_PROMPT
from .specialists import SpecialistRunner, SpecialistResult

logger = logging.getLogger(__name__)


class ResearchAgentHook(AgentHook):
    """Custom AgentHook for quality enforcement during Agent execution.

    v0.3.2 Enhancements:
    - Tool name sanitization (auto-correct hallucinated tool names in before_execute_tools)
    - Iteration tracking for coverage statistics
    """

    def __init__(
        self,
        tool_sanitizer: ToolNameSanitizer,
        coverage_enforcer: CoverageEnforcer,
        brief_tool: WriteBriefTool,
        plan_tool: PlanResearchTool,
    ):
        super().__init__()
        self._sanitizer = tool_sanitizer
        self._coverage = coverage_enforcer
        self._brief_tool = brief_tool
        self._plan_tool = plan_tool
        self._iteration = 0

    async def before_execute_tools(self, context) -> None:
        """Intercept and sanitize tool names before execution.

        Modifies ToolCallRequest objects in-place (shared refs with response.tool_calls).
        """
        for tc in context.tool_calls:
            corrected = self._sanitizer.sanitize(tc.name)
            if corrected and corrected != tc.name:
                logger.info("Hook: sanitized tool '%s' → '%s'", tc.name, corrected)
                tc.name = corrected

    async def after_iteration(self, context) -> None:
        """Track iteration count for coverage statistics."""
        self._iteration = context.iteration
        num_briefs = len(self._brief_tool.get_all_briefs())
        has_plan = self._plan_tool.get_plan() is not None

        # Log coverage status at milestone iterations
        if self._coverage.should_inject_check(context.iteration, num_briefs, has_plan):
            plan = self._plan_tool.get_plan()
            perspectives_covered = 0
            if plan:
                covered = set()
                for section in plan.get("sections", []):
                    p = section.get("perspective", "")
                    if p:
                        covered.add(p)
                perspectives_covered = len(covered)
            logger.warning(
                "Coverage check at iter %d: %d briefs, %d perspectives covered",
                context.iteration, num_briefs, perspectives_covered,
            )


class OrchestratorAgent:
    """Agent-based Deep Research Orchestrator using humanize-loop's AgentRunner.

    Flow:
    1. Orchestrator Agent (with tools) researches and writes initial report
    2. Nudge loop validates completeness (AI-Q pattern)
    3. RLCR: Reviewer evaluates → Rewriter improves if needed
    4. Loop until quality passes or max iterations reached

    v0.3: All LLM calls wrapped with retry. Pipeline has timeout protection.
    """

    def __init__(self, config: DeepResearchConfig):
        self.config = config
        self._provider_config = self._make_provider_config(config.models.orchestrator)
        self._reviewer_config = self._make_provider_config(config.models.reviewer)
        self._rewriter_config = self._make_provider_config(config.models.rewriter)

        # Set API request timeout for nanobot OpenAI-compat provider
        api_timeout = getattr(config, 'api_request_timeout', 3600.0)
        os.environ["NANOBOT_OPENAI_COMPAT_TIMEOUT_S"] = str(int(api_timeout))
        logger.info("API request timeout set to %ds", int(api_timeout))

        # P0: Retry configuration
        self._retry_config = RetryConfig(
            max_retries=5,
            initial_delay=1.0,
            backoff_factor=2.0,
            max_delay=60.0,
        )

        # P0: Timeout configuration (default 60 minutes for multi-agent)
        self._timeout = TimeoutWrapper(
            timeout_seconds=getattr(config, 'timeout_seconds', 3600.0)
        )

        # P1: Decoupled validators
        self._nudge_validator = NudgeValidator(
            min_length=5000,
            min_sections=2,
            max_nudges=3,
            check_truncation=True,
            check_sources=True,
        )
        self._structural_validator = StructuralValidator(min_length=5000)

        # v0.4: Specialist runner for multi-agent mode
        self._specialist_runner = SpecialistRunner(
            provider_config=self._make_provider_config(config.models.researcher),
            tavily_api_key=config.tavily_api_key,
            max_concurrent=getattr(config.pipeline, 'max_specialists_per_query', 3),
        )

        # Multi-agent mode: use specialists if enabled
        self._use_specialists = getattr(config.pipeline, 'use_specialists', True)

    def _make_provider_config(self, model_cfg: ModelConfig) -> ProviderConfig:
        return ProviderConfig(
            model=model_cfg.model,
            api_key=model_cfg.api_key,
            api_base=model_cfg.api_base,
            effort=model_cfg.effort,
            temperature=model_cfg.temperature,
        )

    async def run(self, query: str) -> str:
        """Run the full Deep Research pipeline with timeout protection.

        v0.4 Multi-Agent Flow:
        1. Orchestrator plans the research
        2. Specialists execute in parallel (independent contexts)
        3. Orchestrator synthesizes findings into report
        4. RLCR: Reviewer checks quality → Rewriter fixes issues
        """
        mode = "multi-agent" if self._use_specialists else "single-agent"
        logger.info("=== Deep Research Agent v0.4 Started (%s mode) ===", mode)
        logger.info("Query: %s", query[:200])

        # Wrap entire pipeline with timeout
        async def _pipeline():
            if self._use_specialists:
                return await self._run_multi_agent_pipeline(query)
            else:
                return await self._run_pipeline(query)

        result = await self._timeout.run_with_timeout(
            _pipeline(),
            fallback="[TIMEOUT] The research pipeline exceeded the time limit. Please try with a simpler query.",
            fallback_fn=None,
        )
        return result

    async def _run_pipeline(self, query: str) -> str:
        """Internal pipeline (called within timeout wrapper)."""
        start = time.time()

        # Phase 1: Orchestrator Agent (tool-calling with nudge loop)
        report, briefs_text = await self._run_orchestrator(query)
        logger.info("Phase 1 complete: report=%d chars, elapsed=%.1fs", len(report), time.time() - start)

        # Phase 2: RLCR Loop (Review → Rewrite → Review → ...) with phase timeout
        rlcr_timeout = 1200  # 20 minutes max for entire RLCR phase
        rlcr_start = time.time()
        max_revisions = self.config.pipeline.max_revisions if self.config.pipeline else 2
        for revision in range(max_revisions):
            if time.time() - rlcr_start > rlcr_timeout:
                logger.warning("RLCR phase timeout (%ds), returning current report", rlcr_timeout)
                break

            # Structural pre-check — force fail if hard issues detected
            structural_issues = self._structural_validator.detect_issues(report)
            if structural_issues:
                review = f"REVISION_NEEDED. Structural issues detected:\n" + "\n".join(
                    f"- {issue}" for issue in structural_issues
                )
                logger.warning("Structural issues (auto-fail review): %s", structural_issues)
            else:
                review = await self._review(query, report)
                logger.info("Review %d: %s", revision + 1, review[:200])

            if not structural_issues and self._review_passes(review):
                logger.info("Review passed on revision %d", revision + 1)
                break

            report = await self._rewrite(query, report, review, briefs_text)
            logger.info("Rewrite %d complete: %d chars", revision + 1, len(report))

        elapsed = time.time() - start
        logger.info("=== Deep Research Agent Complete: %d chars in %.1fs ===", len(report), elapsed)
        return report

    async def _run_multi_agent_pipeline(self, query: str) -> str:
        """Multi-Agent pipeline: Plan → Parallel Specialists → Synthesize → RLCR.

        v0.4 Architecture:
        1. Orchestrator Agent plans (few searches + plan_research)
        2. Specialist sub-agents execute in parallel (independent contexts)
        3. Orchestrator synthesizes all findings into final report
        4. RLCR quality loop
        """
        start = time.time()

        # Phase 1: Quick planning (Orchestrator does initial exploration + plan)
        logger.info("=== Phase 1: Planning ===")
        plan, initial_briefs, initial_urls = await self._run_planning_phase(query)
        logger.info("Phase 1 complete: plan has %d sections, elapsed=%.1fs",
                    len(plan.get("sections", [])), time.time() - start)

        # Phase 2: Parallel specialist execution
        logger.info("=== Phase 2: Specialist Execution ===")
        specialist_results = await self._specialist_runner.run_specialists(plan, query)
        logger.info("Phase 2 complete: %d specialists returned, elapsed=%.1fs",
                    len(specialist_results), time.time() - start)

        # Phase 3: Synthesize all findings into report
        logger.info("=== Phase 3: Report Synthesis ===")
        all_briefs = initial_briefs + [
            b for r in specialist_results for b in r.briefs
        ]
        all_urls = initial_urls + [
            u for r in specialist_results for u in r.urls
        ]
        briefs_text = self._format_all_briefs(all_briefs)
        report = await self._synthesize_report(query, plan, briefs_text, all_urls)
        logger.info("Phase 3 complete: report=%d chars, %d total briefs, elapsed=%.1fs",
                    len(report), len(all_briefs), time.time() - start)

        # Phase 4: RLCR Loop (with phase-level timeout of 1200s)
        logger.info("=== Phase 4: RLCR ===")
        rlcr_timeout = 1200  # 20 minutes max for entire RLCR phase
        rlcr_start = time.time()
        max_revisions = self.config.pipeline.max_revisions if self.config.pipeline else 2
        for revision in range(max_revisions):
            # Check phase-level timeout
            if time.time() - rlcr_start > rlcr_timeout:
                logger.warning("RLCR phase timeout (%ds), returning current report", rlcr_timeout)
                break

            structural_issues = self._structural_validator.detect_issues(report)
            if structural_issues:
                review = f"REVISION_NEEDED. Structural issues detected:\n" + "\n".join(
                    f"- {issue}" for issue in structural_issues
                )
            else:
                review = await self._review(query, report)
                logger.info("Review %d: %s", revision + 1, review[:200])

            if not structural_issues and self._review_passes(review):
                logger.info("Review passed on revision %d", revision + 1)
                break

            report = await self._rewrite(query, report, review, briefs_text)
            logger.info("Rewrite %d complete: %d chars", revision + 1, len(report))

        elapsed = time.time() - start
        logger.info("=== Multi-Agent Pipeline Complete: %d chars in %.1fs ===", len(report), elapsed)
        return report

    async def _run_planning_phase(self, query: str) -> tuple[dict, list[dict], list[dict]]:
        """Phase 1: Quick planning — initial exploration + structured plan.

        Uses the Orchestrator Agent with limited iterations to just plan.
        Returns: (plan_dict, initial_briefs, initial_urls)
        """
        tavily_key = self.config.tavily_api_key
        if not tavily_key:
            raise ValueError("TAVILY_API_KEY required for web search")

        registry, search_tool, brief_tool, progress_tool, plan_tool = create_research_tools(
            tavily_api_key=tavily_key,
            max_search_results=self.config.pipeline.search_max_results if self.config.pipeline else 5,
            search_depth="advanced",
            search_budget=5,  # Limited budget for planning phase
            retry_config=RetryConfig(max_retries=3, initial_delay=1.0),
            enable_quality_filters=True,
        )

        search_budget = self.config.pipeline.search_budget if self.config.pipeline else 20
        system_prompt = (
            "You are a research planning agent. Your job is to:\n"
            "1. Do 2-3 quick web searches to understand the topic landscape\n"
            "2. Use `think` to analyze the research dimensions\n"
            "3. Call `plan_research` to create a structured TOC with 4-6 sections\n"
            "   - Each section needs: heading, research_questions, perspective\n"
            "   - Cover multiple perspectives: evidence, mechanism, comparison, critique, horizon, synthesis\n"
            "4. Save any initial findings with `write_brief`\n\n"
            "Do NOT write the full report. Just plan the research structure.\n\n"
            f"Search budget for planning: 5 queries."
        )

        user_message = (
            f"## Research Task\n\n{query}\n\n"
            f"Create a research plan for this topic. The plan will be executed by "
            f"specialist sub-agents who will each research their assigned sections in depth."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        provider = create_provider(self._provider_config)
        runner = AgentRunner(provider)

        result = await runner.run(AgentRunSpec(
            initial_messages=messages,
            tools=registry,
            model=self._provider_config.model,
            max_iterations=10,  # Limited — just enough to plan
            max_tool_result_chars=12000,
            hook=AgentHook(),
            max_iterations_message="Output your research plan summary now.",
            temperature=self._provider_config.temperature,
            reasoning_effort=self._provider_config.effort,
        ))

        # Extract plan from tool
        plan = plan_tool.get_plan() or {"title": query, "sections": []}
        initial_briefs = brief_tool.get_all_briefs()
        initial_urls = search_tool.get_all_urls()

        if not plan.get("sections"):
            # Fallback: create a default plan
            logger.warning("Planning phase did not produce sections, using default plan")
            plan = {
                "title": query,
                "sections": [
                    {"heading": "Current State & Evidence", "perspective": "evidence",
                     "research_questions": [f"What are the key facts about {query[:50]}?"]},
                    {"heading": "Mechanisms & Causes", "perspective": "mechanism",
                     "research_questions": [f"Why and how does {query[:50]} work?"]},
                    {"heading": "Comparisons & Alternatives", "perspective": "comparison",
                     "research_questions": [f"How does {query[:50]} compare to alternatives?"]},
                    {"heading": "Challenges & Limitations", "perspective": "critique",
                     "research_questions": [f"What are the limitations of {query[:50]}?"]},
                    {"heading": "Future Outlook", "perspective": "horizon",
                     "research_questions": [f"What is the future trend for {query[:50]}?"]},
                ],
            }

        logger.info("Plan: %s (%d sections)", plan.get("title", ""), len(plan["sections"]))
        return plan, initial_briefs, initial_urls

    async def _synthesize_report(
        self, query: str, plan: dict, briefs_text: str, all_urls: list[dict]
    ) -> str:
        """Phase 3: Synthesize all specialist findings into a final report.

        Implements Pattern 2+3 hybrid context management:
        - If total briefs fit within context budget → direct full synthesis
        - If too long → Map-Reduce: summarize per specialist first, then synthesize

        This avoids context overflow while preserving maximum information.
        """
        # Estimate token usage
        total_tokens = self._estimate_tokens(briefs_text)
        # Reserve space for: system prompt (~500) + TOC (~500) + sources (~2000) + output (65K)
        # Conservative budget: use 60% of model context for briefs
        context_budget = 60000  # ~60K tokens input budget for evidence

        if total_tokens > context_budget:
            logger.info(
                "Briefs too long for direct synthesis (%d tokens > %d budget), "
                "using Map-Reduce strategy",
                total_tokens, context_budget,
            )
            briefs_text = await self._map_reduce_briefs(briefs_text, query)
            logger.info("Map-Reduce complete: compressed to %d chars", len(briefs_text))

        provider = create_provider(self._provider_config)

        # Build TOC from plan
        toc_text = ""
        for i, section in enumerate(plan.get("sections", []), 1):
            toc_text += f"{i}. {section.get('heading', f'Section {i}')}\n"

        # Build sources list
        sources_text = ""
        seen_urls = set()
        for i, url_info in enumerate(all_urls, 1):
            url = url_info.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                sources_text += f"[{len(seen_urls)}] {url_info.get('title', '')}: {url}\n"

        synthesis_prompt = (
            f"## Task: Write a Comprehensive Research Report\n\n"
            f"### Research Query:\n{query}\n\n"
            f"### Report Structure (follow this TOC):\n{toc_text}\n\n"
            f"### Research Evidence (from specialist sub-agents):\n\n{briefs_text}\n\n"
            f"### Available Sources:\n{sources_text[:5000]}\n\n"
            f"### CONTENT SOURCING RULES (MANDATORY):\n"
            f"- Use ONLY facts, statistics, and claims from the Research Evidence above.\n"
            f"- Do NOT fabricate or invent any numerical data (percentages, revenue, population figures, dates) "
            f"that is not explicitly stated in the evidence briefs.\n"
            f"- Do NOT invent citations or reference numbers pointing to non-existent sources.\n"
            f"- When the evidence has data gaps, improve the analytical framing around the gap "
            f"rather than filling it with ungrounded estimates.\n"
            f"- You MAY add widely known public facts (e.g., country names, basic geography) "
            f"but present them without [N] citation.\n"
            f"- If evidence is insufficient for a section, explicitly state the limitation "
            f"rather than guessing.\n\n"
            f"### CITATION RULES (MANDATORY):\n"
            f"- **Every factual claim, statistic, and data point MUST have an inline [N] citation.**\n"
            f"  Example: '中国中产阶级约占人口的32.1%[8]，其中脆弱中产占38.2%[8]。'\n"
            f"- The [N] number must correspond to a source in the ## Sources section at the end.\n"
            f"- Place [N] immediately after the claim it supports, before the period.\n"
            f"- For claims supported by multiple sources, use [1][4][7] format.\n"
            f"- A report without inline [N] citations will be REJECTED.\n\n"
            f"### WRITING INSTRUCTIONS:\n"
            f"- Follow the TOC structure\n"
            f"- Target 5000-8000+ words\n"
            f"- Use flowing analytical paragraphs, NOT bullet lists\n"
            f"- Include Executive Summary, all main sections, Conclusion, and ## Sources\n"
            f"- The ## Sources section must list all cited [N] with full title and source name\n"
            f"- Integrate insights across perspectives (evidence + mechanisms + comparisons)\n"
            f"- Match the language of the research query\n"
            f"- The report must read as if written by a professional human researcher\n"
        )

        messages = [
            {"role": "system", "content": "You are an expert research report writer. "
             "Synthesize specialist research findings into comprehensive, well-cited reports."},
            {"role": "user", "content": synthesis_prompt},
        ]

        # Use rewriter config for synthesis (needs high max_tokens)
        max_tokens = self.config.models.rewriter.max_tokens or 65536

        async def _call():
            return await provider_chat(
                provider, messages,
                model=self._provider_config.model,
                max_tokens=max_tokens,
            )

        report = await retry_async(
            _call,
            config=self._retry_config,
            operation_name="Synthesis LLM call",
        )

        return report

    async def _map_reduce_briefs(self, briefs_text: str, query: str) -> str:
        """Map-Reduce: compress long briefs into condensed summaries.

        Map phase: Split briefs into chunks, summarize each chunk preserving key data.
        Reduce phase: Return concatenated summaries (to be used in synthesis).

        Preserves: specific numbers, named entities, URLs, comparison data, quotes.
        Removes: verbose explanations, repetition, filler text.
        """
        provider = create_provider(self._provider_config)

        # Split briefs by "## Brief N:" markers
        import re
        brief_sections = re.split(r'(?=## Brief \d+:)', briefs_text)
        brief_sections = [s.strip() for s in brief_sections if s.strip()]

        if not brief_sections:
            return briefs_text

        # Group into chunks of ~3 briefs each (target ~15K tokens per chunk)
        chunk_size = 3
        chunks = []
        for i in range(0, len(brief_sections), chunk_size):
            chunk = "\n\n".join(brief_sections[i:i + chunk_size])
            chunks.append(chunk)

        logger.info(
            "Map-Reduce: %d briefs → %d chunks for parallel summarization",
            len(brief_sections), len(chunks),
        )

        # Map phase: summarize each chunk in parallel
        map_prompt_template = (
            "You are a research evidence compressor. Condense the following research briefs "
            "into a DENSE summary that preserves:\n"
            "- ALL specific numbers, statistics, percentages, dollar amounts\n"
            "- ALL named entities (companies, people, products, places)\n"
            "- ALL URLs and citation references [N]\n"
            "- Key findings, comparisons, and conclusions\n"
            "- Direct quotes that support claims\n\n"
            "REMOVE: verbose explanations, repetitive statements, filler text.\n"
            "Target: ~40% of original length. Use the same language as the input.\n\n"
            f"Research context: {query[:200]}\n\n"
            "---\n\n"
            "{chunk_text}"
        )

        async def _summarize_chunk(chunk_text: str, idx: int) -> str:
            prompt = map_prompt_template.format(chunk_text=chunk_text)
            messages = [
                {"role": "system", "content": "You are a precise research evidence compressor."},
                {"role": "user", "content": prompt},
            ]

            async def _call():
                return await provider_chat(
                    provider, messages,
                    model=self._provider_config.model,
                    max_tokens=8192,
                )

            try:
                result = await retry_async(
                    _call,
                    config=RetryConfig(max_retries=3, initial_delay=1.0),
                    operation_name=f"Map-Reduce chunk {idx + 1}",
                )
                return result
            except Exception as e:
                logger.warning("Map-Reduce chunk %d failed: %s, using original", idx + 1, e)
                return chunk_text  # Fallback: use original chunk

        # Execute map phase (parallel for speed)
        import asyncio
        summaries = await asyncio.gather(
            *[_summarize_chunk(chunk, i) for i, chunk in enumerate(chunks)]
        )

        # Reduce phase: concatenate all summaries
        reduced_text = "\n\n---\n\n".join(summaries)

        # Verify compression was effective
        original_tokens = self._estimate_tokens(briefs_text)
        reduced_tokens = self._estimate_tokens(reduced_text)
        logger.info(
            "Map-Reduce compression: %d → %d tokens (%.0f%% reduction)",
            original_tokens, reduced_tokens,
            (1 - reduced_tokens / max(original_tokens, 1)) * 100,
        )

        return reduced_text

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Estimate token count for text.

        Uses conservative estimates:
        - Chinese: ~1 char ≈ 1 token (CJK characters)
        - English: ~1 token ≈ 3.5 chars
        - Mixed: weighted average based on CJK ratio
        """
        if not text:
            return 0
        cjk_count = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        total_chars = len(text)
        if total_chars == 0:
            return 0
        cjk_ratio = cjk_count / total_chars
        # Weighted: CJK tokens (1:1) + non-CJK tokens (3.5:1)
        non_cjk_chars = total_chars - cjk_count
        estimated = int(cjk_count + non_cjk_chars / 3.5)
        return estimated

    @staticmethod
    def _extract_key_findings(briefs_text: str, max_findings: int = 10) -> str:
        """Extract top-K key findings from briefs for slim rewrite context.

        Used in rewrite phase to provide reference without full brief text.
        """
        import re
        # Find all lines that contain numbers/statistics (likely key findings)
        findings = []
        for line in briefs_text.split('\n'):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            # Prioritize lines with numbers, percentages, or citation markers
            has_data = bool(re.search(r'\d+[%$€¥]|\[\d+\]|\d{4}年|\d+\.\d+', line))
            if has_data and len(line) > 30:
                findings.append(line)

        # Take top findings (deduplicated)
        seen = set()
        unique_findings = []
        for f in findings:
            key = f[:50]
            if key not in seen:
                seen.add(key)
                unique_findings.append(f)
            if len(unique_findings) >= max_findings:
                break

        if not unique_findings:
            return ""
        return "Key findings from research:\n" + "\n".join(f"• {f}" for f in unique_findings)

    @staticmethod
    def _format_all_briefs(briefs: list[dict]) -> str:
        """Format all briefs from all specialists into text."""
        if not briefs:
            return "(No briefs collected)"
        parts = []
        for i, b in enumerate(briefs, 1):
            parts.append(f"## Brief {i}: {b.get('title', 'Untitled')}")
            if b.get("target_section"):
                parts.append(f"Target: {b['target_section']}")
            parts.append(b.get("content", ""))
            parts.append("")
        return "\n\n".join(parts)

    async def _run_orchestrator(self, query: str) -> tuple[str, str]:
        """Run the Orchestrator as a tool-calling Agent with nudge-based validation.

        Implements AI-Q's middleware pattern:
        - After Agent produces a terminal response, validate it
        - If too short / truncated / missing Sources → inject a nudge message
          and continue the Agent loop (no extra Reviewer LLM call needed)
        - Up to MAX_NUDGES retries before falling through to RLCR

        Returns: (final_report, briefs_text_for_rewriter)
        """
        # Create tools
        tavily_key = self.config.tavily_api_key
        if not tavily_key:
            raise ValueError("TAVILY_API_KEY required for web search")

        search_budget = self.config.pipeline.search_budget if self.config.pipeline else 20
        registry, search_tool, brief_tool, progress_tool, plan_tool = create_research_tools(
            tavily_api_key=tavily_key,
            max_search_results=self.config.pipeline.search_max_results if self.config.pipeline else 5,
            search_depth="advanced",
            search_budget=search_budget,
            retry_config=RetryConfig(max_retries=3, initial_delay=1.0),
            enable_quality_filters=True,
        )

        # v0.3.2: Create custom hook with tool sanitization + coverage enforcement
        valid_tool_names = list(registry._tools.keys())
        tool_sanitizer = ToolNameSanitizer(valid_tool_names)
        coverage_enforcer = CoverageEnforcer(
            check_after_iterations=max(12, search_budget // 2),
            min_briefs_before_report=4,
            required_perspectives=4,
        )
        research_hook = ResearchAgentHook(
            tool_sanitizer=tool_sanitizer,
            coverage_enforcer=coverage_enforcer,
            brief_tool=brief_tool,
            plan_tool=plan_tool,
        )

        # Build system prompt with the research query injected
        system_prompt = ORCHESTRATOR_AGENT_PROMPT.format(
            search_budget=search_budget,
            min_report_words=5000,
            max_report_words=8000,
        )

        user_message = (
            f"## Research Task\n\n{query}\n\n"
            f"Begin by analyzing the task with `think`, then use `plan_research` to create "
            f"a structured TOC. Research each section using `web_search` or `multi_search` "
            f"(for parallel queries), save findings with `write_brief`, and finally output "
            f"your comprehensive report."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        # Create provider and run the Agent
        provider = create_provider(self._provider_config)
        runner = AgentRunner(provider)

        max_iters = self.config.pipeline.agent_max_iterations if self.config.pipeline else 30
        logger.info("Starting Orchestrator Agent (max %d iterations, budget %d searches)...", max_iters, search_budget)

        # --- Run with nudge loop (AI-Q ReportValidationMiddleware pattern) ---
        remaining_iters = max_iters

        result = await runner.run(AgentRunSpec(
            initial_messages=messages,
            tools=registry,
            model=self._provider_config.model,
            max_iterations=remaining_iters,
            max_tool_result_chars=16000,
            hook=research_hook,
            max_iterations_message=(
                "You have reached the maximum number of tool calls. "
                "Based on the research you have gathered so far, "
                "write the FINAL comprehensive report NOW. Include a ## Sources section with all URLs."
            ),
            temperature=self._provider_config.temperature,
            reasoning_effort=self._provider_config.effort,
        ))

        # Nudge loop: check terminal response, inject continuation if incomplete
        for nudge_attempt in range(self._nudge_validator.max_nudges):
            report = result.final_content or ""
            nudge_reason = self._nudge_validator.validate(report)

            if not nudge_reason:
                break  # Report is structurally OK

            logger.warning(
                "Report incomplete (nudge %d/%d): %s — injecting continuation",
                nudge_attempt + 1, self._nudge_validator.max_nudges, nudge_reason,
            )

            # Build nudge message
            nudge_msg = self._nudge_validator.build_nudge(nudge_reason, report)

            # Continue from where the Agent left off
            continued_messages = result.messages + [{"role": "user", "content": nudge_msg}]

            # Give fewer iterations for continuation (it should just write/fix)
            remaining_iters = min(10, max_iters // 3)

            result = await runner.run(AgentRunSpec(
                initial_messages=continued_messages,
                tools=registry,
                model=self._provider_config.model,
                max_iterations=remaining_iters,
                max_tool_result_chars=16000,
                hook=research_hook,
                max_iterations_message="Write the complete report NOW with all Sources.",
                temperature=self._provider_config.temperature,
                reasoning_effort=self._provider_config.effort,
            ))

        # --- End nudge loop ---

        report = result.final_content or ""
        briefs_text = brief_tool.get_briefs_text()
        search_count = search_tool._search_count

        logger.info(
            "Orchestrator finished: %d searches, %d briefs (%d rejected), report=%d chars",
            search_count,
            len(brief_tool.get_all_briefs()),
            brief_tool.rejections,
            len(report),
        )
        if tool_sanitizer.corrections_count > 0:
            logger.info("Tool name corrections: %d", tool_sanitizer.corrections_count)

        # Log remaining structural issues (will be handled by RLCR if needed)
        issues = self._structural_validator.detect_issues(report)
        if issues:
            logger.warning("Post-nudge structural issues remain: %s", issues)

        return report, briefs_text

    # ---- Kept for backward compat in tests ----
    def _needs_nudge(self, report: str) -> str:
        """Delegate to NudgeValidator (backward compat)."""
        return self._nudge_validator.validate(report)

    def _build_nudge_message(self, reason: str, current_report: str) -> str:
        """Delegate to NudgeValidator (backward compat)."""
        return self._nudge_validator.build_nudge(reason, current_report)

    def _detect_structural_issues(self, report: str) -> list[str]:
        """Delegate to StructuralValidator (backward compat)."""
        return self._structural_validator.detect_issues(report)

    async def _review(self, query: str, report: str) -> str:
        """Review the report for quality — acts as the RLCR Reviewer.

        P0: Wrapped with retry for API resilience.
        """
        provider = create_provider(self._reviewer_config)

        review_prompt = REVIEWER_PROMPT.format(
            query=query,
            report=report[:20000],  # Truncate for context
            min_words=5000,
        )

        messages = [
            {"role": "system", "content": "You are an expert research quality reviewer."},
            {"role": "user", "content": review_prompt},
        ]

        async def _call():
            return await provider_chat(
                provider, messages,
                model=self._reviewer_config.model,
                max_tokens=2000,
            )

        # Per-call timeout: 300s max for a single review call
        review_timeout = 300
        try:
            return await asyncio.wait_for(
                retry_async(
                    _call,
                    config=self._retry_config,
                    operation_name="Reviewer LLM call",
                ),
                timeout=review_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning("Review call timed out after %ds, forcing REVISION_NEEDED", review_timeout)
            return "REVISION_NEEDED (review timed out — keeping report as-is)"

    def _review_passes(self, review: str) -> bool:
        """Determine if the review indicates the report is acceptable."""
        review_lower = review.lower()
        pass_signals = ["approved", "pass", "acceptable", "satisfactory", "meets requirements"]
        fail_signals = ["reject", "insufficient", "fail", "missing critical", "major issues",
                       "revision_needed", "truncated", "incomplete", "missing sources"]

        pass_score = sum(1 for s in pass_signals if s in review_lower)
        fail_score = sum(1 for s in fail_signals if s in review_lower)

        return pass_score > fail_score

    async def _rewrite(self, query: str, report: str, review: str, briefs_text: str) -> str:
        """Rewrite the report using review feedback + key findings reference.

        v0.4 Context optimization:
        - Does NOT pass full briefs (would waste context on rewrite)
        - Instead passes: report + review + top-K key findings (data points)
        - This matches AI-Q's insight: rewriter needs review + report + evidence highlights
          (not raw research data)

        Safety: If rewrite is shorter than 90% of original, keep original (AI-Q pattern).
        """
        provider = create_provider(self._rewriter_config)

        # Extract key data points from briefs (slim context reference)
        key_findings = self._extract_key_findings(briefs_text, max_findings=15)
        evidence_context = key_findings if key_findings else briefs_text[:8000]

        rewrite_prompt = REWRITER_PROMPT.format(
            query=query,
            report=report,
            review_feedback=review,
            evidence_briefs=evidence_context,
            min_words=5000,
            max_words=8000,
        )

        messages = [
            {"role": "system", "content": "You are an expert research report editor."},
            {"role": "user", "content": rewrite_prompt},
        ]

        # Use max_tokens from rewriter model config (capped at 16384 for speed)
        # 16384 tokens ≈ 8000 Chinese characters — sufficient for a full research report.
        # 65536 caused 40+ minute generation times on minimax, leading to pipeline timeouts.
        rewriter_max_tokens = min(self.config.models.rewriter.max_tokens, 16384)

        async def _call():
            return await provider_chat(
                provider, messages,
                model=self._rewriter_config.model,
                max_tokens=rewriter_max_tokens,
            )

        # Per-call timeout: 600s max for a single rewrite call
        rewrite_timeout = 600
        try:
            rewritten = await asyncio.wait_for(
                retry_async(
                    _call,
                    config=self._retry_config,
                    operation_name="Rewriter LLM call",
                ),
                timeout=rewrite_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning("Rewrite call timed out after %ds, keeping original report", rewrite_timeout)
            return report

        # Safety fallback (AI-Q pattern): if rewrite is shorter than 90% of original, keep original
        min_ratio = getattr(self.config.rewrite, 'min_length_ratio', 0.9)
        if len(rewritten) < len(report) * min_ratio:
            logger.warning(
                "Rewrite too short (%d vs %d chars, ratio %.2f < %.2f), keeping original",
                len(rewritten), len(report),
                len(rewritten) / max(len(report), 1), min_ratio,
            )
            return report

        return rewritten


class ResearcherSubAgent:
    """A specialist sub-agent for focused research on a single topic.

    Used by the Ensemble pipeline to run multiple researchers in parallel,
    each with their own search budget and tool access.
    """

    def __init__(self, config: DeepResearchConfig, specialist_type: str = "generalist"):
        self.config = config
        self.specialist_type = specialist_type
        self._provider_config = ProviderConfig(
            model=config.models.researcher.model,
            api_key=config.models.researcher.api_key,
            api_base=config.models.researcher.api_base,
            effort=config.models.researcher.effort,
            temperature=config.models.researcher.temperature,
        )

    async def research(self, query: str, focus: str) -> str:
        """Run focused research on a specific aspect.

        This is a mini tool-calling agent — same architecture as the
        Orchestrator but with a narrower focus and smaller budget.
        """
        tavily_key = self.config.tavily_api_key
        registry, search_tool, brief_tool, progress_tool = create_research_tools(
            tavily_api_key=tavily_key,
            max_search_results=3,
            search_depth="advanced",
        )

        system_prompt = (
            f"You are a specialist {self.specialist_type} researcher. "
            f"Your focus area: {focus}\n\n"
            f"Research the topic thoroughly, save your findings as briefs, "
            f"then output a comprehensive research brief as your final response.\n"
            f"Search budget: 5 queries maximum."
        )

        user_msg = f"Research task: {query}\nFocus: {focus}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]

        provider = create_provider(self._provider_config)
        runner = AgentRunner(provider)

        result = await runner.run(AgentRunSpec(
            initial_messages=messages,
            tools=registry,
            model=self._provider_config.model,
            max_iterations=10,
            max_tool_result_chars=8000,
            hook=AgentHook(),
            max_iterations_message="Summarize all findings now.",
            temperature=self._provider_config.temperature,
            reasoning_effort=self._provider_config.effort,
        ))

        return result.final_content or "(No findings)"
