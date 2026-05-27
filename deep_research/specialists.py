"""Specialist Sub-Agents for parallel deep research.

v0.4: Multi-Agent Architecture
Each specialist is an independent AgentRunner with:
- Its own context window (no cross-contamination)
- Focused prompt for one research perspective
- Independent search budget
- Parallel execution via asyncio.gather

This closes the main gap with AI-Q's 6-Specialist architecture.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from nanobot.agent.runner import AgentRunner, AgentRunSpec
from nanobot.agent.hook import AgentHook

import sys
sys.path.insert(0, "/data/lkk/agent_imp/humanize-loop")
from humanize_loop.adapters.nanobot_bridge import (
    ProviderConfig,
    create_provider,
)

from .agent_tools import create_research_tools
from .middleware import RetryConfig

logger = logging.getLogger(__name__)


# =============================================================================
# Specialist Configuration
# =============================================================================

@dataclass
class SpecialistConfig:
    """Configuration for a single specialist sub-agent."""
    perspective: str  # e.g. "evidence", "mechanism", "comparison"
    sections: list[dict] = field(default_factory=list)  # Assigned sections from the plan
    search_budget: int = 8  # Independent budget per specialist
    max_iterations: int = 15  # Max tool calls per specialist
    max_results_per_search: int = 5


@dataclass
class SpecialistResult:
    """Result from a specialist sub-agent execution."""
    perspective: str
    briefs: list[dict]  # Collected briefs
    urls: list[dict]  # All URLs found
    search_count: int
    elapsed_seconds: float
    error: str | None = None


# =============================================================================
# Specialist Prompts
# =============================================================================

SPECIALIST_SYSTEM_PROMPT = """\
You are a focused research specialist with expertise in **{perspective_name}** analysis.

Your mission: Research the assigned sections thoroughly from your specialized perspective, \
save all findings as evidence briefs, then output a SUMMARY of your findings.

## Your Perspective: {perspective_name}
{perspective_description}

## Assigned Research Sections
{sections_text}

## Available Tools
1. **web_search(query)** — Search the web. Returns snippets and URLs.
2. **multi_search(queries)** — Execute 2-5 searches IN PARALLEL (much faster).
3. **think(thought)** — Record reasoning without action.
4. **write_brief(title, content, target_section)** — Save a research brief with findings.
5. **check_progress()** — See which sections have evidence.

## Workflow
1. Use `think` to analyze your assigned sections and plan queries
2. Execute targeted searches (use `multi_search` for parallel queries)
3. After every 2-3 searches, save findings with `write_brief`:
   - Include specific facts, statistics, quotes with [N] citations
   - Reference URLs for every claim
   - Target the appropriate section
4. Continue until all assigned sections have substantial evidence
5. Output a brief SUMMARY of what you found (the briefs are the real output)

## Critical Rules
- Search budget: {search_budget} queries — use them wisely
- Each brief must contain CONCRETE evidence (numbers, quotes, URLs) — not vague summaries
- Save briefs FREQUENTLY — they are your primary output
- Use {language} throughout
- Focus ONLY on your assigned sections and perspective
- Do NOT write a full report — just research and save briefs
"""

PERSPECTIVE_DESCRIPTIONS = {
    "evidence": (
        "Evidence & Data",
        "Find concrete facts, statistics, specific numbers from authoritative sources. "
        "Every claim needs measurable data — percentages, dollar amounts, counts, dates. "
        "Prefer primary sources (government data, peer-reviewed papers, industry reports)."
    ),
    "mechanism": (
        "Mechanisms & Causes",
        "Find WHY things happen — causal mechanisms, theoretical frameworks, underlying processes. "
        "Trace causal chains (A→B→C), identify feedback loops, distinguish correlation from causation. "
        "Seek expert explanations and established scientific models."
    ),
    "comparison": (
        "Comparisons & Benchmarks",
        "Find direct comparison data — X vs Y, benchmarks, rankings, trade-off analysis. "
        "Identify shared metrics for fair comparison, conditional rankings, and situations where "
        "each option excels. Preserve tabular data and structured comparisons."
    ),
    "critique": (
        "Critical Analysis & Limitations",
        "Find counterarguments, limitations, failure cases, and alternative perspectives. "
        "Search for criticism, skeptical viewpoints, methodology problems, edge cases. "
        "Document what could go wrong and where mainstream views break down."
    ),
    "horizon": (
        "Emerging Trends & Future Outlook",
        "Find the latest developments (last 6-12 months), inflection points, new signals. "
        "Track regulatory changes, technology shifts, expert predictions for next 2-5 years. "
        "Identify what's changing NOW that hasn't reached general awareness."
    ),
    "synthesis": (
        "Cross-cutting Synthesis",
        "Find patterns that span multiple dimensions — how evidence connects to mechanisms, "
        "how comparisons reveal trade-offs, how limitations shape future outlook. "
        "Look for meta-analyses, systematic reviews, and integrative frameworks."
    ),
}


def _detect_language(query: str) -> str:
    """Simple language detection — Chinese if mostly CJK characters."""
    cjk_count = sum(1 for c in query if '\u4e00' <= c <= '\u9fff')
    return "Chinese (中文)" if cjk_count > len(query) * 0.3 else "English"


# =============================================================================
# Specialist Runner
# =============================================================================

class SpecialistRunner:
    """Runs multiple specialist sub-agents in parallel.

    Each specialist gets:
    - Independent AgentRunner with its own context
    - Focused perspective prompt
    - Subset of sections to research
    - Independent search budget and tool registry
    """

    def __init__(
        self,
        provider_config: ProviderConfig,
        tavily_api_key: str,
        max_concurrent: int = 4,
    ):
        self._provider_config = provider_config
        self._tavily_key = tavily_api_key
        self._max_concurrent = max_concurrent

    async def run_specialists(
        self,
        plan: dict,
        query: str,
        specialist_configs: list[SpecialistConfig] | None = None,
    ) -> list[SpecialistResult]:
        """Run specialist sub-agents in parallel based on the research plan.

        If specialist_configs is None, auto-generates specialists from plan sections.
        """
        if specialist_configs is None:
            specialist_configs = self._auto_assign(plan)

        if not specialist_configs:
            logger.warning("No specialist configs generated from plan")
            return []

        language = _detect_language(query)
        logger.info(
            "Launching %d specialists (max %d concurrent): %s",
            len(specialist_configs),
            self._max_concurrent,
            [s.perspective for s in specialist_configs],
        )

        # Run with concurrency limit
        semaphore = asyncio.Semaphore(self._max_concurrent)

        async def _run_with_semaphore(config: SpecialistConfig) -> SpecialistResult:
            async with semaphore:
                return await self._run_single(config, query, language)

        results = await asyncio.gather(
            *[_run_with_semaphore(cfg) for cfg in specialist_configs],
            return_exceptions=True,
        )

        # Convert exceptions to error results
        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error("Specialist %s failed: %s", specialist_configs[i].perspective, result)
                final_results.append(SpecialistResult(
                    perspective=specialist_configs[i].perspective,
                    briefs=[],
                    urls=[],
                    search_count=0,
                    elapsed_seconds=0,
                    error=str(result),
                ))
            else:
                final_results.append(result)

        # Log summary
        total_briefs = sum(len(r.briefs) for r in final_results)
        total_urls = sum(len(r.urls) for r in final_results)
        total_searches = sum(r.search_count for r in final_results)
        logger.info(
            "Specialists complete: %d briefs, %d URLs, %d searches total",
            total_briefs, total_urls, total_searches,
        )
        return final_results

    async def _run_single(
        self,
        config: SpecialistConfig,
        query: str,
        language: str,
    ) -> SpecialistResult:
        """Run a single specialist sub-agent."""
        start = time.time()
        perspective = config.perspective

        # Get perspective name and description
        perspective_name, perspective_desc = PERSPECTIVE_DESCRIPTIONS.get(
            perspective, ("General Research", "Research all aspects thoroughly.")
        )

        # Format sections text
        sections_text = ""
        for i, section in enumerate(config.sections, 1):
            heading = section.get("heading", f"Section {i}")
            questions = section.get("research_questions", [])
            sections_text += f"\n### {i}. {heading}\n"
            for q in questions:
                sections_text += f"   - {q}\n"

        if not sections_text:
            sections_text = f"\nResearch the topic from a {perspective_name} perspective.\n"

        # Build system prompt
        system_prompt = SPECIALIST_SYSTEM_PROMPT.format(
            perspective_name=perspective_name,
            perspective_description=perspective_desc,
            sections_text=sections_text,
            search_budget=config.search_budget,
            language=language,
        )

        user_message = (
            f"## Research Task\n\n{query}\n\n"
            f"You are the **{perspective_name}** specialist. "
            f"Research your assigned sections thoroughly, save evidence briefs, "
            f"then summarize your key findings."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        # Create independent tools for this specialist
        registry, search_tool, brief_tool, progress_tool, plan_tool = create_research_tools(
            tavily_api_key=self._tavily_key,
            max_search_results=config.max_results_per_search,
            search_depth="advanced",
            search_budget=config.search_budget,
            retry_config=RetryConfig(max_retries=3, initial_delay=1.0),
            enable_quality_filters=True,
        )

        # Create provider and runner
        provider = create_provider(self._provider_config)
        runner = AgentRunner(provider)

        logger.info(
            "Specialist [%s] starting: %d sections, budget=%d, max_iters=%d",
            perspective_name, len(config.sections), config.search_budget, config.max_iterations,
        )

        try:
            # Task-level timeout per specialist (prevents single specialist from blocking)
            specialist_timeout = config.max_iterations * 30  # ~30s per iteration max
            specialist_timeout = max(180, min(specialist_timeout, 600))  # clamp: 3-10 min

            result = await asyncio.wait_for(
                runner.run(AgentRunSpec(
                    initial_messages=messages,
                    tools=registry,
                    model=self._provider_config.model,
                    max_iterations=config.max_iterations,
                    max_tool_result_chars=12000,
                    hook=AgentHook(),
                    max_iterations_message=(
                        f"You've reached the iteration limit. Save any remaining findings "
                        f"with write_brief, then output a summary of what you found."
                    ),
                    temperature=self._provider_config.temperature or 0.3,
                    reasoning_effort=self._provider_config.effort,
                )),
                timeout=specialist_timeout,
            )

            elapsed = time.time() - start
            briefs = brief_tool.get_all_briefs()
            urls = search_tool.get_all_urls()

            logger.info(
                "Specialist [%s] complete: %d briefs, %d searches, %.1fs",
                perspective_name, len(briefs), search_tool._search_count, elapsed,
            )

            return SpecialistResult(
                perspective=perspective,
                briefs=briefs,
                urls=urls,
                search_count=search_tool._search_count,
                elapsed_seconds=elapsed,
            )

        except asyncio.TimeoutError:
            elapsed = time.time() - start
            briefs = brief_tool.get_all_briefs()
            urls = search_tool.get_all_urls()
            logger.warning(
                "Specialist [%s] timed out after %.1fs (collected %d briefs before timeout)",
                perspective_name, elapsed, len(briefs),
            )
            return SpecialistResult(
                perspective=perspective,
                briefs=briefs,
                urls=urls,
                search_count=search_tool._search_count,
                elapsed_seconds=elapsed,
                error=f"Timed out after {elapsed:.0f}s",
            )

        except Exception as e:
            elapsed = time.time() - start
            logger.error("Specialist [%s] failed after %.1fs: %s", perspective_name, elapsed, e)
            # Return whatever briefs were collected before failure
            return SpecialistResult(
                perspective=perspective,
                briefs=brief_tool.get_all_briefs(),
                urls=search_tool.get_all_urls(),
                search_count=search_tool._search_count,
                elapsed_seconds=elapsed,
                error=str(e),
            )

    def _auto_assign(self, plan: dict) -> list[SpecialistConfig]:
        """Auto-generate specialist configs from a research plan.

        Groups plan sections by perspective and creates one specialist per perspective.
        """
        sections = plan.get("sections", [])
        if not sections:
            # No plan — create default specialists
            return [
                SpecialistConfig(perspective="evidence", search_budget=6, max_iterations=12),
                SpecialistConfig(perspective="mechanism", search_budget=5, max_iterations=10),
                SpecialistConfig(perspective="comparison", search_budget=5, max_iterations=10),
                SpecialistConfig(perspective="critique", search_budget=4, max_iterations=8),
                SpecialistConfig(perspective="horizon", search_budget=4, max_iterations=8),
            ]

        # Group sections by perspective
        perspective_sections: dict[str, list[dict]] = {}
        for section in sections:
            p = section.get("perspective", "evidence")
            perspective_sections.setdefault(p, []).append(section)

        # Create one specialist per perspective
        configs = []
        for perspective, p_sections in perspective_sections.items():
            # Budget proportional to number of sections (min 4, max 10)
            budget = min(10, max(4, len(p_sections) * 3))
            iters = min(20, max(8, len(p_sections) * 5))
            configs.append(SpecialistConfig(
                perspective=perspective,
                sections=p_sections,
                search_budget=budget,
                max_iterations=iters,
            ))

        # Ensure minimum perspective coverage — add missing perspectives
        existing = {c.perspective for c in configs}
        for p in ("evidence", "mechanism", "critique"):
            if p not in existing:
                configs.append(SpecialistConfig(
                    perspective=p,
                    sections=[],
                    search_budget=4,
                    max_iterations=8,
                ))

        return configs
