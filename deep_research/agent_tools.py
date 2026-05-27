"""Agent Tools — Custom tools for the Deep Research Agent.

Registers with nanobot's ToolRegistry so the Orchestrator Agent can
autonomously call them via function calling.

Tools:
- web_search: Search the web via Tavily (with retry + parallel support)
- multi_search: Execute multiple searches in parallel (P0)
- think: Record reasoning without taking action
- write_brief: Save a research brief for later synthesis
- check_progress: Check which sections are complete
- plan_research: Generate structured TOC after initial exploration (P1)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from nanobot.agent.tools.base import Tool
from nanobot.agent.tools.registry import ToolRegistry

from .middleware import RetryConfig, retry_async, BriefQualityValidator, SearchResultFilter

logger = logging.getLogger(__name__)


# =============================================================================
# Search Tools (P0: retry + parallel)
# =============================================================================

class WebSearchTool(Tool):
    """Web search via Tavily API — the Agent's primary information-gathering tool.

    Features (P0 upgrades):
    - Exponential backoff retry on API failures
    - Duplicate query prevention
    - Budget tracking with remaining count in output
    - URL rejection
    """

    _scopes = {"core", "subagent"}

    def __init__(
        self,
        tavily_api_key: str,
        max_results: int = 5,
        search_depth: str = "advanced",
        budget: int = 20,
        retry_config: RetryConfig | None = None,
        result_filter: SearchResultFilter | None = None,
    ):
        self._api_key = tavily_api_key
        self._max_results = max_results
        self._search_depth = search_depth
        self._budget = budget
        self._retry_config = retry_config or RetryConfig(max_retries=3, initial_delay=1.0)
        self._search_count = 0
        self._search_history: list[str] = []
        self._all_urls: list[dict] = []  # Track all found URLs for Sources
        self._result_filter = result_filter

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "Search the web for information. Returns snippets and URLs from relevant pages. "
            "Use natural language queries (NOT URLs). Each call costs 1 budget unit. "
            "NEVER repeat a query you already made. "
            "For multiple independent searches, prefer 'multi_search' to run them in parallel."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query. Must be self-contained and NOT a URL.",
                },
            },
            "required": ["query"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, query: str = "", **kwargs) -> str:
        """Execute a web search with retry."""
        if not query:
            return "Error: query parameter is required."

        if query.startswith("http://") or query.startswith("https://"):
            return (
                "Error: Do NOT pass URLs as search queries. "
                "Use natural language keywords instead."
            )

        if query in self._search_history:
            return (
                f"Error: You already searched for '{query}'. "
                "Do NOT repeat searches. Use the results you already have, "
                "or try a DIFFERENT query."
            )

        if self._search_count >= self._budget:
            return (
                f"Error: Search budget exhausted ({self._budget}/{self._budget} used). "
                "You must write the report using the evidence you have already gathered."
            )

        self._search_history.append(query)
        self._search_count += 1

        try:
            results = await self._do_search(query)
            return self._format_results(query, results)
        except Exception as e:
            logger.error("Web search failed after retries: %s", e)
            return f"Search failed: {str(e)[:200]}. Proceed with available information."

    async def _do_search(self, query: str) -> list[dict]:
        """Execute Tavily API call with retry."""
        import httpx

        async def _call():
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": self._api_key,
                        "query": query,
                        "max_results": self._max_results,
                        "search_depth": self._search_depth,
                        "include_raw_content": False,
                    },
                )
                resp.raise_for_status()
                return resp.json().get("results", [])

        return await retry_async(
            _call,
            config=self._retry_config,
            operation_name=f"web_search({query[:50]})",
        )

    def _format_results(self, query: str, results: list[dict]) -> str:
        """Format search results for the Agent, with relevance filtering."""
        if not results:
            return f"No results found for: {query}"

        # Apply relevance filter if available
        if self._result_filter:
            results = self._result_filter.filter_results(results, query)
            if not results:
                return f"No relevant results found for: {query}. Try different keywords."

        parts = [f"## Search Results for: {query}\n"]
        for i, item in enumerate(results, 1):
            title = item.get('title', 'Untitled')
            url = item.get('url', '')
            content = item.get('content', '')
            score = item.get('_relevance_score', None)
            warning = item.get('_warning', '')

            # Relevance indicator (only when filter is active)
            indicator = ""
            if score is not None:
                if score >= 0.6:
                    indicator = "🟢 "
                elif score >= 0.3:
                    indicator = "🟡 "
                else:
                    indicator = "🔴 "

            parts.append(f"[{i}] {indicator}**{title}**")
            parts.append(f"    URL: {url}")
            if warning:
                parts.append(f"    {warning}")
            parts.append(f"    {content}")
            parts.append("")
            # Track URL for sources
            self._all_urls.append({"title": title, "url": url, "query": query})

        remaining = self._budget - self._search_count
        parts.append(f"\n_Search {self._search_count}/{self._budget} complete. {remaining} searches remaining._")
        return "\n".join(parts)

    def get_all_urls(self) -> list[dict]:
        """Get all URLs found across all searches (for Sources section)."""
        return self._all_urls


class MultiSearchTool(Tool):
    """Execute multiple web searches in parallel (P0: search parallelization).

    This allows the Agent to batch multiple independent queries into one
    tool call, executing them concurrently for significantly faster research.
    """

    _scopes = {"core", "subagent"}

    def __init__(self, search_tool: WebSearchTool):
        self._search_tool = search_tool

    @property
    def name(self) -> str:
        return "multi_search"

    @property
    def description(self) -> str:
        return (
            "Execute 2-5 web searches IN PARALLEL. Much faster than sequential web_search calls. "
            "Use this when you need to research multiple independent aspects simultaneously. "
            "Each query costs 1 budget unit. Queries must be independent (not based on prior results)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of 2-5 independent search queries to execute in parallel.",
                    "minItems": 2,
                    "maxItems": 5,
                },
            },
            "required": ["queries"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, queries: list[str] | str = "", **kwargs) -> str:
        """Execute multiple searches in parallel."""
        # Handle string input (JSON array)
        if isinstance(queries, str):
            try:
                queries = json.loads(queries)
            except (json.JSONDecodeError, TypeError):
                return "Error: 'queries' must be an array of search query strings."

        if not queries or not isinstance(queries, list):
            return "Error: 'queries' must be a non-empty array of search query strings."

        if len(queries) > 5:
            queries = queries[:5]  # Cap at 5

        # Execute all searches concurrently
        tasks = [self._search_tool.execute(query=q) for q in queries]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Combine results
        parts = [f"## Parallel Search Results ({len(queries)} queries)\n"]
        for i, (query, result) in enumerate(zip(queries, results), 1):
            parts.append(f"### Query {i}: {query}")
            if isinstance(result, Exception):
                parts.append(f"Error: {result}")
            else:
                parts.append(result)
            parts.append("")

        return "\n".join(parts)


class ThinkTool(Tool):
    """Think tool — lets the Agent reason through decisions without taking action."""

    _scopes = {"core", "subagent"}

    @property
    def name(self) -> str:
        return "think"

    @property
    def description(self) -> str:
        return (
            "Use this to reason through complex decisions, verify constraints, "
            "plan next steps, or analyze findings before acting. "
            "Records your thought without taking any external action."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "thought": {
                    "type": "string",
                    "description": "Your reasoning, analysis, constraint verification, or planning.",
                },
            },
            "required": ["thought"],
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, thought: str = "", **kwargs) -> str:
        logger.info("Agent thinking: %s", thought[:150])
        return "Thought recorded. Continue with your next action."


class WriteBriefTool(Tool):
    """Save a research brief — accumulates evidence for report writing.

    v0.3.1: Validates brief quality before accepting:
    - Minimum substantive length (200+ chars)
    - Evidence presence (citations, numbers, URLs)
    - Deduplication (rejects >70% overlap with existing briefs)
    """

    _scopes = {"core", "subagent"}

    def __init__(self, quality_validator: BriefQualityValidator | None = None):
        self._briefs: list[dict] = []
        self._validator = quality_validator  # None = no validation (disabled)
        self._rejections = 0

    @property
    def name(self) -> str:
        return "write_brief"

    @property
    def description(self) -> str:
        return (
            "Save a research brief with findings from your research. "
            "Use this after synthesizing search results into a coherent brief. "
            "The brief will be available when writing the final report."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Brief title (e.g., 'Market Size Data', 'Regulatory Framework')",
                },
                "content": {
                    "type": "string",
                    "description": "The research brief content with findings and citations.",
                },
                "target_section": {
                    "type": "string",
                    "description": "Which report section this brief feeds into.",
                },
            },
            "required": ["title", "content"],
        }

    async def execute(self, title: str = "", content: str = "", target_section: str = "", **kwargs) -> str:
        # v0.3.2: Quality validation before accepting (when validator is set)
        if self._validator:
            is_valid, feedback = self._validator.validate(title, content, self._briefs)
            if not is_valid:
                self._rejections += 1
                logger.warning("Brief rejected (%d total): %s", self._rejections, feedback)
                return f"❌ BRIEF REJECTED: {feedback}"

        self._briefs.append({
            "title": title,
            "content": content,
            "target_section": target_section,
        })
        logger.info("Brief saved: %s (%d chars) → %s", title, len(content), target_section)
        return f"✅ Brief '{title}' saved ({len(content)} chars). Total briefs: {len(self._briefs)}"

    @property
    def rejections(self) -> int:
        return self._rejections

    def get_all_briefs(self) -> list[dict]:
        return self._briefs

    def get_briefs_text(self) -> str:
        """Get all briefs as formatted text."""
        if not self._briefs:
            return "(No briefs saved yet)"
        parts = []
        for i, b in enumerate(self._briefs, 1):
            parts.append(f"## Brief {i}: {b['title']}")
            if b.get("target_section"):
                parts.append(f"Target: {b['target_section']}")
            parts.append(b["content"])
            parts.append("")
        return "\n\n".join(parts)


class CheckProgressTool(Tool):
    """Check research progress — which sections have evidence, which have gaps."""

    _scopes = {"core", "subagent"}

    def __init__(self, brief_tool: WriteBriefTool, toc: list[str] = None):
        self._brief_tool = brief_tool
        self._toc = toc or []

    @property
    def name(self) -> str:
        return "check_progress"

    @property
    def description(self) -> str:
        return (
            "Check which TOC sections have research briefs and which still need evidence. "
            "Use this to identify gaps before writing the final report."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {},
        }

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, **kwargs) -> str:
        briefs = self._brief_tool.get_all_briefs()
        covered_sections = set()
        for b in briefs:
            if b.get("target_section"):
                covered_sections.add(b["target_section"].lower())

        lines = [f"## Research Progress\n"]
        lines.append(f"Total briefs: {len(briefs)}")
        lines.append(f"Total brief content: ~{sum(len(b['content']) for b in briefs)} chars\n")

        # v0.3.2: Strong coverage warnings
        min_briefs = 4
        if len(briefs) < min_briefs:
            lines.append(
                f"⚠️ **INSUFFICIENT EVIDENCE**: Only {len(briefs)}/{min_briefs} minimum briefs saved. "
                f"You MUST continue searching and saving more evidence before writing the report. "
                f"A report with too few sources will be REJECTED by the reviewer."
            )
            lines.append("")

        if self._toc:
            lines.append("### TOC Coverage:")
            gaps = []
            for section in self._toc:
                status = "✅" if section.lower() in covered_sections else "❌ NEEDS RESEARCH"
                lines.append(f"  {status} {section}")
                if section.lower() not in covered_sections:
                    gaps.append(section)

            if gaps:
                lines.append(f"\n⚠️ **{len(gaps)} sections have NO evidence**:")
                for g in gaps[:5]:
                    lines.append(f"  → Search for: {g}")
                lines.append("  You MUST research these sections before writing the report.")

            # Perspective coverage
            lines.append("\n### Perspective Coverage:")
            perspectives = [
                ("evidence", "Evidence & Data"),
                ("mechanism", "Mechanisms & Causes"),
                ("comparison", "Comparisons & Benchmarks"),
                ("critique", "Critical Analysis & Limitations"),
                ("horizon", "Emerging Trends & Future"),
                ("synthesis", "Cross-cutting Synthesis"),
            ]
            brief_text = " ".join(b.get("content", "") + " " + b.get("title", "") for b in briefs).lower()
            perspective_gaps = []
            for key, label in perspectives:
                has_it = key in brief_text or any(key in b.get("target_section", "").lower() for b in briefs)
                status = "✅" if has_it else "❌ GAP"
                lines.append(f"  {status} {label}")
                if not has_it:
                    perspective_gaps.append(label)

            if len(perspective_gaps) >= 3:
                lines.append(
                    f"\n⚠️ **{len(perspective_gaps)}/6 perspectives missing!** "
                    f"Your report needs diverse angles. Search specifically for: "
                    f"{', '.join(perspective_gaps[:3])}"
                )
        else:
            lines.append("### Briefs by section:")
            for b in briefs:
                lines.append(f"  - {b['title']} → {b.get('target_section', '(unassigned)')}")

        return "\n".join(lines)

    def set_toc(self, toc: list[str]):
        """Update the TOC for progress checking."""
        self._toc = toc


# =============================================================================
# P1: Plan Research Tool
# =============================================================================

class PlanResearchTool(Tool):
    """Generate a structured research plan / TOC after initial exploration (P1).

    This tool helps the Agent organize its research by:
    1. Taking initial findings and the query
    2. Producing a structured TOC with research questions per section
    3. Updating the CheckProgressTool with the new TOC

    Like AI-Q's Scout+Architect but as a single lightweight tool call.
    """

    _scopes = {"core", "subagent"}

    def __init__(self, progress_tool: CheckProgressTool):
        self._progress_tool = progress_tool
        self._plan: dict | None = None

    @property
    def name(self) -> str:
        return "plan_research"

    @property
    def description(self) -> str:
        return (
            "Create a structured research plan after initial exploration. "
            "Call this AFTER 2-3 initial searches to organize your approach. "
            "Input: a JSON object with 'title' and 'sections' (array of section objects). "
            "Each section: {\"heading\": \"...\", \"research_questions\": [\"...\"], \"perspective\": \"...\"}. "
            "Perspective must be one of: evidence, mechanism, comparison, critique, horizon, synthesis."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Report title",
                },
                "sections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "heading": {"type": "string", "description": "Section heading (## level)"},
                            "research_questions": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Key questions this section must answer",
                            },
                            "perspective": {
                                "type": "string",
                                "description": "Research perspective: evidence/mechanism/comparison/critique/horizon/synthesis",
                            },
                        },
                    },
                    "description": "Ordered list of report sections with their research needs",
                },
            },
            "required": ["title", "sections"],
        }

    async def execute(self, title: str = "", sections: list | str = "", **kwargs) -> str:
        # Handle JSON string input
        if isinstance(sections, str):
            try:
                sections = json.loads(sections)
            except (json.JSONDecodeError, TypeError):
                return "Error: 'sections' must be a valid JSON array of section objects."

        if not sections or not isinstance(sections, list):
            return "Error: 'sections' must be a non-empty array."

        # Store the plan
        self._plan = {"title": title, "sections": sections}

        # Update the progress tool with TOC headings
        toc_headings = [s.get("heading", "") for s in sections if s.get("heading")]
        self._progress_tool.set_toc(toc_headings)

        # Format response with the plan + recommended search queries
        lines = [f"## Research Plan: {title}\n"]
        lines.append(f"Total sections: {len(sections)}\n")

        total_questions = 0
        perspectives_used = set()
        for i, section in enumerate(sections, 1):
            heading = section.get("heading", f"Section {i}")
            perspective = section.get("perspective", "evidence")
            questions = section.get("research_questions", [])
            total_questions += len(questions)
            perspectives_used.add(perspective)

            lines.append(f"### {i}. {heading} [{perspective}]")
            for q in questions:
                lines.append(f"   - {q}")
            lines.append("")

        # Coverage analysis
        all_perspectives = {"evidence", "mechanism", "comparison", "critique", "horizon", "synthesis"}
        missing = all_perspectives - perspectives_used
        lines.append(f"\n**Plan Statistics:**")
        lines.append(f"- Sections: {len(sections)}")
        lines.append(f"- Research questions: {total_questions}")
        lines.append(f"- Perspectives covered: {', '.join(sorted(perspectives_used))}")
        if missing:
            lines.append(f"- ⚠️ Missing perspectives: {', '.join(sorted(missing))}")
            lines.append(f"  Consider adding sections for: {', '.join(sorted(missing))}")

        lines.append(f"\nPlan saved. Use `check_progress` to track coverage as you research.")
        logger.info("Research plan created: %s (%d sections, %d questions)", title, len(sections), total_questions)
        return "\n".join(lines)

    def get_plan(self) -> dict | None:
        return self._plan


def create_research_tools(
    tavily_api_key: str,
    max_search_results: int = 5,
    search_depth: str = "advanced",
    search_budget: int = 20,
    retry_config: RetryConfig | None = None,
    enable_quality_filters: bool = True,
) -> tuple[ToolRegistry, WebSearchTool, WriteBriefTool, CheckProgressTool, PlanResearchTool]:
    """Create and register all research tools.

    Args:
        enable_quality_filters: When True, enables v0.3.2 quality enhancements:
            - SearchResultFilter for relevance scoring
            - BriefQualityValidator for content validation

    Returns:
        (registry, search_tool, brief_tool, progress_tool, plan_tool)
    """
    registry = ToolRegistry()

    # v0.3.2: Instantiate quality components
    result_filter = SearchResultFilter() if enable_quality_filters else None
    brief_validator = BriefQualityValidator() if enable_quality_filters else None

    search_tool = WebSearchTool(
        tavily_api_key=tavily_api_key,
        max_results=max_search_results,
        search_depth=search_depth,
        budget=search_budget,
        retry_config=retry_config,
        result_filter=result_filter,
    )
    multi_search_tool = MultiSearchTool(search_tool)
    think_tool = ThinkTool()
    brief_tool = WriteBriefTool(quality_validator=brief_validator)
    progress_tool = CheckProgressTool(brief_tool)
    plan_tool = PlanResearchTool(progress_tool)

    registry.register(search_tool)
    registry.register(multi_search_tool)
    registry.register(think_tool)
    registry.register(brief_tool)
    registry.register(progress_tool)
    registry.register(plan_tool)

    return registry, search_tool, brief_tool, progress_tool, plan_tool
