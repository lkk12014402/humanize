"""Planner module: Scout + Architect two-phase planning.

Built on humanize-loop's provider_chat for LLM calls.

Scout: Broad web search to discover the information landscape.
Architect: Design a structured research plan (TOC + research queries).
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Import humanize-loop's provider
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "humanize-loop"))
from humanize_loop.adapters.nanobot_bridge import provider_chat

from .config import PipelineConfig
from .llm import LLMClient
from .web_search import TavilySearch

logger = logging.getLogger(__name__)

SCOUT_PROMPT = """\
You are a research scout. Your job is to conduct broad exploratory searches to map the information \
landscape for a research query.

Current date: {current_date}

## Your Task
Given a research query, perform 3-5 strategic web searches to discover:
1. What major subtopics exist within this domain
2. What authoritative sources are available (government, academic, industry)
3. What recent developments or controversies exist
4. What data/statistics are publicly available
5. What geographic or temporal scope is relevant

## Search Strategy
- Start broad, then probe specific angles you discover
- Search in the same language as the query (if Chinese, search in Chinese AND English)
- Look for both established knowledge and cutting-edge developments
- Identify gaps — what questions remain hard to answer?

## Output Format
Produce a structured landscape report:

# Information Landscape

## Key Subtopics Identified
- [List each major subtopic with 1-2 sentence description]

## Available Sources
- [Type]: [Description of what's available]

## Recent Developments
- [Key developments from the last 1-2 years]

## Data Availability
- [What quantitative data exists and where]

## Potential Gaps
- [What information may be hard to find]

## Recommended Research Angles
- [Suggest 5-8 specific research questions that would produce a comprehensive report]
"""

ARCHITECT_PROMPT = """\
You are a research architect. Based on a scout's landscape report, design a comprehensive \
research plan that will produce a high-quality deep research report.

Current date: {current_date}

## Your Task
Design:
1. A Table of Contents (TOC) for the final report
2. Specific research queries for each section
3. Which specialist type should handle each query
4. Quality constraints the report must satisfy

## Specialist Types Available
- **evidence-gatherer**: Facts, statistics, specific numbers from authoritative sources
- **mechanism-explorer**: Causal explanations, "why/how", theoretical frameworks
- **comparator**: Head-to-head comparisons, benchmarks, rankings, trade-off analysis
- **critic**: Counterarguments, limitations, failure cases, alternative perspectives
- **horizon-scanner**: Recent trends, emerging developments, future predictions

## Output Format (MUST follow this JSON structure exactly)

```json
{{
  "title": "Report title",
  "toc": [
    {{"section": "Executive Summary", "level": 1}},
    {{"section": "Section Name", "level": 2}},
    {{"section": "Subsection Name", "level": 3}}
  ],
  "research_queries": [
    {{
      "query": "Specific research question",
      "target_section": "Which TOC section this feeds into",
      "specialist": "evidence-gatherer|mechanism-explorer|comparator|critic|horizon-scanner",
      "priority": "high|medium|low",
      "search_language": "en|zh|both"
    }}
  ],
  "constraints": {{
    "min_length_words": 5000,
    "must_include": ["quantitative data", "case studies", "future outlook"],
    "language": "same as query",
    "citation_style": "inline [N] format"
  }}
}}
```

## Guidelines
- Design 8-15 research queries that together cover the full TOC
- Ensure diversity: mix evidence, mechanisms, comparisons, and critiques
- Front-load high-priority queries (they get executed first)
- For Chinese queries, include some English-language searches for international perspective
- The report should be comprehensive (5000+ words) with 5+ major sections
"""


@dataclass
class ResearchPlan:
    """Structured research plan produced by the Architect."""
    title: str = ""
    toc: list[dict] = field(default_factory=list)
    research_queries: list[dict] = field(default_factory=list)
    constraints: dict = field(default_factory=dict)
    scout_report: str = ""


class Planner:
    """Two-phase planner: Scout discovers landscape, Architect designs plan."""

    def __init__(
        self,
        llm: LLMClient,
        search: TavilySearch,
        config: PipelineConfig,
    ):
        self.llm = llm
        self.search = search
        self.config = config

    async def run(self, query: str, current_date: str) -> ResearchPlan:
        """Execute the full planning phase.

        Args:
            query: User's research question.
            current_date: Current date string for prompts.

        Returns:
            A structured ResearchPlan.
        """
        logger.info("=== Planning Phase ===")

        # Phase 1: Scout
        scout_report = await self._run_scout(query, current_date)

        # Phase 2: Architect
        plan = await self._run_architect(query, scout_report, current_date)
        plan.scout_report = scout_report

        logger.info(
            "Plan complete: %d TOC items, %d research queries",
            len(plan.toc), len(plan.research_queries),
        )
        return plan

    async def _run_scout(self, query: str, current_date: str) -> str:
        """Phase 1: Broad exploratory search to map the landscape."""
        logger.info("Scout: Exploring information landscape...")

        # Perform initial searches
        search_queries = await self._generate_scout_searches(query)
        all_results = []

        for sq in search_queries[:5]:  # Cap at 5 searches
            results = await self.search.search(sq)
            formatted = self.search.format_results(results)
            all_results.append(f"### Search: {sq}\n{formatted}")

        # Synthesize into landscape report
        search_context = "\n\n".join(all_results)
        messages = [
            {"role": "system", "content": SCOUT_PROMPT.format(current_date=current_date)},
            {"role": "user", "content": (
                f"Research Query: {query}\n\n"
                f"## Search Results\n{search_context}\n\n"
                "Based on these search results, produce a comprehensive information landscape report."
            )},
        ]

        report = await self.llm.chat(messages)
        logger.info("Scout report: %d chars", len(report))
        return report

    async def _generate_scout_searches(self, query: str) -> list[str]:
        """Generate diverse search queries for the scout phase."""
        messages = [
            {"role": "system", "content": (
                "Generate 4-5 diverse web search queries to explore the information landscape "
                "for the given research topic. Return ONLY the queries, one per line. "
                "Include both broad and specific queries. If the topic is in Chinese, "
                "include searches in both Chinese and English."
            )},
            {"role": "user", "content": query},
        ]

        response = await self.llm.chat(messages, max_tokens=500)
        queries = [q.strip().strip("-•*") for q in response.strip().split("\n") if q.strip()]
        return queries[:5]

    async def _run_architect(self, query: str, scout_report: str, current_date: str) -> ResearchPlan:
        """Phase 2: Design the research plan based on scout findings."""
        logger.info("Architect: Designing research plan...")

        messages = [
            {"role": "system", "content": ARCHITECT_PROMPT.format(current_date=current_date)},
            {"role": "user", "content": (
                f"## Original Research Query\n{query}\n\n"
                f"## Scout's Landscape Report\n{scout_report}\n\n"
                "Design a comprehensive research plan for this query."
            )},
        ]

        response = await self.llm.chat(messages, max_tokens=4096)

        # Parse JSON from response
        plan = self._parse_plan(response)
        return plan

    def _parse_plan(self, response: str) -> ResearchPlan:
        """Parse the architect's JSON response into a ResearchPlan."""
        import json

        plan = ResearchPlan()

        # Extract JSON block from response
        json_str = ""
        if "```json" in response:
            start = response.index("```json") + 7
            end = response.index("```", start)
            json_str = response[start:end].strip()
        elif "```" in response:
            start = response.index("```") + 3
            end = response.index("```", start)
            json_str = response[start:end].strip()
        else:
            # Try parsing the entire response as JSON
            json_str = response.strip()

        try:
            data = json.loads(json_str)
            plan.title = data.get("title", "Research Report")
            plan.toc = data.get("toc", [])
            plan.research_queries = data.get("research_queries", [])
            plan.constraints = data.get("constraints", {})
        except json.JSONDecodeError as e:
            logger.warning("Failed to parse plan JSON: %s. Using fallback.", e)
            # Fallback: create a basic plan
            plan.title = "Research Report"
            plan.toc = [
                {"section": "Executive Summary", "level": 1},
                {"section": "Background and Context", "level": 2},
                {"section": "Key Findings", "level": 2},
                {"section": "Analysis", "level": 2},
                {"section": "Future Outlook", "level": 2},
                {"section": "Conclusion", "level": 2},
            ]
            plan.research_queries = [
                {"query": f"{response[:200]}", "specialist": "evidence-gatherer", "priority": "high"},
            ]
            plan.constraints = {"min_length_words": 5000, "language": "auto"}

        return plan
