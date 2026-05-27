"""Writer module: Produces the final research report from briefs.

Takes the research plan and specialist briefs, then writes a cohesive
long-form report following the TOC structure.
"""

from __future__ import annotations

import logging
from .config import PipelineConfig
from .llm import LLMClient
from .planner import ResearchPlan
from .researcher import ResearchBrief

logger = logging.getLogger(__name__)

WRITER_PROMPT = """\
You are a senior research writer. You produce long-form, publication-quality research reports.

Current date: {current_date}

## Your Task
Write a comprehensive research report based on:
1. The user's original research question
2. A structured research plan (with TOC)
3. Research briefs from specialist researchers

## Writing Guidelines

### Structure
- Follow the TOC provided in the research plan
- Each major section should have 600-1500 words
- Include an executive summary (200-400 words) at the beginning
- End with a conclusion that ties back to the research question

### Style
- Write in flowing analytical paragraphs, NOT bullet-point lists
- Each paragraph develops a single idea with evidence and context
- Use third person/impersonal voice — NO "I searched" or "My analysis"
- NO meta-commentary like "This section covers..." — just present content
- Use bullets ONLY for: comparative lists (3+ items), tables, or enumerated steps

### Citations
- Use inline [N] format: "According to recent data [1], the market grew by 15%..."
- Every factual claim needs a citation
- End with a ## Sources section listing all cited sources as [N] Title: URL
- Consolidate duplicate sources (same URL) into one citation number

### Quality Requirements
- Quantify claims wherever possible — prefer "grew 23% YoY" over "grew significantly"
- Include specific dates, names, figures, and named entities
- Cross-reference findings across specialist briefs for novel insights
- Surface tensions and contradictions in the evidence
- Explain mechanisms — don't just state facts, explain WHY

### Language
- Match the language of the original query
- If query is in Chinese, write the entire report in Chinese
- Technical terms can remain in English with Chinese explanation

### Length Target
- Minimum 5000 words for the full report
- Aim for 6000-10000 words for comprehensive coverage
"""


class Writer:
    """Writes cohesive long-form research reports from structured briefs."""

    def __init__(self, llm: LLMClient, config: PipelineConfig):
        self.llm = llm
        self.config = config

    async def write(
        self,
        query: str,
        plan: ResearchPlan,
        briefs: list[ResearchBrief],
        current_date: str,
    ) -> str:
        """Write the full research report.

        Args:
            query: Original research question.
            plan: Structured research plan with TOC.
            briefs: Research briefs from specialists.
            current_date: Current date for the prompt.

        Returns:
            Complete research report in markdown.
        """
        logger.info("=== Writing Phase ===")

        # Organize briefs by target section
        briefs_text = self._format_briefs(briefs)
        toc_text = self._format_toc(plan)
        constraints_text = self._format_constraints(plan)

        messages = [
            {"role": "system", "content": WRITER_PROMPT.format(current_date=current_date)},
            {"role": "user", "content": (
                f"## Original Research Question\n{query}\n\n"
                f"## Research Plan\n### Title: {plan.title}\n\n"
                f"### Table of Contents\n{toc_text}\n\n"
                f"### Quality Constraints\n{constraints_text}\n\n"
                f"## Research Briefs from Specialists\n{briefs_text}\n\n"
                "Now write the complete research report following the TOC structure. "
                "Ensure comprehensive coverage of all sections. "
                "The report should be at least 5000 words."
            )},
        ]

        report = await self.llm.chat(messages)

        # Validate minimum length
        if len(report) < self.config.min_report_length:
            logger.warning(
                "Report too short (%d chars < %d min). Requesting expansion.",
                len(report), self.config.min_report_length,
            )
            report = await self._expand_report(query, plan, briefs_text, report)

        logger.info("Report written: %d chars, ~%d words", len(report), len(report.split()))
        return report

    async def _expand_report(
        self, query: str, plan: ResearchPlan, briefs_text: str, short_report: str
    ) -> str:
        """Expand a too-short report by requesting more detail."""
        messages = [
            {"role": "system", "content": (
                "The following research report is too short. Expand it significantly by:\n"
                "1. Adding more detail from the research briefs\n"
                "2. Elaborating on mechanisms and explanations\n"
                "3. Adding more quantitative evidence\n"
                "4. Expanding the analysis sections\n"
                "5. Strengthening the conclusion\n\n"
                "Return the COMPLETE expanded report (not just additions)."
            )},
            {"role": "user", "content": (
                f"## Original Question\n{query}\n\n"
                f"## Available Evidence\n{briefs_text}\n\n"
                f"## Current (Too Short) Report\n{short_report}\n\n"
                "Expand this into a comprehensive report of at least 5000 words."
            )},
        ]
        return await self.llm.chat(messages)

    def _format_briefs(self, briefs: list[ResearchBrief]) -> str:
        """Format research briefs into a structured text block."""
        parts = []
        for i, brief in enumerate(briefs, 1):
            parts.append(
                f"### Brief {i}: [{brief.specialist}] → {brief.target_section}\n"
                f"**Research Question**: {brief.query}\n"
                f"**Searches Conducted**: {brief.search_count}\n\n"
                f"{brief.content}\n"
            )
        return "\n---\n\n".join(parts)

    def _format_toc(self, plan: ResearchPlan) -> str:
        """Format the TOC for the prompt."""
        lines = []
        for item in plan.toc:
            indent = "  " * (item.get("level", 1) - 1)
            lines.append(f"{indent}- {item.get('section', '')}")
        return "\n".join(lines)

    def _format_constraints(self, plan: ResearchPlan) -> str:
        """Format constraints for the prompt."""
        if not plan.constraints:
            return "- Minimum 5000 words\n- Include citations\n- Match query language"

        lines = []
        for k, v in plan.constraints.items():
            if isinstance(v, list):
                lines.append(f"- {k}: {', '.join(v)}")
            else:
                lines.append(f"- {k}: {v}")
        return "\n".join(lines)
