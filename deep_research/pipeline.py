"""Pipeline module: Single research pipeline orchestration.

Coordinates the full research flow: Plan → Research → Write → Review → Rewrite.

Architecture follows humanize-loop's RLCR (Implement → Review → Loop) pattern:
- "Implementer" role = Planner + Researcher + Writer (produces the report)
- "Reviewer" role = Reviewer (judges quality and provides feedback)
- Loop = revision iterations until quality passes or max rounds reached
- Rewrite = finalize phase (analogous to humanize-loop's enable_finalize)
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime

from .config import PipelineConfig, RewriteConfig, SearchConfig, ModelConfig
from .llm import LLMClient
from .web_search import TavilySearch
from .planner import Planner, ResearchPlan
from .researcher import Researcher, ResearchBrief
from .writer import Writer
from .reviewer import Reviewer
from .rewriter import Rewriter

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Result of a complete research pipeline run."""
    report: str
    plan: ResearchPlan
    briefs: list[ResearchBrief]
    review_score: int = 0
    total_searches: int = 0
    total_tokens: int = 0
    duration_seconds: float = 0.0
    metadata: dict = field(default_factory=dict)


class ResearchPipeline:
    """Single research pipeline: Plan → Research → Write → Review → Rewrite."""

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        search_config: SearchConfig,
        rewrite_config: RewriteConfig,
    ):
        self.pipeline_config = pipeline_config
        self.search_config = search_config
        self.rewrite_config = rewrite_config

        # Initialize components
        self.search = TavilySearch(search_config)

        # Create LLM clients for each role
        self.planner_llm = LLMClient(pipeline_config.planner)
        self.researcher_llm = LLMClient(pipeline_config.researcher)
        self.writer_llm = LLMClient(pipeline_config.writer)
        self.reviewer_llm = LLMClient(pipeline_config.reviewer)
        self.rewriter_llm = LLMClient(rewrite_config.model) if rewrite_config.enabled else None

    async def run(self, query: str) -> PipelineResult:
        """Execute the full research pipeline.

        Args:
            query: User's research question.

        Returns:
            PipelineResult with the final report and metadata.
        """
        start_time = time.time()
        current_date = datetime.now().strftime("%Y-%m-%d")

        logger.info("=" * 60)
        logger.info("PIPELINE START: %s", query[:80])
        logger.info("=" * 60)

        # Phase 1: Planning
        planner = Planner(self.planner_llm, self.search, self.pipeline_config)
        plan = await planner.run(query, current_date)

        # Phase 2: Research (parallel specialists)
        researcher = Researcher(
            self.researcher_llm, self.search, self.pipeline_config, current_date
        )
        briefs = await researcher.run_parallel(plan.research_queries)

        # Phase 3: Write report
        writer = Writer(self.writer_llm, self.pipeline_config)
        report = await writer.write(query, plan, briefs, current_date)

        # Phase 4: Review + optional revision loop
        reviewer = Reviewer(self.reviewer_llm, self.pipeline_config)
        review_score = 0

        for revision_round in range(self.pipeline_config.max_review_iterations):
            review_result = await reviewer.review(query, plan, report)
            review_score = review_result.quality_score
            logger.info(
                "Review round %d: verdict=%s, score=%d",
                revision_round + 1, review_result.verdict, review_score,
            )

            if review_result.verdict == "pass":
                break

            # Revise the report based on feedback
            report = await self._revise_report(
                query, plan, briefs, report, review_result.revision_instructions, current_date
            )

        # Phase 5: Rewrite enhancement
        if self.rewriter_llm:
            rewriter = Rewriter(self.rewriter_llm, self.rewrite_config)
            report = await rewriter.enhance(query, report, briefs)

        # Collect stats
        duration = time.time() - start_time
        total_tokens = sum(
            c.total_tokens_used for c in [
                self.planner_llm, self.researcher_llm,
                self.writer_llm, self.reviewer_llm,
            ]
        )
        if self.rewriter_llm:
            total_tokens += self.rewriter_llm.total_tokens_used

        result = PipelineResult(
            report=report,
            plan=plan,
            briefs=briefs,
            review_score=review_score,
            total_searches=self.search.total_searches,
            total_tokens=total_tokens,
            duration_seconds=duration,
            metadata={
                "planner_model": self.pipeline_config.planner.model,
                "researcher_model": self.pipeline_config.researcher.model,
                "writer_model": self.pipeline_config.writer.model,
                "reviewer_model": self.pipeline_config.reviewer.model,
                "rewriter_model": self.rewrite_config.model.model if self.rewrite_config.enabled else None,
                "num_briefs": len(briefs),
                "num_queries": len(plan.research_queries),
            },
        )

        logger.info("=" * 60)
        logger.info(
            "PIPELINE COMPLETE: %.1fs, %d searches, %d tokens, %d chars",
            duration, self.search.total_searches, total_tokens, len(report),
        )
        logger.info("=" * 60)

        return result

    async def _revise_report(
        self,
        query: str,
        plan: ResearchPlan,
        briefs: list[ResearchBrief],
        current_report: str,
        instructions: str,
        current_date: str,
    ) -> str:
        """Revise the report based on reviewer feedback."""
        briefs_summary = "\n\n".join(
            f"[{b.specialist}] {b.query}: {b.content[:500]}..."
            for b in briefs[:5]
        )

        messages = [
            {"role": "system", "content": (
                "You are a research writer revising a report based on reviewer feedback. "
                "Make the requested improvements while preserving the overall structure. "
                "Return the COMPLETE revised report."
            )},
            {"role": "user", "content": (
                f"## Original Question\n{query}\n\n"
                f"## Reviewer Feedback\n{instructions}\n\n"
                f"## Available Evidence (summaries)\n{briefs_summary}\n\n"
                f"## Current Report\n{current_report}\n\n"
                "Revise the report addressing the reviewer's feedback."
            )},
        ]

        return await self.writer_llm.chat(messages)
