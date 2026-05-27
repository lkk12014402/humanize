"""Ensemble module: Dual pipeline + merge for higher quality.

Runs two independent pipelines (potentially with different configurations)
and merges their outputs using a strong LLM.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

from .config import DeepResearchConfig, PipelineConfig, SearchConfig, RewriteConfig, ModelConfig
from .llm import LLMClient
from .pipeline import ResearchPipeline, PipelineResult
from .rewriter import Rewriter

logger = logging.getLogger(__name__)

MERGER_PROMPT = """\
You are a research report merger. You receive two independent research reports on the same topic, \
produced by different research teams. Your job is to produce a single, superior final report \
that combines the best of both.

## Merging Strategy

1. **Structure**: Choose the better-organized TOC structure, or combine both into a superior structure.

2. **Evidence**: Retain ALL unique facts, numbers, and citations from both reports. \
When both reports cite the same fact, keep the more precise version. \
When they present different data on the same point, include both with context.

3. **Analysis**: Keep the deeper/more insightful analysis. When reports offer complementary \
analytical perspectives, combine them.

4. **Coverage**: If Report A covers a subtopic that Report B misses (or vice versa), include it.

5. **Contradictions**: If the reports disagree on a fact, present both versions and note the discrepancy.

6. **Citations**: Renumber all citations sequentially [1], [2], ... in the merged report. \
Maintain a unified Sources section at the end.

## Output Requirements
- The merged report should be LONGER than either individual report (it combines both)
- Maintain the same language as the original reports
- Include executive summary, all analysis sections, and conclusion
- Every factual claim must have a citation
- Return the FULL merged report
"""


@dataclass
class EnsembleResult:
    """Result of an ensemble research run."""
    final_report: str
    pipeline_a_result: PipelineResult
    pipeline_b_result: PipelineResult
    total_duration: float = 0.0
    total_tokens: int = 0
    total_searches: int = 0


class EnsembleResearcher:
    """Dual-pipeline ensemble: two independent runs + LLM merge + rewrite."""

    def __init__(self, config: DeepResearchConfig):
        self.config = config

        # Create two pipeline configs (with slight variations for diversity)
        self.config_a = config.ensemble.pipeline_a or config.pipeline
        self.config_b = self._create_variant_config(
            config.ensemble.pipeline_b or config.pipeline
        )

        # Merger LLM
        self.merger_llm = LLMClient(config.ensemble.merger)

        # Rewriter
        self.rewrite_config = config.rewrite
        self.rewriter_llm = LLMClient(config.rewrite.model) if config.rewrite.enabled else None

    def _create_variant_config(self, base: PipelineConfig) -> PipelineConfig:
        """Create a variant config for pipeline B to ensure diversity.

        Changes specialist ordering and slightly different temperature.
        """
        import copy
        variant = copy.deepcopy(base)
        # Reverse specialist order so different aspects get priority
        variant.specialist_types = list(reversed(variant.specialist_types))
        # Slightly higher temperature for more creative angles
        variant.planner.temperature = min(0.5, base.planner.temperature + 0.1)
        return variant

    async def run(self, query: str) -> EnsembleResult:
        """Execute dual pipeline + merge.

        Args:
            query: User's research question.

        Returns:
            EnsembleResult with the merged final report.
        """
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("ENSEMBLE START: %s", query[:80])
        logger.info("=" * 60)

        # Run two pipelines in parallel
        pipeline_a = ResearchPipeline(
            self.config_a, self.config.search, RewriteConfig(enabled=False)
        )
        pipeline_b = ResearchPipeline(
            self.config_b, self.config.search, RewriteConfig(enabled=False)
        )

        logger.info("Launching Pipeline A and Pipeline B in parallel...")
        result_a, result_b = await asyncio.gather(
            pipeline_a.run(query),
            pipeline_b.run(query),
        )

        logger.info(
            "Pipelines complete. A: %d chars, B: %d chars",
            len(result_a.report), len(result_b.report),
        )

        # Merge reports
        merged_report = await self._merge_reports(query, result_a.report, result_b.report)

        # Final rewrite pass
        if self.rewriter_llm:
            all_briefs = result_a.briefs + result_b.briefs
            rewriter = Rewriter(self.rewriter_llm, self.rewrite_config)
            merged_report = await rewriter.enhance(query, merged_report, all_briefs)

        duration = time.time() - start_time
        total_tokens = result_a.total_tokens + result_b.total_tokens + self.merger_llm.total_tokens_used
        if self.rewriter_llm:
            total_tokens += self.rewriter_llm.total_tokens_used

        result = EnsembleResult(
            final_report=merged_report,
            pipeline_a_result=result_a,
            pipeline_b_result=result_b,
            total_duration=duration,
            total_tokens=total_tokens,
            total_searches=result_a.total_searches + result_b.total_searches,
        )

        logger.info("=" * 60)
        logger.info(
            "ENSEMBLE COMPLETE: %.1fs, %d searches, %d tokens, %d chars",
            duration, result.total_searches, total_tokens, len(merged_report),
        )
        logger.info("=" * 60)

        return result

    async def _merge_reports(self, query: str, report_a: str, report_b: str) -> str:
        """Merge two reports using the merger LLM."""
        logger.info("Merging reports...")

        messages = [
            {"role": "system", "content": MERGER_PROMPT},
            {"role": "user", "content": (
                f"## Original Research Question\n{query}\n\n"
                f"## Report A\n{report_a}\n\n"
                f"## Report B\n{report_b}\n\n"
                "Merge these two reports into a single superior report."
            )},
        ]

        merged = await self.merger_llm.chat(messages)
        logger.info("Merged report: %d chars", len(merged))
        return merged
