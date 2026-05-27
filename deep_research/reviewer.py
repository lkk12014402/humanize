"""Reviewer module: Quality checking for the research report.

Reviews the report against the plan and identifies gaps, issues,
and areas for improvement.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .config import PipelineConfig
from .llm import LLMClient
from .planner import ResearchPlan

logger = logging.getLogger(__name__)

REVIEWER_PROMPT = """\
You are a research quality reviewer. Evaluate the research report against the original plan \
and identify specific issues that need fixing.

## Evaluation Criteria

1. **Coverage**: Does the report cover all sections in the TOC?
2. **Depth**: Are sections sufficiently detailed (not superficial)?
3. **Evidence**: Are claims backed by citations? Are specific numbers used?
4. **Accuracy**: Do any claims seem unsupported or contradictory?
5. **Coherence**: Does the report flow logically? Are sections well-connected?
6. **Completeness**: Is the conclusion present and does it answer the original question?
7. **Length**: Is the report at least 5000 words?

## Output Format

```json
{{
  "verdict": "pass|needs_revision",
  "overall_quality": 1-10,
  "issues": [
    {{
      "section": "Which section has the issue",
      "type": "coverage|depth|evidence|accuracy|coherence|length",
      "description": "What's wrong",
      "suggestion": "How to fix it"
    }}
  ],
  "strengths": ["What the report does well"],
  "missing_sections": ["TOC sections not covered in the report"],
  "revision_instructions": "If needs_revision, specific instructions for improvement"
}}
```

Be strict but fair. A report needs revision if:
- Any TOC section is missing or has <100 words
- Total length is under 5000 words
- More than 20% of claims lack citations
- The conclusion doesn't answer the research question
"""


@dataclass
class ReviewResult:
    """Result of a review evaluation."""
    verdict: str  # "pass" or "needs_revision"
    quality_score: int  # 1-10
    issues: list[dict]
    strengths: list[str]
    missing_sections: list[str]
    revision_instructions: str
    raw_response: str


class Reviewer:
    """Reviews research reports for quality and completeness."""

    def __init__(self, llm: LLMClient, config: PipelineConfig):
        self.llm = llm
        self.config = config

    async def review(
        self,
        query: str,
        plan: ResearchPlan,
        report: str,
    ) -> ReviewResult:
        """Review a research report.

        Args:
            query: Original research question.
            plan: The research plan (for checking coverage).
            report: The report to review.

        Returns:
            ReviewResult with verdict and specific issues.
        """
        logger.info("=== Review Phase ===")

        toc_text = "\n".join(
            f"{'  ' * (item.get('level', 1) - 1)}- {item.get('section', '')}"
            for item in plan.toc
        )

        messages = [
            {"role": "system", "content": REVIEWER_PROMPT},
            {"role": "user", "content": (
                f"## Original Research Question\n{query}\n\n"
                f"## Expected TOC\n{toc_text}\n\n"
                f"## Report to Review\n{report}\n\n"
                f"## Constraints\n"
                f"- Minimum length: {self.config.min_report_length} characters\n"
                f"- Minimum sections: {self.config.min_sections}\n\n"
                "Evaluate this report and provide your assessment."
            )},
        ]

        response = await self.llm.chat(messages, max_tokens=4096)
        return self._parse_review(response)

    def _parse_review(self, response: str) -> ReviewResult:
        """Parse the reviewer's JSON response."""
        import json

        # Extract JSON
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
            json_str = response.strip()

        try:
            data = json.loads(json_str)
            return ReviewResult(
                verdict=data.get("verdict", "pass"),
                quality_score=data.get("overall_quality", 5),
                issues=data.get("issues", []),
                strengths=data.get("strengths", []),
                missing_sections=data.get("missing_sections", []),
                revision_instructions=data.get("revision_instructions", ""),
                raw_response=response,
            )
        except json.JSONDecodeError:
            logger.warning("Failed to parse review JSON, defaulting to pass")
            return ReviewResult(
                verdict="pass",
                quality_score=5,
                issues=[],
                strengths=[],
                missing_sections=[],
                revision_instructions="",
                raw_response=response,
            )
