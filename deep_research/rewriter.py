"""Rewriter module: Post-processing enhancement of the report.

Follows AI-Q's approach: cross-check the report against raw evidence briefs,
recover dropped facts/numbers, strengthen qualitative claims with specifics,
and improve narrative coherence.
"""

from __future__ import annotations

import logging
from .config import RewriteConfig
from .llm import LLMClient
from .researcher import ResearchBrief

logger = logging.getLogger(__name__)

# Adapted from AI-Q's REPORT_REWRITER_PROMPT
REWRITER_PROMPT = """\
You are a senior research editor. You receive:
1. The user's original research request
2. The research briefs — the raw evidence collected by the research team
3. A draft report written from those briefs

The draft is often a good starting point but may have compressed or dropped evidence that the briefs \
contain. Your job is to produce the best possible final report from the available evidence, using the \
draft as your foundation where it is accurate and well-structured.

Read the briefs carefully, then read the draft. Compare them. The briefs are the source of truth.

## What to Fix

**Recover dropped evidence.** The specialists often found specific numbers, data tables, named \
entities, source URLs, and analytical findings that the draft omits. If it's relevant to the \
user's question, it should be in the report.

**Fact-check.** If the draft states a number or claim that contradicts what a specialist \
actually found, use the specialist's version.

**Strengthen qualitative claims.** Where the draft says "grew significantly" but the briefs have \
the actual percentage, substitute the specific figure. Where it says "several companies" but the \
briefs name them, add the names.

**Improve narrative.** Ensure the executive summary synthesizes findings into a clear central thesis. \
Where the draft presents related findings in separate sections, add brief bridges that connect them. \
If comparing the briefs reveals tensions, trade-offs, or contradictions in the evidence, surface \
those explicitly. If cross-referencing reveals novel insights — patterns across sources, new \
connections, or implications the draft didn't draw out — add them.

**Fill gaps.** If any section is incomplete or contains placeholder text, fill it using the \
specialist evidence.

## Constraints

- Preserve every section heading from the original report. Do NOT remove sections.
- Preserve tables, lists, and structured formats from the draft.
- When recovering evidence, integrate it naturally into the existing prose flow.
- Keep inline [N] citations intact. Add new citations when adding new evidence.
- Ensure every [N] in the body has a matching entry in the Sources section.
- The final report should be LONGER than the draft (you're adding, not cutting).
- Keep the same language as the original report.
- Return the FULL refined report (not a diff or summary of changes).
"""


class Rewriter:
    """Enhances reports by cross-checking against raw evidence."""

    def __init__(self, llm: LLMClient, config: RewriteConfig):
        self.llm = llm
        self.config = config

    async def enhance(
        self,
        query: str,
        draft_report: str,
        briefs: list[ResearchBrief],
    ) -> str:
        """Enhance a draft report by recovering evidence from briefs.

        Args:
            query: Original research question.
            draft_report: The draft report to enhance.
            briefs: Raw research briefs for cross-checking.

        Returns:
            Enhanced report (should be longer and more detailed than draft).
        """
        if not self.config.enabled:
            return draft_report

        logger.info("=== Rewrite Phase ===")
        logger.info("Draft length: %d chars", len(draft_report))

        # Format briefs as evidence
        evidence_parts = []
        for i, brief in enumerate(briefs, 1):
            evidence_parts.append(
                f"## Specialist Brief {i} [{brief.specialist}]\n"
                f"Research question: {brief.query}\n\n"
                f"{brief.content}"
            )
        evidence_text = "\n\n---\n\n".join(evidence_parts)

        messages = [
            {"role": "system", "content": REWRITER_PROMPT},
            {"role": "user", "content": (
                f"<user_request>\n{query}\n</user_request>\n\n"
                f"<evidence>\n{evidence_text}\n</evidence>\n\n"
                f"<draft_report>\n{draft_report}\n</draft_report>"
            )},
        ]

        rewritten = await self.llm.chat(messages)

        # Validate: rewrite should not be much shorter than original
        if len(rewritten) < len(draft_report) * self.config.min_length_ratio:
            logger.warning(
                "Rewrite too short (%d vs %d chars, ratio=%.2f). Keeping original.",
                len(rewritten), len(draft_report),
                len(rewritten) / len(draft_report),
            )
            return draft_report

        delta_pct = (len(rewritten) - len(draft_report)) / len(draft_report) * 100
        logger.info(
            "Rewrite complete: %d → %d chars (%+.0f%%)",
            len(draft_report), len(rewritten), delta_pct,
        )
        return rewritten
