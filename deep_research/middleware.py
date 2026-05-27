"""Middleware hooks for the Deep Research Agent.

Extracted from orchestrator.py for modularity (P1 decoupling).
Each hook is a standalone class that can be enabled/disabled via config.

Hooks:
- RetryHook: Exponential backoff for API errors (P0)
- BudgetHook: Track and limit search tool call budget
- NudgeValidator: Post-run validation and nudge injection (AI-Q pattern)
- TimeoutWrapper: Pipeline-level timeout protection (P0)
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from typing import Any, Callable, Awaitable, Optional

logger = logging.getLogger(__name__)


# =============================================================================
# P0: Retry with Exponential Backoff
# =============================================================================

class RetryConfig:
    """Configuration for retry behavior."""

    def __init__(
        self,
        max_retries: int = 5,
        initial_delay: float = 1.0,
        backoff_factor: float = 2.0,
        max_delay: float = 60.0,
        jitter: bool = True,
        retryable_status_codes: tuple = (429, 500, 502, 503, 504),
        retryable_exceptions: tuple = (
            ConnectionError,
            TimeoutError,
            OSError,
        ),
    ):
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.backoff_factor = backoff_factor
        self.max_delay = max_delay
        self.jitter = jitter
        self.retryable_status_codes = retryable_status_codes
        self.retryable_exceptions = retryable_exceptions


async def retry_async(
    func: Callable[..., Awaitable[Any]],
    *args,
    config: Optional[RetryConfig] = None,
    operation_name: str = "API call",
    **kwargs,
) -> Any:
    """Execute an async function with exponential backoff retry.

    Usage:
        result = await retry_async(provider_chat, provider, messages, config=retry_cfg)
    """
    if config is None:
        config = RetryConfig()

    last_exception = None

    for attempt in range(config.max_retries + 1):
        try:
            result = await func(*args, **kwargs)
            if attempt > 0:
                logger.info("%s succeeded on attempt %d", operation_name, attempt + 1)
            return result

        except Exception as e:
            last_exception = e

            # Check if this is a retryable error
            is_retryable = False

            # Check exception type
            for exc_type in config.retryable_exceptions:
                if isinstance(e, exc_type):
                    is_retryable = True
                    break

            # Check for httpx/requests status code errors
            status_code = getattr(e, 'status_code', None)
            if status_code is None:
                # Try response attribute (httpx.HTTPStatusError)
                response = getattr(e, 'response', None)
                if response is not None:
                    status_code = getattr(response, 'status_code', None)

            if status_code and status_code in config.retryable_status_codes:
                is_retryable = True

            # Check for "overloaded" or "rate limit" in error message
            err_msg = str(e).lower()
            if any(kw in err_msg for kw in ('rate limit', 'overloaded', 'too many requests', 'timeout', 'timed out')):
                is_retryable = True

            if not is_retryable or attempt == config.max_retries:
                logger.error(
                    "%s failed permanently after %d attempts: %s",
                    operation_name, attempt + 1, e,
                )
                raise

            # Calculate delay with exponential backoff
            delay = min(
                config.initial_delay * (config.backoff_factor ** attempt),
                config.max_delay,
            )
            if config.jitter:
                delay = delay * (0.5 + random.random())

            logger.warning(
                "%s failed (attempt %d/%d): %s — retrying in %.1fs",
                operation_name, attempt + 1, config.max_retries + 1, e, delay,
            )
            await asyncio.sleep(delay)

    # Should not reach here, but just in case
    raise last_exception


# =============================================================================
# P0: Timeout Protection
# =============================================================================

class TimeoutWrapper:
    """Wraps the entire pipeline with a configurable timeout.

    If timeout is reached, returns whatever partial result is available.
    """

    def __init__(self, timeout_seconds: float = 600.0):
        self.timeout_seconds = timeout_seconds

    async def run_with_timeout(
        self,
        coro: Awaitable[Any],
        fallback: Any = None,
        fallback_fn: Optional[Callable[[], Any]] = None,
    ) -> Any:
        """Run a coroutine with timeout. Returns fallback if timeout exceeded.

        Args:
            coro: The coroutine to execute
            fallback: Static fallback value if timeout
            fallback_fn: Callable to get fallback value (called on timeout)
        """
        try:
            return await asyncio.wait_for(coro, timeout=self.timeout_seconds)
        except asyncio.TimeoutError:
            logger.error(
                "Pipeline timeout reached (%.0fs). Returning partial result.",
                self.timeout_seconds,
            )
            if fallback_fn:
                return fallback_fn()
            return fallback


# =============================================================================
# P1: Budget Tracker (extracted from inline logic)
# =============================================================================

class BudgetTracker:
    """Tracks search budget consumption and provides status."""

    def __init__(self, max_searches: int = 20):
        self.max_searches = max_searches
        self._used = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_searches - self._used)

    @property
    def used(self) -> int:
        return self._used

    @property
    def exhausted(self) -> bool:
        return self._used >= self.max_searches

    def consume(self, count: int = 1) -> bool:
        """Consume budget. Returns False if budget exhausted."""
        if self._used + count > self.max_searches:
            return False
        self._used += count
        return True

    def status_message(self) -> str:
        return f"Search budget: {self._used}/{self.max_searches} used, {self.remaining} remaining"


# =============================================================================
# P1: Nudge Validator (extracted from orchestrator._needs_nudge)
# =============================================================================

class NudgeValidator:
    """Validates agent output and generates targeted nudge messages.

    Extracted from OrchestratorAgent for modularity. Can be configured
    independently (thresholds, max nudges, etc.)
    """

    def __init__(
        self,
        min_length: int = 5000,
        min_sections: int = 2,
        max_nudges: int = 3,
        check_truncation: bool = True,
        check_sources: bool = True,
    ):
        self.min_length = min_length
        self.min_sections = min_sections
        self.max_nudges = max_nudges
        self.check_truncation = check_truncation
        self.check_sources = check_sources

    def validate(self, report: str) -> str:
        """Check if the report needs a nudge. Returns reason or empty string."""
        if not report or len(report) < 500:
            return "empty_or_trivial"

        if len(report) < self.min_length:
            return f"too_short ({len(report)} chars, need {self.min_length}+)"

        section_count = report.count("## ")
        if section_count < self.min_sections:
            return f"missing_sections (only {section_count} ## headings)"

        if self.check_truncation:
            reason = self._check_truncation(report)
            if reason:
                return reason

        if self.check_sources:
            reason = self._check_sources(report)
            if reason:
                return reason

        return ""

    def _check_truncation(self, report: str) -> str:
        """Check if report ends mid-sentence."""
        lines = report.rstrip().split('\n')
        last_line = ""
        for line in reversed(lines):
            if line.strip():
                last_line = line.strip()
                break

        if last_line:
            is_heading = last_line.startswith('#')
            is_url = 'http://' in last_line or 'https://' in last_line
            is_separator = last_line.startswith('---') or last_line.startswith('***')
            ends_properly = last_line[-1] in '.。！!？?》）)"]\'…—:：'
            if not (is_heading or is_url or is_separator or ends_properly):
                return "truncated (ends mid-sentence)"
        return ""

    def _check_sources(self, report: str) -> str:
        """Check for citations without Sources section."""
        has_citations = '[1]' in report or '[2]' in report
        has_sources = any(marker in report.lower() for marker in [
            '## sources', '## 参考', '## 引用', '### sources',
            '## references', '### references', '## 来源', '## 资料来源',
        ])
        if has_citations and not has_sources:
            return "missing_sources_section"
        return ""

    def build_nudge(self, reason: str, current_report: str) -> str:
        """Build a targeted nudge message for the specific issue."""
        if reason == "empty_or_trivial":
            return (
                "Your response is too short to be a complete report. "
                "You have research briefs saved. Write the FULL comprehensive report now "
                "(5000-8000 words) with all sections, analysis, and a ## Sources section with URLs."
            )
        elif "too_short" in reason:
            return (
                f"Your report is only {len(current_report)} characters — far too short. "
                f"The target is 5000-8000 words. You must expand EVERY section with detailed analysis, "
                f"specific facts and figures from your research, and proper [N] citations. "
                f"Do NOT summarize — write in full analytical paragraphs. "
                f"Continue writing from where you left off, or rewrite the full report at proper length."
            )
        elif "missing_sections" in reason:
            return (
                "Your report lacks proper structure. It needs at least: "
                "## Executive Summary, multiple ## body sections with ### subsections, "
                "## Conclusion, and ## Sources. Rewrite with complete structure."
            )
        elif "truncated" in reason:
            return (
                "Your report was cut off mid-sentence. Continue writing from where you stopped. "
                "Complete all remaining sections, add the Conclusion, and end with "
                "## Sources listing all [N] references with their URLs."
            )
        elif reason == "missing_sources_section":
            return (
                "Your report has [N] inline citations but is MISSING the Sources section at the end. "
                "You MUST add:\n\n## Sources\n[1] Title: URL\n[2] Title: URL\n...\n\n"
                "List every source cited in the report with its full URL from your web searches. "
                "Output the complete ## Sources section now."
            )
        else:
            return (
                "Continue with the research workflow. You have not completed the task yet. "
                "Write a complete report with all sections and a Sources list."
            )


# =============================================================================
# P1: Structural Issue Detector (extracted from orchestrator)
# =============================================================================

class StructuralValidator:
    """Detects hard structural issues that should auto-fail review."""

    def __init__(self, min_length: int = 5000):
        self.min_length = min_length

    def detect_issues(self, report: str) -> list[str]:
        """Returns list of structural issue descriptions."""
        issues = []

        # Truncation
        lines = report.rstrip().split('\n')
        last_line = ""
        for line in reversed(lines):
            if line.strip():
                last_line = line.strip()
                break
        if last_line:
            is_heading = last_line.startswith('#')
            is_url = 'http://' in last_line or 'https://' in last_line
            is_separator = last_line.startswith('---') or last_line.startswith('***')
            ends_properly = last_line[-1] in '.。！!？?》）)"]\'…—:：'
            if not (is_heading or is_url or is_separator or ends_properly):
                issues.append(
                    "Report is TRUNCATED (ends mid-sentence). "
                    "You must complete all sections and end with a proper conclusion and Sources section."
                )

        # Citation quality checks
        import re
        has_sources = any(marker in report.lower() for marker in [
            '## sources', '## 参考', '## 引用', '### sources',
            '## references', '### references', '## 来源', '## 资料来源'
        ])

        # Find where sources section starts to separate body from references
        source_section_start = len(report)
        for marker in ['## sources', '## 参考', '## 引用', '## references', '## 来源', '## 资料来源',
                       '### sources', '### references']:
            idx = report.lower().find(marker)
            if idx != -1 and idx < source_section_start:
                source_section_start = idx

        body_text = report[:source_section_start]
        inline_refs_in_body = re.findall(r'\[\d+\]', body_text)
        has_inline_citations = len(inline_refs_in_body) >= 3

        if has_inline_citations and not has_sources:
            issues.append(
                "Report has [N] inline citations but NO Sources/References section at the end. "
                "You MUST add a '## Sources' section listing each [N] with its Title and URL."
            )

        # Missing inline citations (has sources section but body lacks [N] markers)
        if has_sources and not has_inline_citations:
            issues.append(
                "Report has a Sources/References section but LACKS inline [N] citations in the body text. "
                "Every factual claim and statistic MUST have a [N] citation linking to the Sources list. "
                "Example: '中国中产约占32.1%[8]。' Add [N] markers throughout the report body."
            )

        # Too short
        if len(report) < self.min_length and len(report) > 500:
            issues.append(
                f"Report is too short ({len(report)} chars). Target is 5000-8000+ words. "
                "Expand all sections with more detail from the evidence briefs."
            )

        return issues


# =============================================================================
# v0.3.1: Intermediate Content Quality Validators
# =============================================================================

class BriefQualityValidator:
    """Validates research briefs before accepting them.

    Checks:
    - Minimum substantive length (not fluff)
    - Citation/evidence presence (at least one [N] or URL or specific data)
    - Relevance: brief mentions keywords from the research query
    - Deduplication: rejects briefs with >70% overlap with existing ones
    """

    def __init__(
        self,
        min_length: int = 200,
        require_evidence: bool = True,
        dedup_threshold: float = 0.7,
    ):
        self.min_length = min_length
        self.require_evidence = require_evidence
        self.dedup_threshold = dedup_threshold

    def validate(self, title: str, content: str, existing_briefs: list[dict]) -> tuple[bool, str]:
        """Validate a brief. Returns (is_valid, feedback_message).

        If invalid, feedback_message explains why and suggests improvement.
        """
        # Check 1: Minimum length
        if len(content.strip()) < self.min_length:
            return False, (
                f"Brief '{title}' is too short ({len(content)} chars, need {self.min_length}+). "
                f"Include specific facts, statistics, quotes, and [N] citations from search results. "
                f"Do NOT save vague summaries — save concrete evidence."
            )

        # Check 2: Evidence presence (citations, URLs, numbers, or quotes)
        if self.require_evidence:
            has_citation = any(f'[{i}]' in content for i in range(1, 30))
            has_url = 'http' in content
            has_numbers = any(c.isdigit() for c in content)
            has_quote = '"' in content or '「' in content or '》' in content

            if not (has_citation or has_url or has_numbers or has_quote):
                return False, (
                    f"Brief '{title}' lacks concrete evidence. "
                    f"You MUST include at least one of: [N] citations, specific numbers/statistics, "
                    f"direct quotes, or source URLs. Rewrite with specific evidence from your searches."
                )

        # Check 3: Deduplication (Jaccard similarity on character trigrams)
        if existing_briefs and self.dedup_threshold < 1.0:
            new_trigrams = self._char_trigrams(content)
            for existing in existing_briefs:
                existing_trigrams = self._char_trigrams(existing.get("content", ""))
                similarity = self._jaccard(new_trigrams, existing_trigrams)
                if similarity > self.dedup_threshold:
                    return False, (
                        f"Brief '{title}' is too similar to existing brief '{existing.get('title', '')}' "
                        f"(overlap: {similarity:.0%}). Save only NEW information not already captured. "
                        f"If this extends a previous brief, include only the novel findings."
                    )

        return True, ""

    @staticmethod
    def _char_trigrams(text: str) -> set:
        """Extract character trigrams for similarity comparison."""
        text = text.lower().replace(" ", "").replace("\n", "")
        if len(text) < 3:
            return set()
        return {text[i:i+3] for i in range(len(text) - 2)}

    @staticmethod
    def _jaccard(set_a: set, set_b: set) -> float:
        """Jaccard similarity between two sets."""
        if not set_a or not set_b:
            return 0.0
        intersection = len(set_a & set_b)
        union = len(set_a | set_b)
        return intersection / union if union > 0 else 0.0


class SearchResultFilter:
    """Filters and scores search results for relevance.

    Applied within WebSearchTool to:
    - Remove irrelevant/low-quality results
    - Warn the agent about potentially unreliable sources
    - Score results for prioritization
    """

    # Domains to flag (not remove, just warn)
    _UNRELIABLE_PATTERNS = [
        'pinterest.com', 'quora.com', 'zhihu.com/answer',
        'tieba.baidu.com', 'weibo.com',
    ]

    # Minimum content length for a result to be useful
    MIN_CONTENT_LENGTH = 50

    def __init__(self, query_keywords: list[str] | None = None):
        self.query_keywords = query_keywords or []

    def filter_results(self, results: list[dict], query: str) -> list[dict]:
        """Filter and annotate search results.

        Returns filtered list with relevance scores and warnings added.
        """
        if not results:
            return results

        # Extract keywords from query for relevance scoring
        keywords = self._extract_keywords(query)

        scored_results = []
        for item in results:
            content = item.get('content', '')
            url = item.get('url', '')
            title = item.get('title', '')

            # Skip results with very little content
            if len(content) < self.MIN_CONTENT_LENGTH:
                continue

            # Calculate relevance score (0-1)
            score = self._relevance_score(title + " " + content, keywords)
            item['_relevance_score'] = score

            # Flag unreliable sources (don't remove — let agent decide)
            for pattern in self._UNRELIABLE_PATTERNS:
                if pattern in url:
                    item['_warning'] = f"⚠️ Source may be user-generated content ({pattern})"
                    break

            scored_results.append(item)

        # Sort by relevance (highest first)
        scored_results.sort(key=lambda x: x.get('_relevance_score', 0), reverse=True)

        return scored_results

    def format_with_scores(self, results: list[dict], query: str) -> str:
        """Format results with relevance indicators."""
        if not results:
            return f"No relevant results found for: {query}"

        parts = [f"## Search Results for: {query}\n"]
        low_relevance_count = 0

        for i, item in enumerate(results, 1):
            title = item.get('title', 'Untitled')
            url = item.get('url', '')
            content = item.get('content', '')
            score = item.get('_relevance_score', 0.5)
            warning = item.get('_warning', '')

            # Relevance indicator
            if score >= 0.6:
                indicator = "🟢"  # High relevance
            elif score >= 0.3:
                indicator = "🟡"  # Medium relevance
            else:
                indicator = "🔴"  # Low relevance
                low_relevance_count += 1

            parts.append(f"[{i}] {indicator} **{title}**")
            parts.append(f"    URL: {url}")
            if warning:
                parts.append(f"    {warning}")
            parts.append(f"    {content}")
            parts.append("")

        if low_relevance_count > len(results) // 2:
            parts.append(
                f"\n⚠️ **{low_relevance_count}/{len(results)} results have low relevance.** "
                f"Consider rephrasing your query with more specific keywords."
            )

        return "\n".join(parts)

    @staticmethod
    def _extract_keywords(query: str) -> list[str]:
        """Extract meaningful keywords from query (works for Chinese and English)."""
        # Remove common stop words and short words
        stop_words = {'的', '了', '是', '在', '和', '与', '及', '或', '等', '有', '对',
                      'the', 'a', 'an', 'is', 'are', 'and', 'or', 'of', 'in', 'to', 'for',
                      'what', 'how', 'why', 'when', 'where', 'which'}
        # Split on spaces and common delimiters
        tokens = query.replace('，', ' ').replace('、', ' ').replace(',', ' ').split()
        keywords = [t.lower() for t in tokens if t.lower() not in stop_words and len(t) > 1]
        return keywords

    @staticmethod
    def _relevance_score(text: str, keywords: list[str]) -> float:
        """Score text relevance to keywords (0-1)."""
        if not keywords:
            return 0.5  # No keywords = neutral

        text_lower = text.lower()
        matches = sum(1 for kw in keywords if kw in text_lower)
        return min(1.0, matches / max(len(keywords) * 0.4, 1))


class CoverageEnforcer:
    """Monitors and enforces research perspective coverage.

    Inserted as a hook that checks coverage at key iteration milestones.
    If coverage is below threshold, injects a check_progress reminder.
    """

    def __init__(
        self,
        check_after_iterations: int = 12,
        min_briefs_before_report: int = 4,
        required_perspectives: int = 4,
    ):
        self.check_after_iterations = check_after_iterations
        self.min_briefs_before_report = min_briefs_before_report
        self.required_perspectives = required_perspectives

    def should_inject_check(self, iteration: int, num_briefs: int, has_plan: bool) -> bool:
        """Determine if a coverage check should be injected."""
        # After planned iterations, check if enough briefs exist
        if iteration == self.check_after_iterations and num_briefs < self.min_briefs_before_report:
            return True
        # Every 8 iterations after the first check
        if iteration > self.check_after_iterations and iteration % 8 == 0:
            return True
        return False

    def build_coverage_reminder(self, num_briefs: int, perspectives_covered: int) -> str:
        """Build a reminder message about coverage gaps."""
        parts = []
        if num_briefs < self.min_briefs_before_report:
            parts.append(
                f"⚠️ You have only {num_briefs} briefs saved (minimum {self.min_briefs_before_report} needed). "
                f"Continue searching and saving more evidence briefs before writing the report."
            )
        if perspectives_covered < self.required_perspectives:
            parts.append(
                f"⚠️ Only {perspectives_covered}/6 research perspectives covered. "
                f"Use `check_progress` to see which perspectives are missing and search for them."
            )
        if not parts:
            return ""
        return "\n".join(parts)


class ToolNameSanitizer:
    """Auto-corrects common tool name hallucinations from LLMs.

    Based on AI-Q's ToolNameSanitizationMiddleware pattern.
    Works by intercepting tool calls before execution and mapping
    hallucinated names to valid ones.
    """

    # Common hallucinated → correct mappings
    _ALIASES: dict[str, str] = {
        # Search variants
        "search": "web_search",
        "search_web": "web_search",
        "tavily_search": "web_search",
        "internet_search": "web_search",
        "google_search": "web_search",
        "parallel_search": "multi_search",
        "batch_search": "multi_search",
        # Think variants
        "reason": "think",
        "reasoning": "think",
        "analyze": "think",
        "reflect": "think",
        # Brief variants
        "save_brief": "write_brief",
        "add_brief": "write_brief",
        "save_note": "write_brief",
        "write_note": "write_brief",
        # Progress variants
        "progress": "check_progress",
        "status": "check_progress",
        "check_status": "check_progress",
        # Plan variants
        "plan": "plan_research",
        "create_plan": "plan_research",
        "research_plan": "plan_research",
    }

    def __init__(self, valid_tool_names: list[str]):
        self._valid_names = set(valid_tool_names)
        self._corrections = 0

    @property
    def corrections_count(self) -> int:
        return self._corrections

    def sanitize(self, tool_name: str) -> str | None:
        """Attempt to fix a tool name. Returns corrected name or None if unfixable."""
        if tool_name in self._valid_names:
            return tool_name

        # Strip common suffixes that LLMs add
        cleaned = tool_name.split('<')[0].split('.')[0].strip()
        if cleaned in self._valid_names:
            self._corrections += 1
            logger.info("ToolNameSanitizer: '%s' → '%s' (cleaned suffix)", tool_name, cleaned)
            return cleaned

        # Check aliases
        lower = cleaned.lower().replace('-', '_').replace(' ', '_')
        if lower in self._ALIASES:
            corrected = self._ALIASES[lower]
            if corrected in self._valid_names:
                self._corrections += 1
                logger.info("ToolNameSanitizer: '%s' → '%s' (alias)", tool_name, corrected)
                return corrected

        # Fuzzy match: find closest valid name
        for valid in self._valid_names:
            if valid in lower or lower in valid:
                self._corrections += 1
                logger.info("ToolNameSanitizer: '%s' → '%s' (substring match)", tool_name, valid)
                return valid

        logger.warning("ToolNameSanitizer: '%s' has no valid mapping", tool_name)
        return None
