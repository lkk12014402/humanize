"""Web search tool using Tavily API."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import httpx

from .config import SearchConfig

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A single search result."""
    title: str
    url: str
    content: str
    raw_content: Optional[str] = None
    score: float = 0.0


class TavilySearch:
    """Web search via Tavily API — handles search + content extraction in one call."""

    def __init__(self, config: SearchConfig):
        self.config = config
        self._api_url = "https://api.tavily.com/search"
        self.total_searches = 0

    async def search(self, query: str, max_results: Optional[int] = None) -> list[SearchResult]:
        """Execute a web search.

        Args:
            query: Natural language search query.
            max_results: Override default max results.

        Returns:
            List of SearchResult objects.
        """
        if not self.config.tavily_api_key:
            logger.error("Tavily API key not configured")
            return []

        num_results = max_results or self.config.max_results_per_query

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    self._api_url,
                    json={
                        "api_key": self.config.tavily_api_key,
                        "query": query,
                        "max_results": num_results,
                        "search_depth": self.config.search_depth,
                        "include_raw_content": self.config.include_raw_content,
                    },
                )
                resp.raise_for_status()
                data = resp.json()

            self.total_searches += 1
            results = []
            for item in data.get("results", []):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("content", ""),
                    raw_content=item.get("raw_content"),
                    score=item.get("score", 0.0),
                ))

            logger.info("Search [%d results]: %s", len(results), query[:80])
            return results

        except Exception as e:
            logger.error("Search failed for '%s': %s", query[:50], e)
            return []

    def format_results(self, results: list[SearchResult], include_raw: bool = False) -> str:
        """Format search results into a string for LLM consumption."""
        if not results:
            return "No results found."

        parts = []
        for i, r in enumerate(results, 1):
            parts.append(f"[{i}] {r.title}")
            parts.append(f"    URL: {r.url}")
            parts.append(f"    {r.content}")
            if include_raw and r.raw_content:
                # Truncate raw content to avoid token explosion
                raw = r.raw_content[:3000]
                if len(r.raw_content) > 3000:
                    raw += "\n... [truncated]"
                parts.append(f"    Raw content: {raw}")
            parts.append("")

        return "\n".join(parts)
