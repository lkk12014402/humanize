"""Researcher module: Multi-specialist parallel research.

Built on humanize-loop's Agent Teams pattern (TeamManager / SubTask / SubTaskResult).
Each specialist focuses on a specific analytical function:
- evidence-gatherer: Facts, statistics, specific numbers
- mechanism-explorer: Causal explanations and frameworks
- comparator: Head-to-head comparisons and benchmarks
- critic: Counterarguments and limitations
- horizon-scanner: Trends and future predictions
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Import humanize-loop's team infrastructure
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "humanize-loop"))
from humanize_loop.adapters.nanobot_bridge import ProviderConfig, create_provider, provider_chat
from humanize_loop.agent_teams import SubTask, SubTaskResult, TeamResult

from .config import PipelineConfig
from .llm import LLMClient
from .web_search import TavilySearch, SearchResult
from .prompts import get_specialist_prompt

logger = logging.getLogger(__name__)


@dataclass
class ResearchBrief:
    """Output from a single specialist research task."""
    specialist: str
    query: str
    target_section: str
    content: str
    sources: list[str] = field(default_factory=list)
    search_count: int = 0


class ResearchTeamManager:
    """Manages parallel specialist execution using humanize-loop's team pattern.

    Adapts humanize-loop's TeamManager concept for research:
    - SubTask = a specialist research assignment
    - SubTaskResult = a research brief
    - Semaphore-based concurrency control (same pattern as TeamManager)
    """

    def __init__(
        self,
        provider_config: ProviderConfig,
        search: TavilySearch,
        config: PipelineConfig,
        current_date: str = "",
        max_concurrent: int = 3,
    ):
        self._provider_config = provider_config
        self._provider = create_provider(provider_config)
        self._search = search
        self._config = config
        self._current_date = current_date
        self._semaphore = asyncio.Semaphore(max_concurrent)

    async def execute(self, tasks: list[SubTask]) -> TeamResult:
        """Execute research sub-tasks in parallel (mirrors TeamManager.execute).

        Args:
            tasks: List of research SubTasks with specialist assignments.

        Returns:
            TeamResult with SubTaskResults containing research briefs.
        """
        start_time = time.time()
        results: list[SubTaskResult] = []

        # Execute all tasks with semaphore-based concurrency control
        coros = [self._execute_task(t) for t in tasks]
        raw_results = await asyncio.gather(*coros, return_exceptions=True)

        for task, result in zip(tasks, raw_results):
            if isinstance(result, Exception):
                results.append(SubTaskResult(
                    task_id=task.id,
                    output=f"Error: {result}",
                    success=False,
                    error=str(result),
                ))
            else:
                results.append(result)

        total_duration = time.time() - start_time
        sequential_time = sum(r.duration for r in results)
        speedup = sequential_time / total_duration if total_duration > 0 else 1.0

        return TeamResult(
            subtask_results=results,
            total_duration=total_duration,
            parallel_speedup=speedup,
        )

    async def _execute_task(self, task: SubTask) -> SubTaskResult:
        """Execute a single research task with semaphore control."""
        async with self._semaphore:
            start = time.time()
            try:
                # Parse specialist type and query from task description
                specialist, query = self._parse_task_description(task)
                output = await self._run_specialist(specialist, query)
                return SubTaskResult(
                    task_id=task.id,
                    output=output,
                    duration=time.time() - start,
                    success=True,
                )
            except Exception as e:
                return SubTaskResult(
                    task_id=task.id,
                    output=f"Research failed: {e}",
                    duration=time.time() - start,
                    success=False,
                    error=str(e),
                )

    def _parse_task_description(self, task: SubTask) -> tuple[str, str]:
        """Extract specialist type and query from SubTask description."""
        desc = task.description
        # Format: "[specialist] query text"
        if desc.startswith("[") and "]" in desc:
            end = desc.index("]")
            specialist = desc[1:end]
            query = desc[end + 1:].strip()
        else:
            specialist = "evidence-gatherer"
            query = desc
        return specialist, query

    async def _run_specialist(self, specialist: str, query: str) -> str:
        """Run a single specialist using humanize-loop's provider_chat."""
        logger.info("Specialist [%s]: %s", specialist, query[:60])

        system_prompt = get_specialist_prompt(specialist, self._current_date)

        # Generate and execute searches
        search_queries = await self._plan_searches(query, specialist)
        search_context = ""
        all_sources = []

        for sq in search_queries[:self._config.max_search_calls_per_specialist]:
            results = await self._search.search(sq)
            if results:
                formatted = self._search.format_results(results)
                search_context += f"\n### Search: {sq}\n{formatted}\n"
                all_sources.extend([r.url for r in results if r.url])

        # Synthesize using provider_chat (humanize-loop's unified interface)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": (
                f"## Research Question\n{query}\n\n"
                f"## Search Results\n{search_context}\n\n"
                "Synthesize your findings into a comprehensive research brief. "
                "Follow the output format specified in your instructions."
            )},
        ]

        content = await provider_chat(
            self._provider, messages, model=self._provider_config.model,
            max_tokens=self._config.researcher.max_tokens,
        )
        return content

    async def _plan_searches(self, query: str, specialist: str) -> list[str]:
        """Generate search queries using provider_chat."""
        focus_descriptions = {
            "evidence-gatherer": "specific facts, statistics, numbers from authoritative sources",
            "mechanism-explorer": "causal mechanisms, theoretical frameworks, 'why/how' explanations",
            "comparator": "comparisons, benchmarks, rankings, head-to-head evaluations",
            "critic": "counterarguments, limitations, risks, opposing views",
            "horizon-scanner": "latest developments, emerging trends, future predictions",
        }
        focus = focus_descriptions.get(specialist, "relevant information")

        messages = [
            {"role": "system", "content": (
                f"Generate 3-4 web search queries to find {focus} about the topic below. "
                "Return ONLY the queries, one per line. "
                "If the topic is in Chinese, include searches in both Chinese and English. "
                "Write self-contained queries that work as web searches."
            )},
            {"role": "user", "content": query},
        ]

        response = await provider_chat(
            self._provider, messages, model=self._provider_config.model, max_tokens=300,
        )
        queries = [q.strip().strip("-•*\"'") for q in response.strip().split("\n") if q.strip()]
        return queries[:4]


class Researcher:
    """Multi-specialist researcher with parallel execution via humanize-loop teams.

    Adapts humanize-loop's Agent Teams pattern:
    - Creates SubTasks for each specialist assignment
    - Executes via ResearchTeamManager (parallel with semaphore)
    - Converts SubTaskResults back to ResearchBriefs
    """

    def __init__(
        self,
        llm: LLMClient,
        search: TavilySearch,
        config: PipelineConfig,
        current_date: str = "",
    ):
        self.llm = llm
        self.search = search
        self.config = config
        self.current_date = current_date

        # Create the team manager using humanize-loop's provider
        self._team = ResearchTeamManager(
            provider_config=llm.provider_config,
            search=search,
            config=config,
            current_date=current_date,
            max_concurrent=3,
        )

    async def run_parallel(self, research_queries: list[dict]) -> list[ResearchBrief]:
        """Execute research queries as parallel SubTasks via team manager.

        Args:
            research_queries: List of query dicts from the planner.

        Returns:
            List of ResearchBrief objects.
        """
        logger.info("=== Research Phase: %d queries ===", len(research_queries))

        # Sort by priority
        priority_order = {"high": 0, "medium": 1, "low": 2}
        sorted_queries = sorted(
            research_queries,
            key=lambda q: priority_order.get(q.get("priority", "medium"), 1),
        )

        # Convert research queries to humanize-loop SubTasks
        subtasks = []
        for i, rq in enumerate(sorted_queries):
            specialist = rq.get("specialist", "evidence-gatherer")
            query = rq.get("query", "")
            subtasks.append(SubTask(
                id=f"{specialist}-{i}",
                description=f"[{specialist}] {query}",
                priority=priority_order.get(rq.get("priority", "medium"), 1),
            ))

        # Execute via team manager
        team_result = await self._team.execute(subtasks)

        # Convert SubTaskResults to ResearchBriefs
        briefs = []
        for task, sub_result in zip(subtasks, team_result.subtask_results):
            if sub_result.success:
                specialist, query = self._team._parse_task_description(task)
                target_section = sorted_queries[subtasks.index(task)].get("target_section", "")
                briefs.append(ResearchBrief(
                    specialist=specialist,
                    query=query,
                    target_section=target_section,
                    content=sub_result.output,
                ))
            else:
                logger.warning("Task %s failed: %s", sub_result.task_id, sub_result.error)

        logger.info(
            "Research complete: %d/%d briefs (%.1fx speedup)",
            len(briefs), len(subtasks), team_result.parallel_speedup,
        )
        return briefs
