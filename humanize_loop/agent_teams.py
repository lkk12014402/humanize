"""Agent Teams — multi-agent parallel task execution.

Implements Humanize's Agent Teams pattern:
- Team leader splits work into independent, parallelizable sub-tasks
- Sub-agents execute tasks concurrently with isolated tool registries
- Coordinator aggregates results and detects file conflicts

Architecture:
  ┌─────────────────────────────────────────┐
  │           RLCR Controller               │
  │  (decides when to use team mode)        │
  └───────────────┬─────────────────────────┘
                  │ plan + feedback
                  ▼
  ┌─────────────────────────────────────────┐
  │           TaskSplitter                  │
  │  (LLM splits plan into sub-tasks)      │
  └───────────────┬─────────────────────────┘
                  │ [task1, task2, task3, ...]
                  ▼
  ┌─────────────────────────────────────────┐
  │           TeamManager                   │
  │  ┌────────┐ ┌────────┐ ┌────────┐     │
  │  │Agent 1 │ │Agent 2 │ │Agent 3 │     │
  │  │(tools) │ │(tools) │ │(tools) │     │
  │  └────┬───┘ └────┬───┘ └────┬───┘     │
  │       ▼          ▼          ▼          │
  │  [result1]  [result2]  [result3]       │
  └───────────────┬─────────────────────────┘
                  │ aggregated results
                  ▼
  ┌─────────────────────────────────────────┐
  │         TeamCoordinator                 │
  │  (merge results, detect conflicts)     │
  └─────────────────────────────────────────┘

Usage in RLCR loop:
  - Enable via config.enable_agent_teams = True
  - Threshold: activate team mode when plan has >3 independent tasks
  - Controller detects parallelizable work and delegates to TeamManager
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .adapters.nanobot_bridge import ProviderConfig, create_provider, provider_chat


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SubTask:
    """A parallelizable sub-task for a team member."""
    id: str
    description: str
    files_owned: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    priority: int = 0  # Lower = higher priority


@dataclass
class SubTaskResult:
    """Result from a single sub-agent."""
    task_id: str
    output: str
    tools_used: list[str] = field(default_factory=list)
    files_modified: list[str] = field(default_factory=list)
    duration: float = 0.0
    success: bool = True
    error: str = ""


@dataclass
class TeamResult:
    """Aggregated result from all team members."""
    subtask_results: list[SubTaskResult] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    total_duration: float = 0.0
    parallel_speedup: float = 1.0

    @property
    def summary(self) -> str:
        """Generate a combined summary for the reviewer."""
        parts = [f"# Team Execution Summary ({len(self.subtask_results)} sub-tasks)\n"]
        parts.append(f"Total wall time: {self.total_duration:.1f}s")
        parts.append(f"Parallel speedup: {self.parallel_speedup:.1f}x\n")

        if self.conflicts:
            parts.append("## ⚠️ File Conflicts Detected\n")
            for c in self.conflicts:
                parts.append(f"- {c}")
            parts.append("")

        for r in self.subtask_results:
            status = "✅" if r.success else "❌"
            parts.append(f"## {status} Task: {r.task_id} ({r.duration:.1f}s)")
            parts.append(r.output[:2000])
            if r.files_modified:
                parts.append(f"\nFiles modified: {', '.join(r.files_modified)}")
            parts.append("")

        return "\n".join(parts)


# ---------------------------------------------------------------------------
# TaskSplitter — Uses LLM to decompose plan into parallel sub-tasks
# ---------------------------------------------------------------------------

class TaskSplitter:
    """Splits a plan into independent, parallelizable sub-tasks.
    
    Uses an LLM to analyze the plan and identify:
    - Which tasks are independent (can run in parallel)
    - File ownership (prevent conflicts)
    - Dependencies (must run sequentially)
    """

    def __init__(self, provider_config: ProviderConfig):
        self._provider = create_provider(provider_config)
        self._config = provider_config

    async def split(self, plan: str, max_tasks: int = 6) -> list[SubTask]:
        """Split plan into sub-tasks.
        
        Returns list of SubTask objects with file ownership boundaries.
        """
        prompt = self._build_split_prompt(plan, max_tasks)
        messages = [
            {"role": "system", "content": (
                "You are a task decomposition expert. Your job is to split "
                "implementation plans into independent, parallelizable sub-tasks. "
                "Each sub-task must have clear file ownership to prevent conflicts."
            )},
            {"role": "user", "content": prompt},
        ]

        output = await provider_chat(
            self._provider, messages, model=self._config.model
        )
        return self._parse_tasks(output)

    def _build_split_prompt(self, plan: str, max_tasks: int) -> str:
        return f"""# Task Decomposition Request

## Plan to Split

{plan}

## Instructions

Split this plan into independent sub-tasks that can be executed IN PARALLEL.

Rules:
1. Maximum {max_tasks} sub-tasks
2. Each sub-task must own specific files (no two tasks edit the same file)
3. If tasks MUST be sequential, mark dependencies
4. Each task should be self-contained with clear acceptance criteria

## Output Format (STRICT — one task per block)

```
TASK_START
ID: task-1
DESCRIPTION: <clear description of what to implement>
FILES: <comma-separated list of files this task owns>
DEPENDS: <comma-separated task IDs, or "none">
PRIORITY: <0=highest, 1, 2...>
TASK_END
```

Repeat for each sub-task. Output ONLY the task blocks, nothing else.
"""

    def _parse_tasks(self, output: str) -> list[SubTask]:
        """Parse TASK_START/TASK_END blocks from LLM output."""
        tasks = []
        lines = output.splitlines()
        in_task = False
        current: dict[str, Any] = {}

        for line in lines:
            stripped = line.strip()
            if "TASK_START" in stripped:
                in_task = True
                current = {}
                continue
            if "TASK_END" in stripped:
                in_task = False
                if "id" in current:
                    tasks.append(SubTask(
                        id=current.get("id", f"task-{len(tasks)}"),
                        description=current.get("description", ""),
                        files_owned=[f.strip() for f in current.get("files", "").split(",") if f.strip()],
                        dependencies=[d.strip() for d in current.get("depends", "").split(",") if d.strip() and d.strip() != "none"],
                        priority=int(current.get("priority", 0)),
                    ))
                continue
            if in_task and ":" in stripped:
                key, value = stripped.split(":", 1)
                current[key.strip().lower()] = value.strip()

        return tasks


# ---------------------------------------------------------------------------
# TeamManager — Executes sub-tasks in parallel
# ---------------------------------------------------------------------------

class TeamManager:
    """Manages parallel execution of sub-tasks by independent agents.
    
    Each sub-agent gets:
    - Its own tool registry (isolated file state)
    - A focused system prompt (only its task + file boundaries)
    - Full tool access (exec, read_file, edit_file, etc.)
    
    Concurrency control:
    - max_concurrent limits simultaneous agents
    - Dependency ordering ensures sequential tasks wait
    """

    def __init__(
        self,
        provider_config: ProviderConfig,
        project_root: Path,
        max_concurrent: int = 4,
        max_iterations_per_agent: int = 20,
        skills_context: str = "",
    ):
        self._provider_config = provider_config
        self._project_root = project_root
        self._max_concurrent = max_concurrent
        self._max_iterations = max_iterations_per_agent
        self._skills_context = skills_context
        self._semaphore = asyncio.Semaphore(max_concurrent)

    async def execute(self, tasks: list[SubTask], plan: str = "") -> TeamResult:
        """Execute sub-tasks with dependency ordering and parallelism.
        
        Tasks without dependencies run in parallel (bounded by semaphore).
        Tasks with dependencies wait for their prerequisites.
        """
        start_time = time.time()

        # Build dependency graph
        completed: dict[str, SubTaskResult] = {}
        pending = {t.id: t for t in tasks}
        results: list[SubTaskResult] = []

        # Process in waves: tasks whose deps are all satisfied
        while pending:
            # Find ready tasks (all dependencies completed)
            ready = [
                t for t in pending.values()
                if all(d in completed for d in t.dependencies)
            ]

            if not ready:
                # Deadlock — remaining tasks have unresolvable deps
                for t in pending.values():
                    results.append(SubTaskResult(
                        task_id=t.id,
                        output=f"BLOCKED: unresolved dependencies {t.dependencies}",
                        success=False,
                        error="dependency_deadlock",
                    ))
                break

            # Sort ready tasks by priority
            ready.sort(key=lambda t: t.priority)

            # Execute ready tasks in parallel
            wave_results = await asyncio.gather(
                *[self._execute_task(t, plan) for t in ready],
                return_exceptions=True,
            )

            for task, result in zip(ready, wave_results):
                if isinstance(result, Exception):
                    sub_result = SubTaskResult(
                        task_id=task.id,
                        output=f"Error: {result}",
                        success=False,
                        error=str(result),
                    )
                else:
                    sub_result = result

                completed[task.id] = sub_result
                results.append(sub_result)
                del pending[task.id]

        total_duration = time.time() - start_time
        sequential_time = sum(r.duration for r in results)
        speedup = sequential_time / total_duration if total_duration > 0 else 1.0

        # Detect file conflicts
        conflicts = self._detect_conflicts(results)

        return TeamResult(
            subtask_results=results,
            conflicts=conflicts,
            total_duration=total_duration,
            parallel_speedup=speedup,
        )

    async def _execute_task(self, task: SubTask, plan: str) -> SubTaskResult:
        """Execute a single sub-task with its own agent."""
        async with self._semaphore:
            start = time.time()
            try:
                output, tools_used = await self._run_subagent(task, plan)
                files_modified = self._extract_modified_files(output)
                return SubTaskResult(
                    task_id=task.id,
                    output=output,
                    tools_used=tools_used,
                    files_modified=files_modified,
                    duration=time.time() - start,
                    success=True,
                )
            except Exception as e:
                return SubTaskResult(
                    task_id=task.id,
                    output=f"Agent error: {e}",
                    duration=time.time() - start,
                    success=False,
                    error=str(e),
                )

    async def _run_subagent(self, task: SubTask, plan: str) -> tuple[str, list[str]]:
        """Run a sub-agent using nanobot's AgentRunner."""
        try:
            from nanobot.agent.runner import AgentRunner, AgentRunSpec
            from nanobot.agent.hook import AgentHook
            from nanobot.agent.tools.registry import ToolRegistry
            from nanobot.agent.tools.context import ToolContext
            from nanobot.agent.tools.loader import ToolLoader
            from nanobot.agent.tools.file_state import FileStates
            from nanobot.config.schema import ToolsConfig

            # Create isolated provider and tools for this agent
            provider = create_provider(self._provider_config)
            registry = ToolRegistry()
            ctx = ToolContext(
                config=ToolsConfig(),
                workspace=str(self._project_root),
                file_state_store=FileStates(),
            )
            ToolLoader().load(ctx, registry, scope="subagent")

            runner = AgentRunner(provider)

            system_prompt = self._build_subagent_prompt(task)
            user_prompt = self._build_task_prompt(task, plan)

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            result = await runner.run(AgentRunSpec(
                initial_messages=messages,
                tools=registry,
                model=self._provider_config.model,
                max_iterations=self._max_iterations,
                max_tool_result_chars=16000,
                hook=AgentHook(),
                max_iterations_message="Max iterations. Summarize your progress.",
                error_message=None,
                workspace=self._project_root,
                temperature=self._provider_config.temperature,
                reasoning_effort=self._provider_config.effort,
            ))

            final = result.final_content or "Sub-agent completed but produced no output."
            return final, result.tools_used

        except ImportError:
            # Fallback to simple chat if nanobot agent infra unavailable
            provider = create_provider(self._provider_config)
            prompt = self._build_task_prompt(task, plan)
            messages = [
                {"role": "system", "content": self._build_subagent_prompt(task)},
                {"role": "user", "content": prompt},
            ]
            output = await provider_chat(
                provider, messages, model=self._provider_config.model
            )
            return output, []

    def _build_subagent_prompt(self, task: SubTask) -> str:
        """Build system prompt for a sub-agent."""
        files_section = ""
        if task.files_owned:
            files_section = (
                "\n## File Ownership (CRITICAL)\n\n"
                "You are ONLY allowed to modify these files:\n"
                + "\n".join(f"- {f}" for f in task.files_owned)
                + "\n\nDo NOT modify any files outside this list. "
                "Other team members own those files.\n"
            )

        return f"""# Team Member — Sub-Agent

You are a team member executing a specific sub-task as part of a larger plan.

## Your Task ID: {task.id}

## Your Role
- Execute ONLY your assigned task
- Use tools to actually implement (not just plan)
- Do NOT work on other tasks
- Stay within your file boundaries
{files_section}
{self._skills_context}
## Working Directory: {self._project_root}

## Important Rules
1. Focus ONLY on your task — ignore other parts of the plan
2. Do NOT modify files owned by other team members
3. If blocked by a dependency, explain clearly what you need
4. Provide a clear summary of what you accomplished
"""

    def _build_task_prompt(self, task: SubTask, plan: str) -> str:
        """Build the user prompt for a sub-task."""
        return f"""# Your Sub-Task

## Task ID: {task.id}

## Description

{task.description}

## Files You Own

{chr(10).join(f'- {f}' for f in task.files_owned) if task.files_owned else '(no specific file restriction)'}

## Context (Original Plan)

{plan[:3000]}

## Instructions

1. Implement the described changes
2. Test/verify your work
3. Provide a summary of what you did
"""

    def _extract_modified_files(self, output: str) -> list[str]:
        """Extract file paths mentioned as modified in agent output."""
        files = []
        for line in output.splitlines():
            # Common patterns: "Modified: path", "Edited: path", "Created: path"
            for prefix in ("Modified:", "Edited:", "Created:", "Files modified:"):
                if prefix.lower() in line.lower():
                    # Extract paths after the prefix
                    rest = line.split(":", 1)[-1].strip()
                    for part in rest.split(","):
                        p = part.strip().strip("`'\"")
                        if p and ("/" in p or "." in p):
                            files.append(p)
        return files

    def _detect_conflicts(self, results: list[SubTaskResult]) -> list[str]:
        """Detect file conflicts (multiple agents modified same file)."""
        file_owners: dict[str, list[str]] = {}
        for r in results:
            for f in r.files_modified:
                file_owners.setdefault(f, []).append(r.task_id)

        conflicts = []
        for f, owners in file_owners.items():
            if len(owners) > 1:
                conflicts.append(
                    f"File `{f}` was modified by multiple agents: {owners}"
                )
        return conflicts


# ---------------------------------------------------------------------------
# TeamCoordinator — High-level API for the RLCR controller
# ---------------------------------------------------------------------------

class TeamCoordinator:
    """High-level coordinator that integrates task splitting + team execution.
    
    Used by the RLCR controller when agent_teams mode is active.
    
    Flow:
    1. Receives plan/task from controller
    2. Asks LLM to split into sub-tasks (TaskSplitter)
    3. Validates split (checks file conflicts preemptively)
    4. Executes sub-tasks in parallel (TeamManager)
    5. Returns aggregated TeamResult
    """

    def __init__(
        self,
        provider_config: ProviderConfig,
        project_root: Path,
        max_concurrent: int = 4,
        max_tasks: int = 6,
        min_tasks_for_team: int = 2,
        skills_context: str = "",
    ):
        self._splitter = TaskSplitter(provider_config)
        self._manager = TeamManager(
            provider_config=provider_config,
            project_root=project_root,
            max_concurrent=max_concurrent,
            skills_context=skills_context,
        )
        self._max_tasks = max_tasks
        self._min_tasks = min_tasks_for_team

    async def should_use_team(self, plan: str) -> bool:
        """Quick heuristic: should we use team mode for this plan?
        
        Criteria:
        - Plan has multiple independent steps (numbered items)
        - Plan touches multiple files/modules
        - No strong sequential dependencies
        """
        # Simple heuristic: count numbered steps or bullet points
        lines = plan.splitlines()
        steps = sum(1 for l in lines if l.strip()[:2] in ("1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.", "- "))
        # If there are enough independent-looking steps, suggest team mode
        return steps >= self._min_tasks

    async def execute(self, plan: str) -> TeamResult:
        """Full team execution: split → execute → aggregate."""
        # Step 1: Split plan into sub-tasks
        tasks = await self._splitter.split(plan, max_tasks=self._max_tasks)

        if len(tasks) < self._min_tasks:
            # Not enough parallelizable work — single agent is better
            # Return empty result to signal controller should use normal mode
            return TeamResult()

        # Step 2: Validate (check for overlapping file ownership)
        self._validate_ownership(tasks)

        # Step 3: Execute in parallel
        result = await self._manager.execute(tasks, plan)

        return result

    def _validate_ownership(self, tasks: list[SubTask]) -> None:
        """Check and fix overlapping file ownership before execution."""
        file_owners: dict[str, list[str]] = {}
        for task in tasks:
            for f in task.files_owned:
                file_owners.setdefault(f, []).append(task.id)

        # If a file is claimed by multiple tasks, assign to first only
        for f, owners in file_owners.items():
            if len(owners) > 1:
                for task in tasks:
                    if task.id != owners[0] and f in task.files_owned:
                        task.files_owned.remove(f)
