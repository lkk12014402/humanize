"""Tests for Agent Teams — parallel multi-agent execution."""

import asyncio
from pathlib import Path
from unittest.mock import patch, AsyncMock

import pytest

from humanize_loop.agent_teams import (
    SubTask,
    SubTaskResult,
    TeamResult,
    TaskSplitter,
    TeamManager,
    TeamCoordinator,
)
from humanize_loop.adapters.nanobot_bridge import ProviderConfig


# ---------------------------------------------------------------------------
# SubTask / TeamResult data structure tests
# ---------------------------------------------------------------------------

class TestDataStructures:
    def test_subtask_creation(self):
        task = SubTask(
            id="task-1",
            description="Implement quantization",
            files_owned=["quantizer.py", "config.py"],
            dependencies=[],
            priority=0,
        )
        assert task.id == "task-1"
        assert len(task.files_owned) == 2
        assert task.dependencies == []

    def test_team_result_summary(self):
        result = TeamResult(
            subtask_results=[
                SubTaskResult(
                    task_id="task-1",
                    output="Implemented feature A.",
                    tools_used=["exec", "edit_file"],
                    files_modified=["a.py"],
                    duration=10.0,
                    success=True,
                ),
                SubTaskResult(
                    task_id="task-2",
                    output="Implemented feature B.",
                    tools_used=["exec"],
                    files_modified=["b.py"],
                    duration=8.0,
                    success=True,
                ),
            ],
            total_duration=12.0,
            parallel_speedup=1.5,
        )
        summary = result.summary
        assert "2 sub-tasks" in summary
        assert "task-1" in summary
        assert "task-2" in summary
        assert "feature A" in summary
        assert "1.5x" in summary

    def test_team_result_with_conflicts(self):
        result = TeamResult(
            subtask_results=[
                SubTaskResult(task_id="t1", output="Done", files_modified=["shared.py"]),
                SubTaskResult(task_id="t2", output="Done", files_modified=["shared.py"]),
            ],
            conflicts=["File `shared.py` was modified by multiple agents: ['t1', 't2']"],
        )
        summary = result.summary
        assert "Conflicts Detected" in summary
        assert "shared.py" in summary

    def test_empty_team_result(self):
        result = TeamResult()
        assert result.subtask_results == []
        assert result.summary  # Should still produce some text


# ---------------------------------------------------------------------------
# TaskSplitter tests
# ---------------------------------------------------------------------------

class TestTaskSplitter:
    def test_parse_tasks_from_output(self):
        splitter = TaskSplitter(ProviderConfig(model="mock"))
        output = """
TASK_START
ID: task-quantize
DESCRIPTION: Implement NVFP4 quantization for the model
FILES: auto_round/quantizer.py, auto_round/config.py
DEPENDS: none
PRIORITY: 0
TASK_END

TASK_START
ID: task-eval
DESCRIPTION: Run accuracy evaluation on lambada_openai
FILES: eval/run_eval.py, eval/config.json
DEPENDS: task-quantize
PRIORITY: 1
TASK_END

TASK_START
ID: task-benchmark
DESCRIPTION: Run inference benchmark with TensorRT-LLM
FILES: benchmark/run_bench.py
DEPENDS: task-quantize
PRIORITY: 1
TASK_END
"""
        tasks = splitter._parse_tasks(output)
        assert len(tasks) == 3
        assert tasks[0].id == "task-quantize"
        assert tasks[0].files_owned == ["auto_round/quantizer.py", "auto_round/config.py"]
        assert tasks[0].dependencies == []
        assert tasks[1].id == "task-eval"
        assert tasks[1].dependencies == ["task-quantize"]
        assert tasks[2].id == "task-benchmark"
        assert "benchmark/run_bench.py" in tasks[2].files_owned

    def test_parse_empty_output(self):
        splitter = TaskSplitter(ProviderConfig(model="mock"))
        tasks = splitter._parse_tasks("No tasks here")
        assert tasks == []

    def test_split_calls_provider(self):
        splitter = TaskSplitter(ProviderConfig(model="mock"))

        async def mock_chat(provider, messages, **kwargs):
            return """TASK_START
ID: t1
DESCRIPTION: Do thing 1
FILES: a.py
DEPENDS: none
PRIORITY: 0
TASK_END"""

        with patch("humanize_loop.agent_teams.provider_chat", side_effect=mock_chat):
            tasks = asyncio.run(splitter.split("# Plan\n1. Do thing 1"))
        
        assert len(tasks) == 1
        assert tasks[0].id == "t1"


# ---------------------------------------------------------------------------
# TeamManager tests
# ---------------------------------------------------------------------------

class TestTeamManager:
    def test_detect_conflicts(self):
        manager = TeamManager(
            provider_config=ProviderConfig(model="mock"),
            project_root=Path("/tmp"),
        )
        results = [
            SubTaskResult(task_id="t1", output="", files_modified=["shared.py", "a.py"]),
            SubTaskResult(task_id="t2", output="", files_modified=["shared.py", "b.py"]),
            SubTaskResult(task_id="t3", output="", files_modified=["c.py"]),
        ]
        conflicts = manager._detect_conflicts(results)
        assert len(conflicts) == 1
        assert "shared.py" in conflicts[0]
        assert "t1" in conflicts[0] and "t2" in conflicts[0]

    def test_extract_modified_files(self):
        manager = TeamManager(
            provider_config=ProviderConfig(model="mock"),
            project_root=Path("/tmp"),
        )
        output = """
I completed the implementation.

Modified: auto_round/quantizer.py
Created: tests/test_nvfp4.py
Files modified: config.py, utils/helpers.py
"""
        files = manager._extract_modified_files(output)
        assert "auto_round/quantizer.py" in files
        assert "tests/test_nvfp4.py" in files
        assert "config.py" in files

    def test_execute_parallel_no_deps(self):
        """Tasks without dependencies execute in parallel."""
        manager = TeamManager(
            provider_config=ProviderConfig(model="mock"),
            project_root=Path("/tmp"),
        )

        async def mock_subagent(task, plan):
            await asyncio.sleep(0.01)  # Simulate work
            return f"Completed {task.id}", ["exec"]

        manager._run_subagent = mock_subagent

        tasks = [
            SubTask(id="t1", description="Task 1"),
            SubTask(id="t2", description="Task 2"),
            SubTask(id="t3", description="Task 3"),
        ]

        result = asyncio.run(manager.execute(tasks, "plan"))
        assert len(result.subtask_results) == 3
        assert all(r.success for r in result.subtask_results)
        # Parallel speedup should be > 1
        assert result.parallel_speedup >= 1.0

    def test_execute_with_dependencies(self):
        """Dependent tasks execute in correct order."""
        manager = TeamManager(
            provider_config=ProviderConfig(model="mock"),
            project_root=Path("/tmp"),
        )

        execution_order = []

        async def mock_subagent(task, plan):
            execution_order.append(task.id)
            await asyncio.sleep(0.01)
            return f"Done {task.id}", []

        manager._run_subagent = mock_subagent

        tasks = [
            SubTask(id="t1", description="First", dependencies=[]),
            SubTask(id="t2", description="Second", dependencies=["t1"]),
            SubTask(id="t3", description="Third", dependencies=["t2"]),
        ]

        result = asyncio.run(manager.execute(tasks, "plan"))
        assert len(result.subtask_results) == 3
        # Verify order: t1 before t2, t2 before t3
        assert execution_order.index("t1") < execution_order.index("t2")
        assert execution_order.index("t2") < execution_order.index("t3")

    def test_execute_handles_failure(self):
        """Failed sub-agent doesn't crash the team."""
        manager = TeamManager(
            provider_config=ProviderConfig(model="mock"),
            project_root=Path("/tmp"),
        )

        async def mock_subagent(task, plan):
            if task.id == "t2":
                raise RuntimeError("GPU out of memory")
            return f"Done {task.id}", []

        manager._run_subagent = mock_subagent

        tasks = [
            SubTask(id="t1", description="OK task"),
            SubTask(id="t2", description="Failing task"),
        ]

        result = asyncio.run(manager.execute(tasks, "plan"))
        assert len(result.subtask_results) == 2
        assert result.subtask_results[0].success  # t1 OK
        assert not result.subtask_results[1].success  # t2 failed
        assert "GPU out of memory" in result.subtask_results[1].error


# ---------------------------------------------------------------------------
# TeamCoordinator tests
# ---------------------------------------------------------------------------

class TestTeamCoordinator:
    def test_should_use_team_simple_plan(self):
        coord = TeamCoordinator(
            provider_config=ProviderConfig(model="mock"),
            project_root=Path("/tmp"),
            min_tasks_for_team=3,
        )
        # Simple plan with few steps
        simple = "# Plan\n\n1. Do one thing\n"
        assert not asyncio.run(coord.should_use_team(simple))

    def test_should_use_team_complex_plan(self):
        coord = TeamCoordinator(
            provider_config=ProviderConfig(model="mock"),
            project_root=Path("/tmp"),
            min_tasks_for_team=3,
        )
        # Complex plan with many steps
        complex_plan = "# Plan\n\n1. Step A\n2. Step B\n3. Step C\n4. Step D\n5. Step E\n"
        assert asyncio.run(coord.should_use_team(complex_plan))

    def test_validate_ownership_resolves_conflicts(self):
        coord = TeamCoordinator(
            provider_config=ProviderConfig(model="mock"),
            project_root=Path("/tmp"),
        )
        tasks = [
            SubTask(id="t1", description="", files_owned=["shared.py", "a.py"]),
            SubTask(id="t2", description="", files_owned=["shared.py", "b.py"]),
        ]
        coord._validate_ownership(tasks)
        # shared.py should only belong to t1 (first claimer)
        assert "shared.py" in tasks[0].files_owned
        assert "shared.py" not in tasks[1].files_owned

    def test_execute_returns_empty_for_small_split(self):
        """If splitter produces too few tasks, return empty result."""
        coord = TeamCoordinator(
            provider_config=ProviderConfig(model="mock"),
            project_root=Path("/tmp"),
            min_tasks_for_team=3,
        )

        async def mock_split(plan, max_tasks):
            return [SubTask(id="t1", description="Only one task")]

        coord._splitter.split = mock_split

        result = asyncio.run(coord.execute("# Plan\nDo stuff"))
        assert result.subtask_results == []  # Signal to use normal mode
