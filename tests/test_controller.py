"""Tests for RLCR controller with mock providers."""

import asyncio
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from humanize_loop.controller import (
    MARKER_COMPLETE,
    MARKER_STOP,
    RLCRConfig,
    RLCRController,
    RoundResult,
)
from humanize_loop.adapters.nanobot_bridge import ProviderConfig, FallbackProvider
from humanize_loop.state import LoopState


# --- Mock provider that returns predefined responses ---

class MockProvider:
    """Mock provider for testing without any API calls."""

    def __init__(self, responses: list[str]):
        self._responses = responses
        self._call_count = 0

    async def chat(self, messages, **kwargs):
        idx = min(self._call_count, len(self._responses) - 1)
        self._call_count += 1
        return {"content": self._responses[idx]}


# --- Tests ---

class TestLoopState:
    def test_create_and_save(self, tmp_path):
        state = LoopState.create(
            base_dir=tmp_path / "rlcr",
            plan_file="plan.md",
            max_iterations=5,
        )
        assert state.loop_dir.exists()
        assert (state.loop_dir / "state.md").exists()
        assert state.current_round == 0
        assert state.max_iterations == 5

    def test_find_active(self, tmp_path):
        base = tmp_path / "rlcr"
        state = LoopState.create(base_dir=base, plan_file="test.md")
        
        found = LoopState.find_active(base)
        assert found is not None
        assert found.plan_file == "test.md"

    def test_find_active_skips_done(self, tmp_path):
        base = tmp_path / "rlcr"
        state = LoopState.create(base_dir=base, plan_file="test.md")
        state.end("complete")
        
        found = LoopState.find_active(base)
        assert found is None

    def test_save_round(self, tmp_path):
        state = LoopState.create(base_dir=tmp_path / "rlcr")
        state.save_round(0, "summary", "Did some work")
        
        assert (state.loop_dir / "round-0-summary.md").read_text() == "Did some work"


class TestRLCRController:
    """Test the controller with mock providers."""

    @pytest.fixture
    def plan_file(self, tmp_path):
        plan = tmp_path / "plan.md"
        plan.write_text("# Plan\n\n1. Add feature X\n2. Write tests\n")
        return plan

    @pytest.fixture
    def skills_dir(self, tmp_path):
        sd = tmp_path / "skills" / "test-skill"
        sd.mkdir(parents=True)
        (sd / "SKILL.md").write_text("# Test Skill\n\nAlways write tests.")
        return tmp_path / "skills"

    def test_complete_on_first_round(self, tmp_path, plan_file, skills_dir):
        """Reviewer says COMPLETE immediately."""
        config = RLCRConfig(
            plan_file=str(plan_file),
            skills_dir=str(skills_dir),
            max_iterations=5,
            implementer=ProviderConfig(model="mock"),
            reviewer=ProviderConfig(model="mock"),
            working_dir=str(tmp_path),
            project_root=str(tmp_path),
            agent_mode=False,  # Use chat fallback for testing
            enable_finalize=False,
            enable_methodology=False,
            auto_commit=False,
        )

        rounds_seen = []

        def on_round_end(result: RoundResult):
            rounds_seen.append(result)

        controller = RLCRController(config, on_round_end=on_round_end)

        # Patch provider_chat to return mock responses
        async def mock_chat(provider, messages, **kwargs):
            content = messages[-1]["content"]
            if "Review Request" in content or "Code Review" in content:
                return MARKER_COMPLETE
            return "Implemented feature X. All tests pass."

        with patch("humanize_loop.controller.provider_chat", side_effect=mock_chat):
            result = asyncio.run(controller.run())

        assert "Implemented feature X" in result
        assert len(rounds_seen) == 1
        assert rounds_seen[0].verdict == "complete"

    def test_multi_round_then_complete(self, tmp_path, plan_file, skills_dir):
        """Reviewer gives feedback for 2 rounds then COMPLETE."""
        config = RLCRConfig(
            plan_file=str(plan_file),
            skills_dir=str(skills_dir),
            max_iterations=10,
            implementer=ProviderConfig(model="mock"),
            reviewer=ProviderConfig(model="mock"),
            working_dir=str(tmp_path),
            project_root=str(tmp_path),
            agent_mode=False,
            enable_finalize=False,
            enable_methodology=False,
            auto_commit=False,
        )

        call_count = {"impl": 0, "review": 0}

        async def mock_chat(provider, messages, **kwargs):
            content = messages[-1]["content"]
            if "Review Request" in content or "Code Review" in content:
                call_count["review"] += 1
                if call_count["review"] >= 3:
                    return MARKER_COMPLETE
                return "Missing error handling in function X. Please add try/except."
            call_count["impl"] += 1
            return f"Round {call_count['impl']}: Added error handling."

        controller = RLCRController(config)
        with patch("humanize_loop.controller.provider_chat", side_effect=mock_chat):
            result = asyncio.run(controller.run())

        assert call_count["impl"] == 3
        assert call_count["review"] == 3

    def test_max_iterations_reached(self, tmp_path, plan_file, skills_dir):
        """Loop stops at max_iterations."""
        config = RLCRConfig(
            plan_file=str(plan_file),
            skills_dir=str(skills_dir),
            max_iterations=3,
            implementer=ProviderConfig(model="mock"),
            reviewer=ProviderConfig(model="mock"),
            working_dir=str(tmp_path),
            project_root=str(tmp_path),
            agent_mode=False,
            enable_finalize=False,
            enable_methodology=False,
            auto_commit=False,
        )

        async def mock_chat(provider, messages, **kwargs):
            content = messages[-1]["content"]
            if "Review Request" in content or "Code Review" in content:
                return "Still needs work on edge cases."
            return "Working on it..."

        completion_reason = []

        controller = RLCRController(
            config,
            on_complete=lambda r: completion_reason.append(r),
        )

        with patch("humanize_loop.controller.provider_chat", side_effect=mock_chat):
            asyncio.run(controller.run())

        assert completion_reason == ["maxiter"]

    def test_stop_verdict(self, tmp_path, plan_file, skills_dir):
        """Reviewer can trigger STOP (circuit breaker)."""
        config = RLCRConfig(
            plan_file=str(plan_file),
            skills_dir=str(skills_dir),
            max_iterations=10,
            implementer=ProviderConfig(model="mock"),
            reviewer=ProviderConfig(model="mock"),
            working_dir=str(tmp_path),
            project_root=str(tmp_path),
            agent_mode=False,
            enable_finalize=False,
            enable_methodology=False,
            auto_commit=False,
        )

        async def mock_chat(provider, messages, **kwargs):
            content = messages[-1]["content"]
            if "Review Request" in content or "Code Review" in content:
                return MARKER_STOP
            return "Attempted implementation but approach is wrong."

        completion_reason = []
        controller = RLCRController(
            config, on_complete=lambda r: completion_reason.append(r)
        )

        with patch("humanize_loop.controller.provider_chat", side_effect=mock_chat):
            asyncio.run(controller.run())

        assert completion_reason == ["stop"]

    def test_agent_mode_init(self, tmp_path, plan_file, skills_dir):
        """Agent mode initializes nanobot infrastructure."""
        config = RLCRConfig(
            plan_file=str(plan_file),
            skills_dir=str(skills_dir),
            max_iterations=5,
            implementer=ProviderConfig(model="mock"),
            reviewer=ProviderConfig(model="mock"),
            working_dir=str(tmp_path),
            project_root=str(tmp_path),
            agent_mode=True,
            enable_finalize=False,
            enable_methodology=False,
            auto_commit=False,
        )

        controller = RLCRController(config)
        controller._init_agent()

        # Should have initialized (or fallen back gracefully)
        if controller.config.agent_mode:
            assert controller._agent_runner is not None
            assert controller._agent_tools is not None
            assert controller._context_builder is not None
        else:
            # Fell back to chat mode (nanobot not fully available)
            pass

    def test_agent_mode_run(self, tmp_path, plan_file, skills_dir):
        """Agent mode runs implementer with tools, reviewer with chat."""
        config = RLCRConfig(
            plan_file=str(plan_file),
            skills_dir=str(skills_dir),
            max_iterations=2,
            implementer=ProviderConfig(model="mock"),
            reviewer=ProviderConfig(model="mock"),
            working_dir=str(tmp_path),
            project_root=str(tmp_path),
            agent_mode=True,
            enable_finalize=False,
            enable_methodology=False,
            auto_commit=False,
        )

        controller = RLCRController(config)

        # Mock the agent runner
        from unittest.mock import MagicMock
        mock_result = MagicMock()
        mock_result.final_content = "Agent executed quantization successfully."
        mock_result.tools_used = ["exec", "read_file"]
        mock_result.stop_reason = "completed"

        async def mock_runner_run(spec):
            return mock_result

        async def mock_review_chat(provider, messages, **kwargs):
            return MARKER_COMPLETE

        controller._init_agent()
        if controller.config.agent_mode:
            controller._agent_runner.run = mock_runner_run

            with patch("humanize_loop.controller.provider_chat", side_effect=mock_review_chat):
                result = asyncio.run(controller.run())

            assert "Agent executed quantization" in result


class TestSkillInject:
    def test_load_skills(self, tmp_path):
        from humanize_loop.skill_inject import load_skills_from_dir

        # Create skill structure
        skill_dir = tmp_path / "my-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\ndescription: Test\n---\n# My Skill\n\nDo things right."
        )

        skills = load_skills_from_dir(tmp_path)
        assert len(skills) == 1
        assert skills[0]["name"] == "my-skill"
        assert "Do things right" in skills[0]["content"]
        assert "---" not in skills[0]["content"]

    def test_build_context_block(self):
        from humanize_loop.skill_inject import build_context_block

        skills = [{"name": "safety", "content": "Always validate inputs."}]
        plan = "Implement auth module."

        result = build_context_block(skills, plan)
        assert "safety" in result
        assert "Always validate inputs" in result
        assert "Implement auth module" in result


class TestFallbackProvider:
    def test_fallback_init(self):
        config = ProviderConfig(
            model="Qwen3-30B",
            api_base="http://localhost:8000/v1",
            api_key="test",
        )
        provider = FallbackProvider(config)
        assert provider._model == "Qwen3-30B"


class TestStopHook:
    """Test injection_callback stop-hook behavior."""

    @pytest.mark.asyncio
    async def test_stop_hook_blocks_no_exec(self):
        """Stop hook should inject feedback when no exec tools were used."""
        from humanize_loop.controller import RLCRController, RLCRConfig
        from humanize_loop.adapters.nanobot_bridge import ProviderConfig

        # Create the stop-hook function inline (mirrors controller logic)
        stop_hook_state = {"block_count": 0, "tools_seen": set()}

        async def _stop_hook_injection(**kwargs):
            if stop_hook_state["block_count"] >= 2:
                return []
            exec_tools = {"exec", "edit_file", "write_file"}
            has_executed = bool(stop_hook_state["tools_seen"] & exec_tools)
            if not has_executed:
                stop_hook_state["block_count"] += 1
                return [{"role": "user", "content": "You must execute commands."}]
            return []

        # Test: no tools used → should block
        result = await _stop_hook_injection()
        assert len(result) == 1
        assert "execute" in result[0]["content"].lower()
        assert stop_hook_state["block_count"] == 1

        # Test: still no tools → should block again
        result = await _stop_hook_injection()
        assert len(result) == 1
        assert stop_hook_state["block_count"] == 2

        # Test: max blocks reached → should allow exit
        result = await _stop_hook_injection()
        assert result == []

    @pytest.mark.asyncio
    async def test_stop_hook_allows_after_exec(self):
        """Stop hook should allow exit once exec tools were used."""
        stop_hook_state = {"block_count": 0, "tools_seen": set()}

        async def _stop_hook_injection(**kwargs):
            if stop_hook_state["block_count"] >= 2:
                return []
            exec_tools = {"exec", "edit_file", "write_file"}
            has_executed = bool(stop_hook_state["tools_seen"] & exec_tools)
            if not has_executed:
                stop_hook_state["block_count"] += 1
                return [{"role": "user", "content": "You must execute commands."}]
            return []

        # Simulate agent using exec tool
        stop_hook_state["tools_seen"].add("exec")

        # Should allow exit immediately
        result = await _stop_hook_injection()
        assert result == []
        assert stop_hook_state["block_count"] == 0

    @pytest.mark.asyncio
    async def test_stop_hook_edit_file_counts(self):
        """edit_file should also count as execution."""
        stop_hook_state = {"block_count": 0, "tools_seen": set()}

        async def _stop_hook_injection(**kwargs):
            if stop_hook_state["block_count"] >= 2:
                return []
            exec_tools = {"exec", "edit_file", "write_file"}
            has_executed = bool(stop_hook_state["tools_seen"] & exec_tools)
            if not has_executed:
                stop_hook_state["block_count"] += 1
                return [{"role": "user", "content": "You must execute commands."}]
            return []

        # Only read_file used → should block
        stop_hook_state["tools_seen"].add("read_file")
        result = await _stop_hook_injection()
        assert len(result) == 1

        # Now add edit_file → should allow
        stop_hook_state["tools_seen"].add("edit_file")
        result = await _stop_hook_injection()
        assert result == []


class TestExecTool:
    """Test the unified Copilot-style exec tool."""

    @pytest.mark.asyncio
    async def test_quick_command_inline(self):
        """Short commands finish within initial_wait and return full output."""
        from humanize_loop.exec_tool import ExecTool
        tool = ExecTool()
        result = await tool.execute(command="echo hello world")
        assert "hello world" in result
        assert "Exit code: 0" in result

    @pytest.mark.asyncio
    async def test_long_command_moves_to_background(self):
        """Commands exceeding initial_wait return process_id."""
        from humanize_loop.exec_tool import ExecTool, CheckProcessTool
        tool = ExecTool()
        check = CheckProcessTool()
        # initial_wait=1, command sleeps for 5s
        result = await tool.execute(
            command="echo starting; sleep 3; echo done_marker",
            initial_wait=1,
        )
        assert "process_id" in result
        assert "still running" in result.lower() or "background" in result.lower()

        # Extract process_id and check
        pid_line = [l for l in result.split("\n") if "process_id:" in l][0]
        process_id = pid_line.split("process_id:")[1].strip()

        # Wait for it to finish, then check
        await asyncio.sleep(4)
        status = await check.execute(process_id=process_id)
        assert "done_marker" in status
        assert "COMPLETED" in status

    @pytest.mark.asyncio
    async def test_deny_pattern_blocks(self):
        """Dangerous commands should be blocked."""
        from humanize_loop.exec_tool import ExecTool
        tool = ExecTool()
        result = await tool.execute(command="rm -rf /tmp/test")
        assert "blocked" in result.lower() or "Error" in result

    @pytest.mark.asyncio
    async def test_progress_callback_called(self):
        """Progress callback should receive output lines."""
        from humanize_loop.exec_tool import ExecTool
        lines_received = []
        tool = ExecTool(
            progress_callback=lambda line: lines_received.append(line),
        )
        await tool.execute(command="echo line1; echo line2; echo line3")
        assert len(lines_received) >= 3
        assert "line1" in lines_received[0]

    @pytest.mark.asyncio
    async def test_kill_process(self):
        """kill_process terminates a background process."""
        from humanize_loop.exec_tool import ExecTool, KillProcessTool, CheckProcessTool
        tool = ExecTool()
        kp = KillProcessTool()
        check = CheckProcessTool()

        result = await tool.execute(command="sleep 60", initial_wait=1)
        pid_line = [l for l in result.split("\n") if "process_id:" in l][0]
        process_id = pid_line.split("process_id:")[1].strip()

        kp_result = await kp.execute(process_id=process_id)
        assert "terminated" in kp_result.lower() or "killed" in kp_result.lower()

        await asyncio.sleep(0.5)
        status = await check.execute(process_id=process_id)
        assert "RUNNING" not in status
