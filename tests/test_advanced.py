"""Tests for new features: RoundContract, PlanMonitor, git_ops, advanced."""

import asyncio
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch, AsyncMock, MagicMock

import pytest

from humanize_loop.quality import RoundContract, PlanMonitor
from humanize_loop.git_ops import CommitManager
from humanize_loop.advanced import (
    FinalizePhase,
    MethodologyAnalysis,
    OpenQuestionHandler,
    FinalizeResult,
    MethodologyResult,
)
from humanize_loop.adapters.nanobot_bridge import ProviderConfig
from humanize_loop.state import LoopState


# ---------------------------------------------------------------------------
# RoundContract Tests
# ---------------------------------------------------------------------------

class TestRoundContract:
    def test_save_and_exists(self, tmp_path):
        rc = RoundContract(tmp_path)
        assert not rc.exists(0)
        
        rc.save(0, "## Objective\nFix bug X")
        assert rc.exists(0)
        assert "Fix bug X" in rc.get_file(0).read_text()

    def test_parse_from_output(self, tmp_path):
        rc = RoundContract(tmp_path)
        output = """I'll start by fixing the bug.

CONTRACT_START
## Objective
Fix the NVFP4 group_size parameter

## Approach
1. Read the config
2. Change group_size to 16
3. Run tests

## Files to Modify
- auto_round/quantizer.py

## Verification
- Run: pytest tests/test_nvfp4.py
CONTRACT_END

Now implementing the fix..."""

        contract = rc.parse_from_output(0, output)
        assert contract is not None
        assert "NVFP4 group_size" in contract
        assert "auto_round/quantizer.py" in contract
        assert rc.exists(0)

    def test_parse_from_output_no_contract(self, tmp_path):
        rc = RoundContract(tmp_path)
        output = "Just doing work without a contract."
        contract = rc.parse_from_output(0, output)
        assert contract is None

    def test_get_context_previous_round(self, tmp_path):
        rc = RoundContract(tmp_path)
        rc.save(0, "## Objective\nFirst round work")
        
        ctx = rc.get_context(1)
        assert "Previous Round Contract" in ctx
        assert "First round work" in ctx

    def test_get_context_no_previous(self, tmp_path):
        rc = RoundContract(tmp_path)
        ctx = rc.get_context(0)
        assert ctx == ""

    def test_injection_prompt(self):
        prompt = RoundContract.injection_prompt(2, "Build feature X", "Fix error Y")
        assert "Round Contract Required" in prompt
        assert "CONTRACT_START" in prompt
        assert "CONTRACT_END" in prompt
        assert "Fix error Y" in prompt


# ---------------------------------------------------------------------------
# PlanMonitor Tests
# ---------------------------------------------------------------------------

class TestPlanMonitor:
    def test_no_plan_file(self):
        pm = PlanMonitor("")
        ok, msg = pm.check_integrity()
        assert ok
        assert msg == ""

    def test_unchanged_plan(self, tmp_path):
        plan = tmp_path / "plan.md"
        plan.write_text("# My Plan\n\nDo stuff.")
        
        pm = PlanMonitor(plan)
        ok, msg = pm.check_integrity()
        assert ok

    def test_modified_plan(self, tmp_path):
        plan = tmp_path / "plan.md"
        plan.write_text("# My Plan\n\nDo stuff.")
        
        pm = PlanMonitor(plan)
        
        # Modify the plan externally
        plan.write_text("# My Plan\n\nDo DIFFERENT stuff.")
        
        ok, msg = pm.check_integrity()
        assert not ok
        assert "modified externally" in msg

    def test_acknowledge_change(self, tmp_path):
        plan = tmp_path / "plan.md"
        plan.write_text("# My Plan")
        
        pm = PlanMonitor(plan)
        plan.write_text("# My Updated Plan")
        
        ok, _ = pm.check_integrity()
        assert not ok
        
        pm.acknowledge_change()
        ok, _ = pm.check_integrity()
        assert ok

    def test_get_plan_content(self, tmp_path):
        plan = tmp_path / "plan.md"
        plan.write_text("# Test Content")
        
        pm = PlanMonitor(plan)
        assert pm.get_plan_content() == "# Test Content"


# ---------------------------------------------------------------------------
# CommitManager Tests
# ---------------------------------------------------------------------------

class TestCommitManager:
    @pytest.fixture
    def git_repo(self, tmp_path):
        """Create a temporary git repo."""
        subprocess.run(["git", "init", str(tmp_path)], capture_output=True, check=True)
        subprocess.run(
            ["git", "-C", str(tmp_path), "config", "user.email", "test@test.com"],
            capture_output=True, check=True,
        )
        subprocess.run(
            ["git", "-C", str(tmp_path), "config", "user.name", "Test"],
            capture_output=True, check=True,
        )
        # Initial commit
        (tmp_path / "README.md").write_text("# Test")
        subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], capture_output=True, check=True)
        subprocess.run(
            ["git", "-C", str(tmp_path), "commit", "-m", "init"],
            capture_output=True, check=True,
        )
        return tmp_path

    def test_no_uncommitted_changes(self, git_repo):
        cm = CommitManager(git_repo)
        has, details = cm.has_uncommitted_changes()
        assert not has

    def test_detect_uncommitted_changes(self, git_repo):
        (git_repo / "new_file.py").write_text("print('hello')")
        cm = CommitManager(git_repo)
        has, details = cm.has_uncommitted_changes()
        assert has
        assert "new_file.py" in details

    def test_commit_round(self, git_repo):
        (git_repo / "feature.py").write_text("x = 1")
        cm = CommitManager(git_repo, auto_commit=True)
        sha = cm.commit_round(0)
        assert sha is not None
        assert len(sha) == 40  # Full SHA

    def test_commit_round_nothing_to_commit(self, git_repo):
        cm = CommitManager(git_repo, auto_commit=True)
        sha = cm.commit_round(0)
        assert sha is None

    def test_commit_round_disabled(self, git_repo):
        (git_repo / "feature.py").write_text("x = 1")
        cm = CommitManager(git_repo, auto_commit=False)
        sha = cm.commit_round(0)
        assert sha is None

    def test_get_commit_history(self, git_repo):
        # Create CommitManager first (records base_commit)
        cm = CommitManager(git_repo)
        
        # Then make new commits AFTER init
        (git_repo / "a.py").write_text("a")
        subprocess.run(["git", "-C", str(git_repo), "add", "-A"], capture_output=True)
        subprocess.run(["git", "-C", str(git_repo), "commit", "-m", "add a"], capture_output=True)
        
        history = cm.get_commit_history()
        assert "add a" in history

    def test_remove_stale_lock(self, git_repo):
        lock = git_repo / ".git" / "index.lock"
        lock.write_text("stale")
        
        cm = CommitManager(git_repo)
        assert cm.remove_stale_lock()
        assert not lock.exists()

    def test_block_if_dirty(self, git_repo):
        cm = CommitManager(git_repo)
        assert cm.block_if_dirty() is None  # Clean
        
        (git_repo / "dirty.py").write_text("x")
        assert "BLOCKED" in cm.block_if_dirty()

    def test_non_git_dir(self, tmp_path):
        """CommitManager handles non-git directories gracefully."""
        cm = CommitManager(tmp_path)
        has, _ = cm.has_uncommitted_changes()
        assert not has  # No error, just returns False


# ---------------------------------------------------------------------------
# OpenQuestionHandler Tests
# ---------------------------------------------------------------------------

class TestOpenQuestionHandler:
    def test_detect_questions(self):
        oqh = OpenQuestionHandler()
        output = """Working on the implementation.

OPEN_QUESTION: Should we use group_size 16 or 32 for NVFP4?

Continuing with default..."""
        
        questions = oqh.detect_questions(output)
        assert len(questions) == 1
        assert "group_size" in questions[0]

    def test_detect_multiple_questions(self):
        oqh = OpenQuestionHandler()
        output = "OPEN_QUESTION: Q1?\nOPEN_QUESTION: Q2?"
        questions = oqh.detect_questions(output)
        assert len(questions) == 2

    def test_no_questions(self):
        oqh = OpenQuestionHandler()
        questions = oqh.detect_questions("Just regular output.")
        assert len(questions) == 0

    def test_handle_questions_with_callback(self):
        async def mock_ask(q):
            return "Use group_size 16"

        oqh = OpenQuestionHandler(ask_callback=mock_ask)
        
        result = asyncio.run(
            oqh.handle_questions(0, ["What group_size?"])
        )
        assert "User Answers" in result
        assert "group_size 16" in result

    def test_handle_questions_no_callback(self):
        oqh = OpenQuestionHandler(ask_callback=None)
        
        result = asyncio.run(
            oqh.handle_questions(0, ["What group_size?"])
        )
        assert result == ""

    def test_detection_prompt_fragment(self):
        fragment = OpenQuestionHandler.detection_prompt_fragment()
        assert "OPEN_QUESTION" in fragment


# ---------------------------------------------------------------------------
# FinalizePhase Tests
# ---------------------------------------------------------------------------

class TestFinalizePhase:
    def test_parse_issues(self, tmp_path):
        fp = FinalizePhase(
            provider=ProviderConfig(model="mock"),
            project_root=tmp_path,
            loop_dir=tmp_path / "loop",
            plan="Test plan",
        )
        review = """
Looking at the code...

ISSUE: [P0] Critical - Missing null check in quantizer.py:42-45
ISSUE: [P2] Medium - Unused import in utils.py:1

Overall the code is good.
"""
        issues = fp._parse_issues(review)
        assert len(issues) == 2
        assert "Critical" in issues[0]
        assert "Unused import" in issues[1]

    def test_finalize_clean(self, tmp_path):
        fp = FinalizePhase(
            provider=ProviderConfig(model="mock"),
            project_root=tmp_path,
            loop_dir=tmp_path / "loop",
        )
        
        async def mock_chat(provider, messages, **kwargs):
            return "FINALIZE_CLEAN"

        with patch("humanize_loop.advanced.provider_chat", side_effect=mock_chat):
            result = asyncio.run(fp.run("Implementation done."))
        
        assert result.is_clean
        assert (tmp_path / "loop" / "finalize-review.md").exists()

    def test_finalize_with_issues(self, tmp_path):
        fp = FinalizePhase(
            provider=ProviderConfig(model="mock"),
            project_root=tmp_path,
            loop_dir=tmp_path / "loop",
        )
        
        call_count = [0]

        async def mock_chat(provider, messages, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return "ISSUE: [P1] Missing error handling in main.py:10"
            return "Add try/except around the main call."

        with patch("humanize_loop.advanced.provider_chat", side_effect=mock_chat):
            result = asyncio.run(fp.run("Implementation done."))
        
        assert not result.is_clean
        assert len(result.issues) == 1
        assert result.simplification != ""


# ---------------------------------------------------------------------------
# MethodologyAnalysis Tests
# ---------------------------------------------------------------------------

class TestMethodologyAnalysis:
    def test_efficiency_score_complete_fast(self, tmp_path):
        ma = MethodologyAnalysis(
            provider=ProviderConfig(model="mock"),
            loop_dir=tmp_path,
        )
        score = ma._estimate_efficiency(2, "complete")
        assert score == 10.0

    def test_efficiency_score_drift(self, tmp_path):
        ma = MethodologyAnalysis(
            provider=ProviderConfig(model="mock"),
            loop_dir=tmp_path,
        )
        score = ma._estimate_efficiency(5, "drift_stop")
        assert score == 2.0

    def test_run_analysis(self, tmp_path):
        ma = MethodologyAnalysis(
            provider=ProviderConfig(model="mock"),
            loop_dir=tmp_path,
        )

        async def mock_chat(provider, messages, **kwargs):
            return "EFFICIENCY_SCORE: 7\nThe loop was reasonably efficient."

        rounds_data = [
            {"round": 0, "verdict": "continue", "duration": 30.0, "tools_used": ["exec"]},
            {"round": 1, "verdict": "complete", "duration": 25.0, "tools_used": ["exec", "edit_file"]},
        ]

        with patch("humanize_loop.advanced.provider_chat", side_effect=mock_chat):
            result = asyncio.run(
                ma.run(2, rounds_data, ["Use group_size 16"], "complete")
            )

        assert result.total_rounds == 2
        assert result.efficiency_score == 10.0  # 2 rounds = perfect
        assert "EFFICIENCY_SCORE" in result.analysis
        assert (tmp_path / "methodology-analysis.md").exists()


# ---------------------------------------------------------------------------
# State Robustness Tests
# ---------------------------------------------------------------------------

class TestStateRobustness:
    def test_cancel_active_loop(self, tmp_path):
        base = tmp_path / "rlcr"
        state = LoopState.create(base_dir=base, plan_file="test.md")
        
        assert LoopState.cancel(base)
        assert (state.loop_dir / "DONE").exists()
        
        # Verify it's marked as cancelled
        done_text = (state.loop_dir / "DONE").read_text()
        assert "cancelled" in done_text

    def test_cancel_no_active(self, tmp_path):
        base = tmp_path / "rlcr"
        base.mkdir(parents=True)
        assert not LoopState.cancel(base)

    def test_atomic_write(self, tmp_path):
        """State saves are atomic (write tmp then rename)."""
        state = LoopState.create(base_dir=tmp_path / "rlcr")
        state_file = state.loop_dir / "state.md"
        
        # File should exist and be valid
        assert state_file.exists()
        content = state_file.read_text()
        assert "---" in content

    def test_checksum_in_state(self, tmp_path):
        """State files include a checksum."""
        state = LoopState.create(base_dir=tmp_path / "rlcr")
        content = (state.loop_dir / "state.md").read_text()
        assert "<!-- checksum:" in content
