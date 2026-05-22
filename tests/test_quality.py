"""Tests for quality mechanisms: BitLesson, GoalTracker, DriftDetector."""

import pytest

from humanize_loop.quality import (
    BitLesson,
    GoalTracker,
    AcceptanceCriterion,
    DriftDetector,
    DriftState,
)


class TestBitLesson:
    def test_add_and_persist(self, tmp_path):
        loop_dir = tmp_path / "rlcr" / "2026-01-01"
        loop_dir.mkdir(parents=True)

        bl = BitLesson(loop_dir)
        bl.add_round_lessons(0, [
            "NVFP4 requires group_size=16",
            "Must set --trust_remote_code for Qwen",
        ])
        bl.add_round_lessons(1, ["Eval batch_size=4 avoids OOM on 85GB GPU"])

        # Verify file written
        assert bl.file.exists()
        content = bl.file.read_text()
        assert "group_size=16" in content
        assert "Round 0" in content
        assert "Round 1" in content

    def test_reload(self, tmp_path):
        loop_dir = tmp_path / "rlcr" / "test"
        loop_dir.mkdir(parents=True)

        bl1 = BitLesson(loop_dir)
        bl1.add_round_lessons(0, ["Lesson A", "Lesson B"])

        # Reload from file
        bl2 = BitLesson(loop_dir)
        assert len(bl2._lessons) == 2
        assert bl2._lessons[0]["lesson"] == "Lesson A"

    def test_get_context(self, tmp_path):
        loop_dir = tmp_path / "rlcr" / "test"
        loop_dir.mkdir(parents=True)

        bl = BitLesson(loop_dir)
        assert bl.get_context() == ""  # Empty initially

        bl.add_round_lessons(0, ["Don't use batch_size > 8"])
        ctx = bl.get_context()
        assert "DO NOT repeat" in ctx
        assert "[R0]" in ctx
        assert "batch_size" in ctx

    def test_parse_lessons(self):
        review = """The implementation looks better now.
        
LESSON: Always check model_type before selecting quantization scheme
LESSON: Use --low_gpu_mem_usage for models > 30B parameters

Some other text here.
"""
        lessons = BitLesson.parse_lessons(review)
        assert len(lessons) == 2
        assert "model_type" in lessons[0]
        assert "low_gpu_mem_usage" in lessons[1]

    def test_parse_no_lessons(self):
        review = "COMPLETE"
        lessons = BitLesson.parse_lessons(review)
        assert lessons == []


class TestGoalTracker:
    def test_create_with_criteria(self, tmp_path):
        loop_dir = tmp_path / "rlcr" / "test"
        loop_dir.mkdir(parents=True)

        gt = GoalTracker(
            loop_dir,
            goal="Quantize model",
            criteria=["Model loads", "Accuracy >= 70%", "Output saved"],
        )
        assert len(gt.criteria) == 3
        assert gt.criteria[0].id == "AC1"
        assert gt.criteria[0].status == "pending"
        assert gt.file.exists()

    def test_mark_done(self, tmp_path):
        loop_dir = tmp_path / "rlcr" / "test"
        loop_dir.mkdir(parents=True)

        gt = GoalTracker(
            loop_dir,
            goal="Test",
            criteria=["Step 1", "Step 2"],
        )
        gt.mark_done("AC1")
        assert gt.criteria[0].status == "done"
        assert gt.criteria[1].status == "pending"

    def test_completion_ratio(self, tmp_path):
        loop_dir = tmp_path / "rlcr" / "test"
        loop_dir.mkdir(parents=True)

        gt = GoalTracker(loop_dir, goal="Test", criteria=["A", "B", "C", "D"])
        assert gt.completion_ratio() == 0.0

        gt.mark_done("AC1")
        gt.mark_done("AC2")
        assert gt.completion_ratio() == 0.5

        gt.mark_done("AC3")
        gt.mark_done("AC4")
        assert gt.completion_ratio() == 1.0

    def test_update_from_review(self, tmp_path):
        loop_dir = tmp_path / "rlcr" / "test"
        loop_dir.mkdir(parents=True)

        gt = GoalTracker(loop_dir, goal="Test", criteria=["A", "B", "C"])
        review = """Good work. The model loads correctly.

AC_DONE: AC1
AC_DONE: AC3

Still need to verify accuracy.
"""
        gt.update_from_review(review)
        assert gt.criteria[0].status == "done"
        assert gt.criteria[1].status == "pending"
        assert gt.criteria[2].status == "done"

    def test_get_context(self, tmp_path):
        loop_dir = tmp_path / "rlcr" / "test"
        loop_dir.mkdir(parents=True)

        gt = GoalTracker(loop_dir, goal="Test", criteria=["A", "B"])
        gt.mark_done("AC1")
        ctx = gt.get_context()
        assert "✅" in ctx
        assert "⬜" in ctx
        assert "50%" in ctx

    def test_reload(self, tmp_path):
        loop_dir = tmp_path / "rlcr" / "test"
        loop_dir.mkdir(parents=True)

        gt1 = GoalTracker(loop_dir, goal="Test", criteria=["X", "Y"])
        gt1.mark_done("AC1")

        gt2 = GoalTracker(loop_dir)
        assert len(gt2.criteria) == 2
        assert gt2.criteria[0].status == "done"
        assert gt2.criteria[1].status == "pending"


class TestDriftDetector:
    def test_no_drift_with_progress(self):
        dd = DriftDetector(stall_threshold=3)
        dd.record_round(0, had_progress=True)
        dd.record_round(1, had_progress=True)
        dd.record_round(2, had_progress=True)
        assert not dd.state.is_drifting
        assert not dd.should_recover()

    def test_drift_after_threshold(self):
        dd = DriftDetector(stall_threshold=3)
        dd.record_round(0, had_progress=True)
        dd.record_round(1, had_progress=False)
        dd.record_round(2, had_progress=False)
        assert not dd.state.is_drifting  # Only 2 stalls

        dd.record_round(3, had_progress=False)
        assert dd.state.is_drifting  # 3 stalls → drift!
        assert dd.should_recover()

    def test_drift_resets_on_progress(self):
        dd = DriftDetector(stall_threshold=3)
        dd.record_round(0, had_progress=False)
        dd.record_round(1, had_progress=False)
        # Progress resets counter
        dd.record_round(2, had_progress=True)
        assert dd.state.stall_count == 0
        dd.record_round(3, had_progress=False)
        dd.record_round(4, had_progress=False)
        assert not dd.state.is_drifting  # Only 2 stalls since reset

    def test_recovery_then_stop(self):
        dd = DriftDetector(stall_threshold=2)
        dd.record_round(0, had_progress=False)
        dd.record_round(1, had_progress=False)
        assert dd.should_recover()
        assert not dd.should_stop()

        dd.mark_recovery_attempted()
        assert not dd.should_recover()  # Already tried

        # If still stalling after recovery → should stop
        dd.record_round(2, had_progress=False)
        dd.record_round(3, had_progress=False)
        assert dd.should_stop()

    def test_assess_progress_ac_advance(self):
        assert DriftDetector.assess_progress(0.0, 0.5, [], "continue") is True

    def test_assess_progress_complete(self):
        assert DriftDetector.assess_progress(0.0, 0.0, [], "complete") is True

    def test_assess_progress_lessons(self):
        assert DriftDetector.assess_progress(0.5, 0.5, ["learned X"], "continue") is True

    def test_assess_progress_no_progress(self):
        assert DriftDetector.assess_progress(0.5, 0.5, [], "continue") is False

    def test_recovery_prompt(self):
        dd = DriftDetector(stall_threshold=2)
        dd.state.stall_count = 3
        prompt = dd.get_recovery_prompt("My plan", "50% done")
        assert "Drift Recovery" in prompt
        assert "3 consecutive rounds" in prompt
        assert "My plan" in prompt
        assert "50% done" in prompt
