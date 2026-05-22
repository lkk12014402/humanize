"""Quality assurance mechanisms for the RLCR loop.

Implements the core quality features from Humanize:
1. BitLesson — accumulate lessons learned across rounds
2. GoalTracker — track acceptance criteria completion
3. DriftDetector — detect stagnation and trigger recovery
4. RoundContract — per-round commitments (prevents unfocused execution)
5. PlanMonitor — plan file integrity checking (detect unauthorized changes)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# 1. BitLesson — 经验积累
# ---------------------------------------------------------------------------

class BitLesson:
    """Accumulates lessons learned from each round.
    
    After each round, extracts what went wrong/right and carries
    it forward to prevent repeating mistakes.
    
    File format (.humanize/rlcr/<ts>/bitlesson.md):
        ## Round 0
        - Learned: NVFP4 requires group_size=16 not 32
        - Learned: Must unfuse MoE experts before quantization
        
        ## Round 1
        - Learned: eval needs --trust_remote_code for Qwen models
    """

    def __init__(self, loop_dir: Path):
        self.file = loop_dir / "bitlesson.md"
        self._lessons: list[dict] = []
        self._load()

    def _load(self) -> None:
        """Load existing lessons from file."""
        if not self.file.exists():
            return
        current_round = -1
        for line in self.file.read_text().splitlines():
            if line.startswith("## Round "):
                try:
                    current_round = int(line.split()[-1])
                except ValueError:
                    pass
            elif line.startswith("- ") and current_round >= 0:
                self._lessons.append({
                    "round": current_round,
                    "lesson": line[2:].strip(),
                })

    def add_round_lessons(self, round_num: int, lessons: list[str]) -> None:
        """Add lessons from a completed round."""
        for lesson in lessons:
            self._lessons.append({"round": round_num, "lesson": lesson})
        self._save()

    def _save(self) -> None:
        """Persist lessons to file."""
        self.file.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# BitLesson — Accumulated Lessons\n"]
        current_round = -1
        for entry in self._lessons:
            if entry["round"] != current_round:
                current_round = entry["round"]
                lines.append(f"\n## Round {current_round}\n")
            lines.append(f"- {entry['lesson']}")
        self.file.write_text("\n".join(lines) + "\n")

    def get_context(self) -> str:
        """Get lessons as context to inject into next round's prompt."""
        if not self._lessons:
            return ""
        lines = ["# Lessons from Previous Rounds (DO NOT repeat these mistakes)\n"]
        for entry in self._lessons:
            lines.append(f"- [R{entry['round']}] {entry['lesson']}")
        return "\n".join(lines)

    @staticmethod
    def extract_lessons_prompt() -> str:
        """Prompt fragment asking the reviewer to extract lessons."""
        return (
            "\n\n## Lessons Extraction\n\n"
            "After your verdict, list any lessons learned in this format:\n"
            "```\n"
            "LESSON: <what was learned or what mistake should not be repeated>\n"
            "```\n"
            "Only include genuinely new insights, not obvious things.\n"
        )

    @staticmethod
    def parse_lessons(review_output: str) -> list[str]:
        """Parse LESSON: lines from reviewer output."""
        lessons = []
        for line in review_output.splitlines():
            stripped = line.strip()
            if stripped.startswith("LESSON:"):
                lesson = stripped[7:].strip()
                if lesson:
                    lessons.append(lesson)
        return lessons


# ---------------------------------------------------------------------------
# 2. GoalTracker — 目标进度追踪
# ---------------------------------------------------------------------------

@dataclass
class AcceptanceCriterion:
    """A single acceptance criterion."""
    id: str
    description: str
    status: str = "pending"  # pending | done | blocked


class GoalTracker:
    """Tracks progress toward the plan's goals.
    
    Prevents drift by maintaining explicit acceptance criteria
    and updating their status each round.
    
    File format (.humanize/rlcr/<ts>/goal-tracker.md):
        # Goal Tracker
        
        ## Ultimate Goal
        Quantize Qwen3.5-35B-A3B with NVFP4 and verify accuracy
        
        ## Acceptance Criteria
        - [x] AC1: Model loads without errors
        - [ ] AC2: lambada_openai accuracy >= 70%
        - [ ] AC3: Output saved to ./output/
    """

    def __init__(self, loop_dir: Path, goal: str = "", criteria: list[str] | None = None):
        self.file = loop_dir / "goal-tracker.md"
        self.goal = goal
        self.criteria: list[AcceptanceCriterion] = []
        
        if self.file.exists():
            self._load()
        elif criteria:
            for i, desc in enumerate(criteria):
                self.criteria.append(AcceptanceCriterion(
                    id=f"AC{i+1}", description=desc
                ))
            self._save()

    def _load(self) -> None:
        """Load tracker from file."""
        text = self.file.read_text()
        for line in text.splitlines():
            if line.startswith("## Ultimate Goal"):
                continue
            if line.startswith("- [x]"):
                match = line[5:].strip()
                ac_id, desc = self._parse_ac_line(match)
                self.criteria.append(AcceptanceCriterion(ac_id, desc, "done"))
            elif line.startswith("- [ ]"):
                match = line[5:].strip()
                ac_id, desc = self._parse_ac_line(match)
                self.criteria.append(AcceptanceCriterion(ac_id, desc, "pending"))
            elif line.startswith("- [!]"):
                match = line[5:].strip()
                ac_id, desc = self._parse_ac_line(match)
                self.criteria.append(AcceptanceCriterion(ac_id, desc, "blocked"))

    @staticmethod
    def _parse_ac_line(text: str) -> tuple[str, str]:
        """Parse 'AC1: description' format."""
        if ":" in text:
            parts = text.split(":", 1)
            return parts[0].strip(), parts[1].strip()
        return "AC", text

    def _save(self) -> None:
        """Persist tracker to file."""
        self.file.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Goal Tracker\n",
            f"## Ultimate Goal\n\n{self.goal}\n",
            "## Acceptance Criteria\n",
        ]
        for ac in self.criteria:
            mark = {"done": "x", "pending": " ", "blocked": "!"}.get(ac.status, " ")
            lines.append(f"- [{mark}] {ac.id}: {ac.description}")
        self.file.write_text("\n".join(lines) + "\n")

    def mark_done(self, ac_id: str) -> None:
        """Mark an AC as completed."""
        for ac in self.criteria:
            if ac.id == ac_id:
                ac.status = "done"
                break
        self._save()

    def update_from_review(self, review_output: str) -> None:
        """Parse AC_DONE: markers from reviewer output and update."""
        for line in review_output.splitlines():
            stripped = line.strip()
            if stripped.startswith("AC_DONE:"):
                ac_id = stripped[8:].strip()
                self.mark_done(ac_id)
        self._save()

    def completion_ratio(self) -> float:
        """Return fraction of ACs that are done (0.0 to 1.0)."""
        if not self.criteria:
            return 0.0
        done = sum(1 for ac in self.criteria if ac.status == "done")
        return done / len(self.criteria)

    def get_context(self) -> str:
        """Get tracker as context for prompts."""
        if not self.criteria:
            return ""
        lines = ["# Goal Progress\n"]
        for ac in self.criteria:
            icon = {"done": "✅", "pending": "⬜", "blocked": "🚫"}.get(ac.status, "⬜")
            lines.append(f"{icon} {ac.id}: {ac.description}")
        ratio = self.completion_ratio()
        lines.append(f"\nProgress: {ratio*100:.0f}% ({sum(1 for a in self.criteria if a.status == 'done')}/{len(self.criteria)})")
        return "\n".join(lines)

    @staticmethod
    def review_prompt_fragment() -> str:
        """Prompt fragment asking reviewer to mark completed ACs."""
        return (
            "\n\n## Goal Tracking\n\n"
            "If any acceptance criteria have been met in this round, mark them:\n"
            "```\n"
            "AC_DONE: AC1\n"
            "AC_DONE: AC3\n"
            "```\n"
        )


# ---------------------------------------------------------------------------
# 3. DriftDetector — 漂移/停滞检测
# ---------------------------------------------------------------------------

@dataclass
class DriftState:
    """Tracks consecutive stalled rounds."""
    stall_count: int = 0
    last_progress_round: int = -1
    is_drifting: bool = False
    recovery_attempted: bool = False


class DriftDetector:
    """Detects when the RLCR loop is stagnating (no progress).
    
    Logic:
    - After each review, check if progress was made (AC advanced or new lessons)
    - If N consecutive rounds show no progress → trigger drift recovery
    - Drift recovery injects a special prompt forcing the implementer to
      re-anchor on the plan and explain what's blocking progress
    
    Thresholds (from Humanize):
    - stall_threshold: 3 rounds without progress → drift mode
    - max_recovery_attempts: 1 (if recovery also fails → STOP)
    """

    def __init__(self, stall_threshold: int = 3, max_recovery: int = 1):
        self.threshold = stall_threshold
        self.max_recovery = max_recovery
        self.state = DriftState()

    def record_round(self, round_num: int, had_progress: bool) -> None:
        """Record whether a round made progress."""
        if had_progress:
            self.state.stall_count = 0
            self.state.last_progress_round = round_num
            self.state.is_drifting = False
        else:
            self.state.stall_count += 1
            if self.state.stall_count >= self.threshold:
                self.state.is_drifting = True

    def should_recover(self) -> bool:
        """Check if drift recovery should be triggered."""
        return (
            self.state.is_drifting
            and not self.state.recovery_attempted
        )

    def should_stop(self) -> bool:
        """Check if loop should abort due to unrecoverable drift."""
        return (
            self.state.is_drifting
            and self.state.recovery_attempted
        )

    def mark_recovery_attempted(self) -> None:
        """Mark that recovery was attempted."""
        self.state.recovery_attempted = True
        self.state.stall_count = 0  # Reset for recovery round

    def get_recovery_prompt(self, plan: str, goal_context: str) -> str:
        """Build the drift recovery prompt."""
        return f"""# ⚠️ Drift Recovery Mode

The loop has stalled for {self.state.stall_count} consecutive rounds without meaningful progress.

## Required Actions

Before continuing implementation:

1. **Re-read the original plan** and identify what's truly blocking progress
2. **Identify the root cause** of stagnation (wrong approach? missing prerequisite? unclear spec?)
3. **Choose ONE specific next step** that will make measurable progress
4. **Explain what you will do differently** this time

## Original Plan

{plan}

## Current Progress

{goal_context}

## Constraints

- Do NOT repeat the same approach that already failed
- Do NOT work on side issues — focus on the blocking problem
- If the approach is fundamentally wrong, say so clearly
- Provide a revised mini-plan (3 steps max) for this recovery round
"""

    @staticmethod
    def assess_progress(
        prev_ac_ratio: float,
        curr_ac_ratio: float,
        new_lessons: list[str],
        verdict: str,
    ) -> bool:
        """Determine if a round made progress.
        
        Progress means:
        - AC completion ratio increased, OR
        - Reviewer gave COMPLETE, OR
        - New meaningful lessons were extracted (indicates learning)
        """
        if verdict == "complete":
            return True
        if curr_ac_ratio > prev_ac_ratio:
            return True
        if len(new_lessons) > 0:
            # New lessons = at least learned something
            return True
        return False


# ---------------------------------------------------------------------------
# 4. RoundContract — 每轮承诺
# ---------------------------------------------------------------------------

class RoundContract:
    """Enforces per-round commitments from the implementer.
    
    Before executing each round, the implementer must declare:
    1. What specific problem it will solve this round
    2. Which files it will modify
    3. How it will verify success
    
    This prevents "shotgun debugging" and unfocused exploration.
    
    File format (.humanize/rlcr/<ts>/round-N-contract.md):
        # Round Contract — Round 3
        
        ## Objective
        Fix the group_size parameter for NVFP4 quantization
        
        ## Files to Modify
        - auto_round/quantizer.py
        - tests/test_nvfp4.py
        
        ## Verification
        - Run: python -m pytest tests/test_nvfp4.py
        - Expected: All tests pass
    """

    def __init__(self, loop_dir: Path):
        self.loop_dir = loop_dir

    def get_file(self, round_num: int) -> Path:
        return self.loop_dir / f"round-{round_num}-contract.md"

    def exists(self, round_num: int) -> bool:
        return self.get_file(round_num).exists()

    def save(self, round_num: int, content: str) -> None:
        """Save a round contract."""
        self.loop_dir.mkdir(parents=True, exist_ok=True)
        self.get_file(round_num).write_text(content)

    def parse_from_output(self, round_num: int, impl_output: str) -> Optional[str]:
        """Parse contract from implementer's output.
        
        Looks for CONTRACT_START/CONTRACT_END markers.
        """
        lines = impl_output.splitlines()
        in_contract = False
        contract_lines = []
        
        for line in lines:
            if "CONTRACT_START" in line:
                in_contract = True
                continue
            if "CONTRACT_END" in line:
                in_contract = False
                continue
            if in_contract:
                contract_lines.append(line)
        
        if contract_lines:
            content = "\n".join(contract_lines)
            self.save(round_num, content)
            return content
        return None

    @staticmethod
    def injection_prompt(round_num: int, plan: str, feedback: str = "") -> str:
        """Prompt fragment requiring the implementer to write a contract."""
        base = f"""# Round Contract Required — Round {round_num + 1}

You MUST first write a brief round contract, then IMMEDIATELY execute it.

Wrap your contract in CONTRACT_START / CONTRACT_END markers:

```
CONTRACT_START
## Objective
<What specific problem will you solve this round?>

## Approach
<What specific approach will you take? (3 steps max)>

## Files to Modify
<List specific files you will change>

## Verification
<How will you verify success? What command will you run?>
CONTRACT_END
```

CRITICAL:
- Write the contract FIRST (brief, 5-10 lines)
- Then IMMEDIATELY proceed to EXECUTE it using tools (exec, read_file, edit_file)
- The contract is NOT the deliverable — the EXECUTION RESULTS are
- Do NOT stop after writing the contract — you must run the commands
- Do NOT repeat the same approach that already failed
"""
        if feedback:
            base += f"\n## Reviewer's Feedback to Address\n\n{feedback}\n"
        return base

    def get_context(self, round_num: int) -> str:
        """Load previous round's contract for context."""
        prev = self.get_file(round_num - 1)
        if prev.exists():
            return f"\n# Previous Round Contract (for reference)\n\n{prev.read_text()}\n"
        return ""


# ---------------------------------------------------------------------------
# 5. PlanMonitor — 计划文件完整性监控
# ---------------------------------------------------------------------------

class PlanMonitor:
    """Monitors the plan file for unauthorized modifications.
    
    Humanize blocks the loop if the plan file has been modified outside
    of the approved workflow. This prevents accidental scope creep.
    
    Mechanism:
    - At loop start, compute SHA256 of plan file
    - Before each round, verify the hash hasn't changed
    - If changed: BLOCK and require user acknowledgment
    """

    def __init__(self, plan_file: str | Path):
        self._plan_path = Path(plan_file) if plan_file else None
        self._initial_hash: Optional[str] = None
        self._acknowledged_hashes: set[str] = set()
        
        if self._plan_path and self._plan_path.exists():
            self._initial_hash = self._compute_hash()
            self._acknowledged_hashes.add(self._initial_hash)

    def _compute_hash(self) -> Optional[str]:
        """Compute SHA256 of the plan file."""
        if not self._plan_path or not self._plan_path.exists():
            return None
        content = self._plan_path.read_bytes()
        return hashlib.sha256(content).hexdigest()

    def check_integrity(self) -> tuple[bool, str]:
        """Check if plan file was modified.
        
        Returns:
            (is_ok, message) — is_ok=True if file unchanged or acknowledged.
        """
        if not self._plan_path or not self._plan_path.exists():
            return True, ""
        
        current_hash = self._compute_hash()
        
        if current_hash in self._acknowledged_hashes:
            return True, ""
        
        return False, (
            f"⚠️ Plan file modified externally!\n"
            f"File: {self._plan_path}\n"
            f"Original hash: {self._initial_hash[:12]}...\n"
            f"Current hash:  {current_hash[:12]}...\n"
            f"The loop is BLOCKED until this change is acknowledged."
        )

    def acknowledge_change(self) -> None:
        """Acknowledge that the plan file change is intentional."""
        current_hash = self._compute_hash()
        if current_hash:
            self._acknowledged_hashes.add(current_hash)

    def get_plan_content(self) -> str:
        """Read current plan content."""
        if self._plan_path and self._plan_path.exists():
            return self._plan_path.read_text(encoding="utf-8")
        return ""
