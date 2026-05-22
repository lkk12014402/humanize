"""Advanced RLCR features from Humanize.

Implements:
1. FinalizePhase — code review and simplification after COMPLETE
2. MethodologyAnalysis — post-mortem analysis of loop efficiency
3. OpenQuestionHandler — pause loop for human input on ambiguous decisions
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Callable, Awaitable

from .adapters.nanobot_bridge import ProviderConfig, create_provider, provider_chat


# ---------------------------------------------------------------------------
# 1. FinalizePhase — 完成后精细化
# ---------------------------------------------------------------------------

class FinalizePhase:
    """Post-completion code review and simplification.
    
    After the main loop reaches COMPLETE:
    1. Run automated code review (check for issues)
    2. If issues found → run simplification pass
    3. Verify final state is clean
    
    Humanize uses `codex review --base` for this.
    We use a dedicated reviewer pass with finalization-specific prompts.
    """

    def __init__(self, provider: ProviderConfig, project_root: Path, 
                 loop_dir: Path, plan: str = ""):
        self.provider_config = provider
        self._provider = create_provider(provider)
        self.project_root = project_root
        self.loop_dir = loop_dir
        self.plan = plan

    async def run(self, implementation_summary: str,
                  commit_history: str = "", diff_stat: str = "") -> FinalizeResult:
        """Execute the finalize phase.
        
        Returns:
            FinalizeResult with issues found and simplification suggestions.
        """
        start_time = time.time()
        
        # Step 1: Code review for quality issues
        review_prompt = self._build_review_prompt(
            implementation_summary, commit_history, diff_stat
        )
        review_output = await self._run_review(review_prompt)
        
        # Step 2: Parse issues
        issues = self._parse_issues(review_output)
        
        # Step 3: If issues found, generate simplification suggestions
        simplification = ""
        if issues:
            simplify_prompt = self._build_simplify_prompt(
                implementation_summary, issues
            )
            simplification = await self._run_review(simplify_prompt)
        
        duration = time.time() - start_time
        
        # Save results
        result = FinalizeResult(
            issues=issues,
            review_output=review_output,
            simplification=simplification,
            duration=duration,
        )
        self._save_result(result)
        return result

    def _build_review_prompt(self, summary: str, 
                             commit_history: str, diff_stat: str) -> str:
        return f"""# Finalize Phase — Code Quality Review

The implementation is functionally complete. Now perform a final quality review.

## Original Plan

{self.plan}

## Implementation Summary

{summary}

{commit_history}
{diff_stat}

## Review Checklist

Check for:
1. **Dead code** — unused imports, unreachable branches, commented-out blocks
2. **Complexity** — overly complex logic that could be simplified
3. **Error handling** — missing try/except, unhelpful error messages
4. **Performance** — obvious inefficiencies (N+1 queries, unnecessary copies)
5. **Security** — hardcoded secrets, unsanitized inputs
6. **Documentation** — misleading comments, missing docstrings for public APIs

## Response Format

For each issue found, use this format:
```
ISSUE: [P0-P3] <severity> - <file>:<line-range>
<description of the issue and suggested fix>
```

P0 = Critical (must fix), P1 = High, P2 = Medium, P3 = Low (nice to have)

If no issues found, respond with: FINALIZE_CLEAN
"""

    def _build_simplify_prompt(self, summary: str, issues: list[str]) -> str:
        issues_text = "\n".join(f"- {i}" for i in issues)
        return f"""# Code Simplification Pass

The following issues were found during finalize review:

{issues_text}

## Task

For each P0/P1 issue, provide a specific fix suggestion with:
1. The exact file and line range
2. The current code (problem)
3. The suggested replacement (fix)

For P2/P3 issues, just note them as optional improvements.

Keep suggestions minimal and safe — do not introduce new features.
"""

    async def _run_review(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": (
                "You are a senior code reviewer performing a final quality pass. "
                "Be precise and actionable. Only flag genuine issues, not style preferences."
            )},
            {"role": "user", "content": prompt},
        ]
        return await provider_chat(self._provider, messages, model=self.provider_config.model)

    def _parse_issues(self, review_output: str) -> list[str]:
        """Parse ISSUE: lines from review output."""
        issues = []
        for line in review_output.splitlines():
            stripped = line.strip()
            if stripped.startswith("ISSUE:"):
                issues.append(stripped[6:].strip())
        return issues

    def _save_result(self, result: "FinalizeResult") -> None:
        """Save finalize results to loop directory."""
        self.loop_dir.mkdir(parents=True, exist_ok=True)
        output_file = self.loop_dir / "finalize-review.md"
        content = f"""# Finalize Phase Results

Duration: {result.duration:.1f}s
Issues Found: {len(result.issues)}

## Review Output

{result.review_output}

## Simplification Suggestions

{result.simplification or "(none — code is clean)"}
"""
        output_file.write_text(content)


@dataclass
class FinalizeResult:
    """Result of the finalize phase."""
    issues: list[str] = field(default_factory=list)
    review_output: str = ""
    simplification: str = ""
    duration: float = 0.0

    @property
    def is_clean(self) -> bool:
        return len(self.issues) == 0


# ---------------------------------------------------------------------------
# 2. MethodologyAnalysis — 方法论分析
# ---------------------------------------------------------------------------

class MethodologyAnalysis:
    """Post-mortem analysis of loop efficiency.
    
    After the loop completes, analyzes:
    - How many rounds were needed vs ideal
    - Where time was wasted (repeated mistakes, drift)
    - What lessons would have prevented extra rounds
    - Efficiency score and recommendations
    
    Humanize spawns an Opus agent for this. We use the configured reviewer.
    """

    def __init__(self, provider: ProviderConfig, loop_dir: Path):
        self.provider_config = provider
        self._provider = create_provider(provider)
        self.loop_dir = loop_dir

    async def run(self, total_rounds: int, rounds_data: list[dict],
                  lessons: list[str], final_verdict: str) -> MethodologyResult:
        """Run methodology analysis on the completed loop.
        
        Args:
            total_rounds: Number of rounds executed
            rounds_data: List of {round, verdict, duration, tools_used}
            lessons: All lessons accumulated
            final_verdict: How the loop ended
        """
        prompt = self._build_prompt(total_rounds, rounds_data, lessons, final_verdict)
        
        messages = [
            {"role": "system", "content": (
                "You are a process efficiency analyst. Analyze the RLCR loop execution "
                "and provide actionable insights to improve future runs. Be data-driven."
            )},
            {"role": "user", "content": prompt},
        ]
        
        output = await provider_chat(self._provider, messages, model=self.provider_config.model)
        
        result = MethodologyResult(
            analysis=output,
            total_rounds=total_rounds,
            efficiency_score=self._estimate_efficiency(total_rounds, final_verdict),
        )
        self._save_result(result)
        return result

    def _build_prompt(self, total_rounds: int, rounds_data: list[dict],
                      lessons: list[str], final_verdict: str) -> str:
        rounds_summary = "\n".join(
            f"  Round {r.get('round', '?')}: verdict={r.get('verdict', '?')}, "
            f"duration={r.get('duration', 0):.1f}s, tools={r.get('tools_used', [])}"
            for r in rounds_data
        )
        lessons_text = "\n".join(f"  - {l}" for l in lessons) if lessons else "  (none)"

        return f"""# Methodology Analysis — Post-Mortem

## Loop Execution Summary

- Total rounds: {total_rounds}
- Final verdict: {final_verdict}
- Round details:
{rounds_summary}

## Lessons Accumulated

{lessons_text}

## Analysis Questions

1. **Minimum rounds**: What is the theoretical minimum rounds needed for this task?
2. **Wasted rounds**: Which rounds were wasted (repeated same mistake, went in circles)?
3. **Root causes**: What caused extra rounds? (unclear spec, wrong approach, missing prereq)
4. **Prevention**: What knowledge/lessons, if available upfront, would have reduced rounds?
5. **Efficiency score**: Rate 1-10 (10 = perfect, each round made progress; 1 = mostly spinning)
6. **Recommendations**: Top 3 process improvements for future similar tasks.

## Output Format

Provide your analysis in markdown with clear sections for each question above.
End with:
```
EFFICIENCY_SCORE: <1-10>
```
"""

    def _estimate_efficiency(self, total_rounds: int, verdict: str) -> float:
        """Rough efficiency estimate (higher is better)."""
        if verdict == "complete":
            # Ideal is 1-2 rounds for simple tasks, 3-5 for complex
            if total_rounds <= 2:
                return 10.0
            elif total_rounds <= 4:
                return 8.0
            elif total_rounds <= 7:
                return 6.0
            else:
                return max(3.0, 10.0 - total_rounds)
        elif verdict == "drift_stop":
            return 2.0
        elif verdict == "stop":
            return 3.0
        return 4.0  # maxiter

    def _save_result(self, result: "MethodologyResult") -> None:
        self.loop_dir.mkdir(parents=True, exist_ok=True)
        output_file = self.loop_dir / "methodology-analysis.md"
        output_file.write_text(
            f"# Methodology Analysis\n\n"
            f"Efficiency Score: {result.efficiency_score:.1f}/10\n"
            f"Total Rounds: {result.total_rounds}\n\n"
            f"{result.analysis}\n"
        )


@dataclass
class MethodologyResult:
    """Result of methodology analysis."""
    analysis: str = ""
    total_rounds: int = 0
    efficiency_score: float = 0.0


# ---------------------------------------------------------------------------
# 3. OpenQuestionHandler — 开放问题处理
# ---------------------------------------------------------------------------

class OpenQuestionHandler:
    """Handles open questions that require human input.
    
    When the implementer encounters ambiguity or the reviewer flags
    an open question, the loop pauses and asks the user for clarification.
    
    Detection:
    - Implementer outputs: OPEN_QUESTION: <question>
    - Reviewer outputs: OPEN_QUESTION: <question>
    
    Behavior:
    - Loop pauses (blocks)
    - Displays question to user
    - Waits for user response
    - Injects response into next round
    
    If no callback is provided, questions are logged but loop continues.
    """

    def __init__(self, ask_callback: Optional[Callable[[str], Awaitable[str]]] = None):
        """
        Args:
            ask_callback: Async function that asks user and returns their answer.
                         If None, questions are logged but not blocking.
        """
        self.ask_callback = ask_callback
        self.questions: list[dict] = []
        self.answers: list[dict] = []

    def detect_questions(self, output: str) -> list[str]:
        """Detect open questions in agent output."""
        questions = []
        for line in output.splitlines():
            stripped = line.strip()
            if stripped.startswith("OPEN_QUESTION:"):
                q = stripped[14:].strip()
                if q:
                    questions.append(q)
        return questions

    async def handle_questions(self, round_num: int, questions: list[str]) -> str:
        """Handle detected questions.
        
        Returns context to inject into next round (answers from user).
        """
        if not questions:
            return ""

        answers = []
        for q in questions:
            self.questions.append({"round": round_num, "question": q})
            
            if self.ask_callback:
                answer = await self.ask_callback(q)
                self.answers.append({
                    "round": round_num, "question": q, "answer": answer
                })
                answers.append(f"Q: {q}\nA: {answer}")
            else:
                # No callback — log but don't block
                self.answers.append({
                    "round": round_num, "question": q, "answer": "(no user available)"
                })

        if answers:
            return (
                "\n# User Answers to Open Questions\n\n"
                + "\n\n".join(answers) + "\n"
            )
        return ""

    def get_pending_questions(self) -> list[dict]:
        """Get questions that haven't been answered."""
        answered_qs = {a["question"] for a in self.answers if a["answer"] != "(no user available)"}
        return [q for q in self.questions if q["question"] not in answered_qs]

    @staticmethod
    def detection_prompt_fragment() -> str:
        """Prompt fragment instructing agents to flag open questions."""
        return (
            "\n\n## Open Questions\n\n"
            "If you encounter any ambiguity or need human clarification, flag it:\n"
            "```\n"
            "OPEN_QUESTION: <your question here>\n"
            "```\n"
            "The loop will pause and ask the user for their input.\n"
        )
