"""Runtime logging for humanize-loop.

Provides both:
  1. File-based session log (.humanize/rlcr/<ts>/session.log)
  2. Rich console output for real-time visibility

All model responses, tool calls, and state transitions are logged.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.markup import escape


@dataclass
class LoopLogger:
    """Unified logger for RLCR loop execution.
    
    Writes to:
      - File: .humanize/rlcr/<ts>/session.log (always, full detail)
      - Console: rich formatted output (controlled by verbosity)
    
    Verbosity levels:
      0 = quiet (only round summaries)
      1 = normal (-v, show tool calls + response previews)
      2 = debug (-vv, show full model responses + prompts)
    """
    loop_dir: Optional[Path] = None
    verbosity: int = 1
    console: Console = field(default_factory=Console)
    
    _file_logger: Optional[logging.Logger] = field(default=None, init=False)
    _log_file: Optional[Path] = field(default=None, init=False)
    _round_start: float = field(default=0.0, init=False)
    
    def __post_init__(self):
        if self.loop_dir:
            self._setup_file_logger()
    
    def _setup_file_logger(self):
        """Set up file-based logging with immediate flush for tail -f."""
        self._log_file = self.loop_dir / "session.log"
        self._file_logger = logging.getLogger(f"humanize-loop.{id(self)}")
        self._file_logger.setLevel(logging.DEBUG)
        self._file_logger.handlers.clear()
        
        # Use line-buffered stream for real-time tail -f
        stream = open(self._log_file, "a", encoding="utf-8", buffering=1)
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        ))
        self._file_logger.addHandler(handler)
        self._file_logger.propagate = False
    
    def set_loop_dir(self, loop_dir: Path):
        """Set/update loop directory (called after state initialization)."""
        self.loop_dir = loop_dir
        self._setup_file_logger()
    
    @property
    def log_file_path(self) -> Optional[Path]:
        return self._log_file

    # ─── Session lifecycle ───────────────────────────────────────────

    def session_start(self, config_summary: str):
        """Log session start with configuration."""
        self._log("INFO", f"=== Session started ===\n{config_summary}")
    
    def session_end(self, reason: str, total_rounds: int):
        """Log session end."""
        self._log("INFO", f"=== Session ended: {reason} (rounds={total_rounds}) ===")

    # ─── Round lifecycle ─────────────────────────────────────────────

    def round_start(self, round_num: int, max_rounds: int):
        """Log round start."""
        self._round_start = time.time()
        self._log("INFO", f"━━━ Round {round_num + 1}/{max_rounds} ━━━")

    def round_end(self, round_num: int, verdict: str, duration: float,
                  tools_used: list[str] = None, commit_sha: str = ""):
        """Log round end with summary."""
        tools_str = f", tools={tools_used}" if tools_used else ""
        commit_str = f", commit={commit_sha[:7]}" if commit_sha else ""
        self._log("INFO", f"  Round {round_num + 1} → {verdict} "
                  f"({duration:.1f}s{tools_str}{commit_str})")

    # ─── Model interactions ──────────────────────────────────────────

    def model_request(self, role: str, model: str, prompt_preview: str = ""):
        """Log outgoing model request."""
        preview = prompt_preview[:200] + "..." if len(prompt_preview) > 200 else prompt_preview
        self._log("DEBUG", f"[{role}] → {model}: {preview}")
        if self.verbosity >= 2:
            self.console.print(f"  [dim]→ {role} ({model}): {escape(preview)}[/]")

    def model_response(self, role: str, content: str, duration: float = 0):
        """Log model response."""
        self._log("INFO", f"[{role}] ← ({duration:.1f}s, {len(content)} chars)")
        self._log("DEBUG", f"[{role}] response:\n{content}")
        
        if self.verbosity >= 2:
            # Full response in debug mode
            self.console.print(Panel(
                escape(content[:2000]) + ("..." if len(content) > 2000 else ""),
                title=f"{role} response ({duration:.1f}s)",
                border_style="blue" if role == "implementer" else "green",
                expand=False,
            ))
        elif self.verbosity >= 1:
            # Preview in normal verbose mode
            preview = content[:500].replace("\n", " ")
            self.console.print(f"  [dim]{role}: {escape(preview[:300])}...[/]")

    # ─── Tool calls ─────────────────────────────────────────────────

    def tool_call(self, tool_name: str, args_preview: str = ""):
        """Log a tool call by the agent."""
        self._log("INFO", f"  🔧 {tool_name}({args_preview[:300]})")
        if self.verbosity >= 1:
            self.console.print(f"    [cyan]🔧 {tool_name}[/]({escape(args_preview[:120])})")

    def tool_result(self, tool_name: str, result_preview: str = "", 
                    success: bool = True, duration: float = 0):
        """Log tool execution result."""
        status = "✓" if success else "✗"
        self._log("INFO", f"  {status} {tool_name} → {result_preview[:500]}")
        if self.verbosity >= 1:
            style = "green" if success else "red"
            preview = result_preview[:200].replace("\n", "↵")
            self.console.print(f"    [{style}]{status}[/] {escape(preview)}")

    def tool_summary(self, tools_used: list[str]):
        """Log a summary of all tools used in the agent run (post-completion)."""
        from collections import Counter
        counts = Counter(tools_used)
        summary = ", ".join(f"{name}×{n}" for name, n in counts.most_common())
        self._log("INFO", f"  📊 Tools summary: {summary} (total: {len(tools_used)})")
        if self.verbosity >= 1:
            self.console.print(f"    [dim]📊 Tools: {summary}[/]")

    def tool_progress(self, tool_name: str, line: str):
        """Log real-time progress output from a running tool (e.g., exec)."""
        # Only write to file log (not console — too noisy)
        self._log("DEBUG", f"  [{tool_name}] {line[:300]}")

    # ─── Quality mechanisms ──────────────────────────────────────────

    def quality_event(self, mechanism: str, message: str):
        """Log quality mechanism activity."""
        self._log("INFO", f"  [{mechanism}] {message}")
        if self.verbosity >= 1:
            self.console.print(f"    [yellow]⚙ {mechanism}:[/] {escape(message[:200])}")

    def lesson_learned(self, lesson: str):
        """Log a lesson extracted."""
        self._log("INFO", f"  📝 LESSON: {lesson}")
        if self.verbosity >= 1:
            self.console.print(f"    [magenta]📝 Lesson:[/] {escape(lesson[:150])}")

    def ac_completed(self, ac_index: int, ac_text: str):
        """Log acceptance criteria completion."""
        self._log("INFO", f"  ✅ AC[{ac_index}] done: {ac_text}")
        if self.verbosity >= 1:
            self.console.print(f"    [green]✅ AC[{ac_index}]:[/] {escape(ac_text[:100])}")

    def drift_warning(self, stall_count: int, threshold: int):
        """Log drift detection warning."""
        self._log("WARNING", f"  ⚠ Drift: {stall_count}/{threshold} rounds without progress")
        if self.verbosity >= 0:
            self.console.print(
                f"    [bold yellow]⚠ Drift warning:[/] "
                f"{stall_count}/{threshold} rounds stalled"
            )

    def contract_submitted(self, round_num: int, contract_preview: str):
        """Log round contract."""
        self._log("INFO", f"  📋 Contract R{round_num + 1}: {contract_preview[:150]}")
        if self.verbosity >= 1:
            self.console.print(f"    [blue]📋 Contract:[/] {escape(contract_preview[:120])}")

    def open_question(self, question: str):
        """Log an open question detected."""
        self._log("INFO", f"  ❓ Open question: {question}")

    # ─── Git operations ──────────────────────────────────────────────

    def git_commit(self, sha: str, message: str):
        """Log git commit."""
        self._log("INFO", f"  📦 commit {sha[:7]}: {message}")
        if self.verbosity >= 1:
            self.console.print(f"    [dim]📦 {sha[:7]}:[/] {escape(message[:80])}")

    def git_push(self, branch: str):
        """Log git push."""
        self._log("INFO", f"  📤 pushed to {branch}")

    # ─── Internal ────────────────────────────────────────────────────

    def _log(self, level: str, message: str):
        """Write to file logger."""
        if self._file_logger:
            getattr(self._file_logger, level.lower(), self._file_logger.info)(message)
