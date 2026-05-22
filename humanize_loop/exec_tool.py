"""Unified exec tool with Copilot CLI-style execution model.

The exec tool behaves like Copilot's `bash` tool:
- `initial_wait`: waits up to N seconds for the command to finish
- If finished within initial_wait: returns full output (sync mode)
- If still running: returns partial output + process_id (switches to background)
- Agent then uses `check_process` / `kill_process` to monitor

This eliminates the need for separate sync/async tools or timeout guessing.
The agent naturally handles both quick and long-running commands.
"""

import asyncio
import os
import re
import shutil
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from loguru import logger

from nanobot.agent.tools.base import Tool, tool_parameters
from nanobot.agent.tools.schema import StringSchema, IntegerSchema, tool_parameters_schema

_IS_WINDOWS = os.name == "nt"

# Global registry of background processes
_processes: dict[str, dict[str, Any]] = {}


def _build_env() -> dict[str, str]:
    """Build environment for subprocess with output-friendly settings."""
    env = os.environ.copy()
    env["DEBIAN_FRONTEND"] = "noninteractive"
    env["PIP_NO_INPUT"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    # Force unbuffered output
    env["PYTHONUNBUFFERED"] = "1"
    # Force progress bars to work in non-TTY
    env["TQDM_DISABLE"] = "0"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
    return env


# Default deny patterns
_DENY_PATTERNS = [
    r"\brm\s+-[rf]{1,2}\b",
    r"\bdel\s+/[fq]\b",
    r"\brmdir\s+/s\b",
    r"(?:^|[;&|]\s*)format(?!=)\b",
    r"\b(mkfs|diskpart)\b",
]


@tool_parameters(
    tool_parameters_schema(
        command=StringSchema("The shell command to execute"),
        working_dir=StringSchema("Optional working directory for the command"),
        initial_wait=IntegerSchema(
            "Seconds to wait for the command to finish before moving it to background. "
            "Default: 30. Use 5-10 for commands you expect to be long. "
            "Use 120+ for builds/tests you want to wait for."
        ),
    )
)
class ExecTool(Tool):
    """Execute a shell command.

    Behavior (like Copilot CLI's bash tool):
    - Waits up to `initial_wait` seconds for the command to complete.
    - If it finishes in time: returns the full output.
    - If still running: returns partial output + process_id.
      Use check_process(process_id) to see progress later.
      Use kill_process(process_id) to stop it.

    For quick commands (ls, pip install, git status): default initial_wait=30 is fine.
    For long commands (quantization, lm_eval): use initial_wait=10 to get
    the process_id quickly, then monitor with check_process.
    """

    _MAX_OUTPUT = 15_000

    def __init__(
        self,
        working_dir: str | None = None,
        deny_patterns: list[str] | None = None,
        progress_callback: Any = None,
    ):
        self.working_dir = working_dir
        self.deny_patterns = (deny_patterns or []) + _DENY_PATTERNS
        self._progress_callback = progress_callback

    @property
    def name(self) -> str:
        return "exec"

    @property
    def description(self) -> str:
        return (
            "Execute a shell command. Waits up to `initial_wait` seconds (default 30). "
            "If the command finishes in time, returns full output. "
            "If still running, returns partial output + process_id — "
            "use check_process(process_id) to monitor progress."
        )

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(
        self, command: str, working_dir: str | None = None,
        initial_wait: int | None = None, **kwargs: Any,
    ) -> str:
        cwd = working_dir or self.working_dir or os.getcwd()

        # Deny pattern check
        for pattern in self.deny_patterns:
            if re.search(pattern, command):
                return (
                    "Error: Command blocked by safety filter.\n\n"
                    "[Try a different approach.]"
                )

        # Default initial_wait: 30s for most commands
        wait = initial_wait if initial_wait is not None else 30
        env = _build_env()

        bash = shutil.which("bash") or "/bin/bash"
        process_id = f"proc_{int(time.time())}_{os.getpid()}"

        try:
            process = await asyncio.create_subprocess_exec(
                bash, "-l", "-c", command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=cwd,
                env=env,
            )
        except Exception as e:
            return f"Error starting command: {e}"

        # Collect output in background
        output_buffer: list[str] = []
        start_time = time.monotonic()

        async def _collect_output():
            while True:
                try:
                    chunk = await asyncio.wait_for(
                        process.stdout.read(4096), timeout=2.0
                    )
                except asyncio.TimeoutError:
                    continue
                except Exception:
                    break
                if not chunk:
                    break
                text = chunk.decode("utf-8", errors="replace")
                output_buffer.append(text)
                # Progress callback for real-time logging
                if self._progress_callback:
                    for line in text.splitlines():
                        if line.strip():
                            try:
                                self._progress_callback(line.rstrip())
                            except Exception:
                                pass

        collector_task = asyncio.create_task(_collect_output())

        # Register in global process registry
        _processes[process_id] = {
            "process": process,
            "command": command,
            "start_time": start_time,
            "output_buffer": output_buffer,
            "collector_task": collector_task,
            "pid": process.pid,
            "cwd": cwd,
        }

        # Wait for initial_wait seconds
        try:
            await asyncio.wait_for(process.wait(), timeout=wait)
        except asyncio.TimeoutError:
            pass  # Still running — that's fine

        elapsed = time.monotonic() - start_time

        # Case 1: Process finished within initial_wait
        if process.returncode is not None:
            # Wait for collector to finish reading remaining output
            await asyncio.wait_for(collector_task, timeout=5.0)
            output = "".join(output_buffer)
            output = self._truncate(output)
            return f"{output}\n\nExit code: {process.returncode}"

        # Case 2: Process still running — move to background
        output_so_far = "".join(output_buffer)
        lines_so_far = output_so_far.splitlines()
        tail = "\n".join(lines_so_far[-20:]) if lines_so_far else "(no output yet)"

        return (
            f"Command still running after {elapsed:.0f}s. Moved to background.\n"
            f"  process_id: {process_id}\n"
            f"  PID: {process.pid}\n\n"
            f"--- Output so far ({len(lines_so_far)} lines) ---\n"
            f"{tail}\n"
            f"--- End preview ---\n\n"
            f"Use check_process('{process_id}') to see full progress.\n"
            f"Use kill_process('{process_id}') to stop it."
        )

    def _truncate(self, output: str) -> str:
        max_len = self._MAX_OUTPUT
        if len(output) > max_len:
            half = max_len // 2
            output = (
                output[:half]
                + f"\n\n... ({len(output) - max_len:,} chars truncated) ...\n\n"
                + output[-half:]
            )
        return output or "(no output)"


@tool_parameters(
    tool_parameters_schema(
        process_id=StringSchema(
            "The process_id returned by exec when command moved to background. "
            "Returns status and recent output."
        ),
        tail_lines=IntegerSchema("Number of recent output lines to show (default 50)"),
    )
)
class CheckProcessTool(Tool):
    """Check status and recent output of a background process.

    Shows:
    - Running/completed status
    - Recent output lines (agent can assess progress)
    - Total runtime

    Call periodically to monitor long-running tasks.
    """

    @property
    def name(self) -> str:
        return "check_process"

    @property
    def description(self) -> str:
        return (
            "Check a background process started by exec. "
            "Returns status (running/completed), recent output lines, "
            "and runtime. Use to monitor long-running tasks."
        )

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, process_id: str, tail_lines: int = 50, **kwargs) -> str:
        if process_id not in _processes:
            available = list(_processes.keys())
            return (
                f"Error: Unknown process_id '{process_id}'.\n"
                f"Active processes: {available or 'none'}"
            )

        info = _processes[process_id]
        process = info["process"]
        output_buffer = info["output_buffer"]
        elapsed = time.monotonic() - info["start_time"]

        is_running = process.returncode is None
        full_output = "".join(output_buffer)
        lines = full_output.splitlines()
        recent = lines[-tail_lines:] if len(lines) > tail_lines else lines
        recent_text = "\n".join(recent)

        status = "🟢 RUNNING" if is_running else f"✅ COMPLETED (exit code: {process.returncode})"

        result = (
            f"Process: {process_id}\n"
            f"Status: {status}\n"
            f"Runtime: {elapsed:.0f}s ({elapsed/60:.1f} min)\n"
            f"PID: {info['pid']}\n"
            f"Command: {info['command'][:200]}\n"
            f"Total output: {len(lines)} lines\n\n"
            f"--- Recent output (last {len(recent)} lines) ---\n"
            f"{recent_text}\n"
            f"--- End ---"
        )

        if not is_running:
            info["collector_task"].cancel()

        return result


@tool_parameters(
    tool_parameters_schema(
        process_id=StringSchema("The process_id to terminate"),
    )
)
class KillProcessTool(Tool):
    """Terminate a background process."""

    @property
    def name(self) -> str:
        return "kill_process"

    @property
    def description(self) -> str:
        return "Terminate a background process started by exec."

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(self, process_id: str, **kwargs) -> str:
        if process_id not in _processes:
            return f"Error: Unknown process_id '{process_id}'"

        info = _processes[process_id]
        process = info["process"]

        if process.returncode is not None:
            return f"Process already completed (exit code: {process.returncode})"

        process.kill()
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=5.0)

        info["collector_task"].cancel()
        elapsed = time.monotonic() - info["start_time"]

        return (
            f"Process {process_id} terminated after {elapsed:.0f}s.\n"
            f"Use check_process('{process_id}') to see final output."
        )
