"""Progress-aware exec tool with idle timeout + process state detection.

THIS IS THE TIMEOUT-BASED IMPLEMENTATION (disabled by default).
Use when you want automatic process management instead of agent-driven monitoring.

Key features:
- Idle timeout: process killed only after N seconds of NO output
- Process state detection: checks /proc/<pid>/stat for alive/zombie
- CPU activity check: extends grace period if process is using CPU
- 3x grace for alive processes (handles GPU compute, I/O wait)
- Auto-detects long-running commands (lm_eval, auto_round) and extends timeout

To enable: in controller.py, import ProgressAwareExecTool from this file
instead of ExecTool from exec_tool.py.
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


@tool_parameters(
    tool_parameters_schema(
        command=StringSchema("The shell command to execute"),
        working_dir=StringSchema("Optional working directory for the command"),
        timeout=IntegerSchema(
            "Idle timeout: seconds of NO output before killing. "
            "Process keeps running as long as it produces output. Default 300s."
        ),
    )
)
class ProgressAwareExecTool(Tool):
    """Execute shell commands with progress-aware idle timeout.

    Unlike a hard timeout, this tool monitors stdout/stderr activity.
    The process is only killed when it has produced NO output for
    `timeout` seconds (idle timeout). A quantization job printing
    progress every few seconds will never be killed.

    Additional safeguards:
    - Checks process state from /proc (alive/zombie/sleeping)
    - Checks CPU activity before killing (extends grace if CPU active)
    - 3x grace period for alive processes (covers GPU/IO)
    - Auto-detects long-running commands and extends idle timeout
    """

    _MAX_OUTPUT = 10_000
    _DEFAULT_IDLE_TIMEOUT = 300  # 5 min of silence = stuck
    _ABSOLUTE_MAX_TIMEOUT = 14400  # 4 hours absolute safety cap

    def __init__(
        self,
        default_idle_timeout: int = 300,
        working_dir: str | None = None,
        deny_patterns: list[str] | None = None,
        allow_patterns: list[str] | None = None,
        restrict_to_workspace: bool = False,
        path_append: str = "",
        progress_callback: Any = None,
    ):
        self._default_idle_timeout = default_idle_timeout
        self.working_dir = working_dir
        self.restrict_to_workspace = restrict_to_workspace
        self.deny_patterns = (deny_patterns or []) + [
            r"\brm\s+-[rf]{1,2}\b",
            r"\bdel\s+/[fq]\b",
            r"\brmdir\s+/s\b",
            r"(?:^|[;&|]\s*)format(?!=)\b",
            r"\b(mkfs|diskpart)\b",
        ]
        self.allow_patterns = allow_patterns or []
        self.path_append = path_append
        self._progress_callback = progress_callback

    @property
    def name(self) -> str:
        return "exec"

    @property
    def description(self) -> str:
        return (
            "Execute a shell command with progress-aware timeout. "
            "Process is kept alive as long as it produces output. "
            "Only killed after `timeout` seconds of SILENCE (no output). "
            "Default idle timeout: 300s. Use for long-running tasks "
            "(quantization, evaluation, downloads) — they won't be killed "
            "if they're producing progress output."
        )

    @property
    def exclusive(self) -> bool:
        return True

    async def execute(
        self, command: str, working_dir: str | None = None,
        timeout: int | None = None, **kwargs: Any,
    ) -> str:
        cwd = working_dir or self.working_dir or os.getcwd()

        # Workspace restriction
        if self.restrict_to_workspace and self.working_dir:
            try:
                requested = Path(cwd).expanduser().resolve()
                workspace_root = Path(self.working_dir).expanduser().resolve()
            except Exception:
                return "Error: working_dir could not be resolved"
            if requested != workspace_root and workspace_root not in requested.parents:
                return "Error: working_dir is outside the configured workspace"

        # Deny pattern check
        for pattern in self.deny_patterns:
            if re.search(pattern, command):
                allowed = any(re.search(ap, command) for ap in self.allow_patterns)
                if not allowed:
                    return (
                        "Error: Command blocked by deny pattern filter\n\n"
                        "[Analyze the error above and try a different approach.]"
                    )

        idle_timeout = timeout or self._default_idle_timeout

        # Auto-detect long-running commands and extend idle timeout
        _LONG_RUNNING_PATTERNS = [
            r"\blm_eval\b", r"\bauto_round\b", r"\bauto-round\b",
            r"\bhuggingface-cli\s+download\b", r"\bhf\s+download\b",
            r"\btorchrun\b", r"\bdeepspeed\b", r"\bpytest\b.*--(slow|long)",
            r"\btrain\b.*\.py\b", r"\bfinetune\b",
        ]
        if timeout is None:
            for pat in _LONG_RUNNING_PATTERNS:
                if re.search(pat, command):
                    idle_timeout = max(idle_timeout, 900)  # 15 min for known long tasks
                    break

        env = self._build_env()

        if self.path_append and not _IS_WINDOWS:
            env["PATH"] = env.get("PATH", "") + ":" + self.path_append

        bash = shutil.which("bash") or "/bin/bash"

        try:
            process = await asyncio.create_subprocess_exec(
                bash, "-l", "-c", command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=env,
            )

            output, was_idle_killed, elapsed = await self._read_with_idle_timeout(
                process, idle_timeout
            )

            if was_idle_killed:
                output += (
                    f"\n\n[Process killed: no output for {idle_timeout}s "
                    f"(idle timeout). Total runtime: {elapsed:.0f}s]\n"
                    "[If the task needs more time, retry with a larger timeout "
                    "or check if the process is stuck.]"
                )
            else:
                output += f"\n\nExit code: {process.returncode}"

            # Truncate if too long
            max_len = self._MAX_OUTPUT
            if len(output) > max_len:
                half = max_len // 2
                output = (
                    output[:half]
                    + f"\n\n... ({len(output) - max_len:,} chars truncated) ...\n\n"
                    + output[-half:]
                )

            return output or "(no output)"

        except Exception as e:
            return f"Error executing command: {str(e)}"

    async def _read_with_idle_timeout(
        self, process: asyncio.subprocess.Process, idle_timeout: int
    ) -> tuple[str, bool, float]:
        """Read process output with idle-timeout logic.

        Returns (output_text, was_killed_due_to_idle, total_elapsed_seconds).

        The process is killed ONLY if it produces no output for
        `idle_timeout` seconds AND is not alive/active. As long as output
        keeps coming, it runs indefinitely (up to _ABSOLUTE_MAX_TIMEOUT).

        Uses read() instead of readline() to catch progress bars
        that use \\r without \\n (e.g., tqdm, huggingface_hub downloads).
        """
        output_chunks: list[str] = []
        last_activity = time.monotonic()
        start_time = last_activity
        was_idle_killed = False

        async def _read_stream(stream, label=""):
            nonlocal last_activity
            while True:
                try:
                    chunk = await asyncio.wait_for(
                        stream.read(4096), timeout=2.0
                    )
                except asyncio.TimeoutError:
                    continue
                if not chunk:
                    break  # EOF
                text = chunk.decode("utf-8", errors="replace")
                output_chunks.append(text)
                last_activity = time.monotonic()
                if self._progress_callback:
                    try:
                        for line in text.splitlines():
                            if line.strip():
                                self._progress_callback(line.rstrip())
                    except Exception:
                        pass

        stdout_task = asyncio.create_task(
            _read_stream(process.stdout, "stdout")
        )
        stderr_task = asyncio.create_task(
            _read_stream(process.stderr, "stderr")
        )

        while not (stdout_task.done() and stderr_task.done()):
            await asyncio.sleep(2.0)
            elapsed = time.monotonic() - start_time
            idle_time = time.monotonic() - last_activity

            # Absolute safety cap
            if elapsed > self._ABSOLUTE_MAX_TIMEOUT:
                logger.warning(
                    "Absolute timeout reached ({:.0f}s), killing process",
                    elapsed,
                )
                was_idle_killed = True
                break

            # Idle timeout: no output for N seconds
            # Strategy: check process health before deciding to kill
            if idle_time > idle_timeout:
                # Step 1: Is the process already done?
                if process.returncode is not None:
                    break

                # Step 2: Is the process still alive?
                proc_state = self._get_process_state(process.pid)
                if proc_state is None:
                    break

                # Step 3: Process is zombie — truly dead
                if proc_state == "Z":
                    logger.info("Process is zombie, stopping")
                    was_idle_killed = True
                    break

                # Step 4: Check CPU activity
                if self._is_process_active(process.pid):
                    logger.info(
                        "No output for {:.0f}s but process is CPU-active, extending",
                        idle_time,
                    )
                    last_activity = time.monotonic()
                    continue

                # Step 5: Process alive but no CPU — could be GPU/IO/network
                if proc_state in ("S", "D", "R"):
                    total_idle = time.monotonic() - last_activity
                    if total_idle < idle_timeout * 3:
                        if int(total_idle) % 60 == 0:
                            logger.info(
                                "No output for {:.0f}s, process alive (state={}), waiting...",
                                total_idle, proc_state,
                            )
                        continue
                    # Extended grace exhausted
                    logger.warning(
                        "Process alive (state={}) but no output for {:.0f}s (3x idle timeout), killing",
                        proc_state, total_idle,
                    )
                    was_idle_killed = True
                    break

                # Unknown state
                logger.info(
                    "Idle timeout: no output for {:.0f}s, process state={}, killing",
                    idle_time, proc_state,
                )
                was_idle_killed = True
                break

        if was_idle_killed:
            stdout_task.cancel()
            stderr_task.cancel()
            await self._kill_process(process)
        else:
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            try:
                await asyncio.wait_for(process.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                await self._kill_process(process)

        elapsed = time.monotonic() - start_time
        output = "".join(output_chunks)
        return output, was_idle_killed, elapsed

    def _build_env(self) -> dict[str, str]:
        """Build environment variables for subprocess."""
        env = os.environ.copy()
        env["DEBIAN_FRONTEND"] = "noninteractive"
        env["PIP_NO_INPUT"] = "1"
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["PYTHONUNBUFFERED"] = "1"
        env["TQDM_DISABLE"] = "0"
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
        return env

    @staticmethod
    def _is_process_active(pid: int) -> bool:
        """Check if a process is actively consuming CPU."""
        try:
            cpu1 = ProgressAwareExecTool._get_cpu_time(pid)
            if cpu1 is None:
                return False
            time.sleep(1.0)
            cpu2 = ProgressAwareExecTool._get_cpu_time(pid)
            if cpu2 is None:
                return False
            return (cpu2 - cpu1) > 0
        except Exception:
            return False

    @staticmethod
    def _get_process_state(pid: int) -> str | None:
        """Get the process state character from /proc/<pid>/stat.

        Returns:
            'R' = Running, 'S' = Sleeping, 'D' = Disk sleep,
            'Z' = Zombie, 'T' = Stopped, None = not found
        """
        try:
            with open(f"/proc/{pid}/stat", "r") as f:
                stat = f.read()
            after_paren = stat.split(")")[1].strip()
            return after_paren[0]
        except (FileNotFoundError, ProcessLookupError, IndexError):
            return None

    @staticmethod
    def _get_cpu_time(pid: int) -> float | None:
        """Get total CPU time (user + system) for a process and its children."""
        try:
            with open(f"/proc/{pid}/stat", "r") as f:
                stat = f.read()
            parts = stat.split(")")[1].split()
            utime = int(parts[11])
            stime = int(parts[12])
            cutime = int(parts[13])
            cstime = int(parts[14])
            return (utime + stime + cutime + cstime) / os.sysconf("SC_CLK_TCK")
        except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
            return None

    @staticmethod
    async def _spawn(
        command: str, cwd: str, env: dict[str, str],
    ) -> asyncio.subprocess.Process:
        """Launch command in a shell."""
        bash = shutil.which("bash") or "/bin/bash"
        if _IS_WINDOWS:
            return await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=env,
            )
        return await asyncio.create_subprocess_exec(
            bash, "-l", "-c", command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=env,
        )

    @staticmethod
    async def _kill_process(process: asyncio.subprocess.Process):
        """Kill a process and wait for cleanup."""
        try:
            process.kill()
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(process.wait(), timeout=5.0)
        except ProcessLookupError:
            pass
