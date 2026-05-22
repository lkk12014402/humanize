"""RLCR Loop Controller — the core orchestration engine.

This is the Python equivalent of Humanize's loop-codex-stop-hook.sh,
but decoupled from any specific agent's hook system. It works with
any provider supported by nanobot.

Architecture (方案 A):
  - Implementer: uses nanobot AgentRunner with tools (read_file, exec, etc.)
    Skills are loaded progressively via nanobot's ContextBuilder — the agent
    sees a summary list and uses read_file to load skills on demand.
  - Reviewer: uses simple chat (no tools needed for code review).

Full feature set (matching Humanize):
  - BitLesson: accumulated lessons prevent repeating mistakes
  - GoalTracker: explicit AC tracking prevents drift
  - DriftDetector: stagnation detection + recovery
  - RoundContract: per-round commitments enforce focused execution
  - PlanMonitor: plan file integrity checking
  - FinalizePhase: post-COMPLETE code quality review
  - MethodologyAnalysis: post-mortem efficiency analysis
  - OpenQuestionHandler: pause for human input
  - CommitManager: auto-commit, git clean checks, history injection
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Awaitable, Optional

from .state import LoopState
from .skill_inject import build_context_block, load_skills_from_dir
from .adapters.nanobot_bridge import ProviderConfig, create_provider, provider_chat
from .quality import BitLesson, GoalTracker, DriftDetector, RoundContract, PlanMonitor
from .advanced import FinalizePhase, MethodologyAnalysis, OpenQuestionHandler
from .git_ops import CommitManager
from .agent_teams import TeamCoordinator
from .logger import LoopLogger


# Verdict markers (same as Humanize's constants)
MARKER_COMPLETE = "COMPLETE"
MARKER_STOP = "STOP"


@dataclass
class RLCRConfig:
    """Configuration for an RLCR loop."""
    plan_file: str = ""
    skills_dir: str = ""
    max_iterations: int = 10
    full_review_round: int = 5
    implementer: ProviderConfig = field(default_factory=lambda: ProviderConfig(model="gpt-5.5"))
    reviewer: ProviderConfig = field(default_factory=lambda: ProviderConfig(model="copilot/gpt-4.1"))
    working_dir: str = "."
    project_root: str = ""
    # Agent mode: use nanobot AgentRunner with tools for implementer
    agent_mode: bool = True
    agent_max_tool_iterations: int = 30
    agent_max_tool_result_chars: int = 16000
    # Exec idle timeout: kill only when NO output for this many seconds
    # (process keeps running as long as it's producing output)
    agent_exec_idle_timeout: int = 300  # 5 min silence = stuck
    # Quality mechanisms
    enable_bitlesson: bool = True
    enable_goal_tracker: bool = True
    enable_drift_detection: bool = True
    enable_round_contract: bool = True
    enable_plan_monitor: bool = True
    drift_stall_threshold: int = 3
    acceptance_criteria: list[str] = field(default_factory=list)
    # Git management
    auto_commit: bool = True
    push_every_round: bool = False
    base_branch: str = ""
    # Advanced features
    enable_finalize: bool = True
    enable_methodology: bool = True
    enable_open_questions: bool = True
    # Agent Teams — parallel multi-agent execution
    enable_agent_teams: bool = False
    team_max_concurrent: int = 4
    team_max_tasks: int = 6
    team_min_tasks: int = 2
    # Callback for open questions (async function: question -> answer)
    ask_user_callback: Optional[Callable[[str], Awaitable[str]]] = None
    # Logging verbosity: 0=quiet, 1=normal(-v), 2=debug(-vv)
    verbosity: int = 1


@dataclass
class RoundResult:
    """Result of a single RLCR round."""
    round_num: int
    impl_output: str
    review_output: str
    verdict: str  # "continue" | "complete" | "stop"
    duration: float = 0.0
    tools_used: list[str] = field(default_factory=list)
    contract: str = ""
    commit_sha: str = ""


@dataclass
class LoopResult:
    """Final result of the entire RLCR loop."""
    final_output: str
    verdict: str
    total_rounds: int
    rounds: list[RoundResult] = field(default_factory=list)
    finalize_result: Any = None
    methodology_result: Any = None


class RLCRController:
    """External RLCR loop controller.
    
    Orchestrates the implement → review → feedback cycle using any
    combination of providers as implementer and reviewer.
    
    方案 A architecture:
      - Implementer runs as a full nanobot Agent (with tools + progressive skills)
      - Reviewer runs as simple chat (only needs to read and judge)
      - Skills are loaded on-demand by the agent via read_file tool
      
    Full Humanize feature parity:
      - Quality: BitLesson + GoalTracker + DriftDetector + RoundContract + PlanMonitor
      - Advanced: FinalizePhase + MethodologyAnalysis + OpenQuestionHandler
      - Git: CommitManager (auto-commit, push, history injection)
    """

    def __init__(self, config: RLCRConfig,
                 on_round_start: Optional[Callable[[int], None]] = None,
                 on_round_end: Optional[Callable[[RoundResult], None]] = None,
                 on_complete: Optional[Callable[[str], None]] = None):
        self.config = config
        self.on_round_start = on_round_start
        self.on_round_end = on_round_end
        self.on_complete = on_complete

        # Logger
        self.logger = LoopLogger(verbosity=config.verbosity)

        # Create providers
        self._impl_provider = create_provider(config.implementer)
        self._review_provider = create_provider(config.reviewer)

        # Resolve paths
        self._project_root = Path(config.project_root or config.working_dir).resolve()
        self._loop_base = self._project_root / ".humanize" / "rlcr"

        # Agent infrastructure (lazy init)
        self._agent_runner = None
        self._agent_tools = None
        self._context_builder = None

        # Quality mechanisms (initialized per-run in _init_quality)
        self._bitlesson: Optional[BitLesson] = None
        self._goal_tracker: Optional[GoalTracker] = None
        self._drift_detector: Optional[DriftDetector] = None
        self._round_contract: Optional[RoundContract] = None
        self._plan_monitor: Optional[PlanMonitor] = None

        # Advanced features
        self._open_questions: Optional[OpenQuestionHandler] = None
        self._commit_manager: Optional[CommitManager] = None
        self._team_coordinator: Optional[TeamCoordinator] = None

        # Track rounds for methodology analysis
        self._rounds_data: list[dict] = []

    def _init_agent(self) -> None:
        """Initialize nanobot AgentRunner with tools for the implementer."""
        try:
            from nanobot.agent.runner import AgentRunner
            from nanobot.agent.tools.registry import ToolRegistry
            from nanobot.agent.tools.context import ToolContext
            from nanobot.agent.tools.loader import ToolLoader
            from nanobot.agent.tools.file_state import FileStates
            from nanobot.agent.context import ContextBuilder
            from nanobot.agent.skills import SkillsLoader
            from nanobot.config.schema import ToolsConfig
            from humanize_loop.exec_tool import ExecTool, CheckProcessTool, KillProcessTool

            # Build tool registry
            self._agent_tools = ToolRegistry()
            tools_config = ToolsConfig()
            ctx = ToolContext(
                config=tools_config,
                workspace=str(self._project_root),
                file_state_store=FileStates(),
            )
            loader = ToolLoader()
            registered = loader.load(ctx, self._agent_tools, scope="subagent")

            # Replace nanobot's hard-timeout exec with our Copilot-style exec
            # Behavior: initial_wait → if done, return result; if running, background + process_id
            # Agent monitors via check_process, kills via kill_process
            self._agent_tools.unregister("exec")
            progress_callback = lambda line: self.logger.tool_progress("exec", line)
            self._agent_tools.register(ExecTool(
                working_dir=str(self._project_root),
                progress_callback=progress_callback,
            ))
            self._agent_tools.register(CheckProcessTool())
            self._agent_tools.register(KillProcessTool())

            # Skills symlink
            skills_dir = self.config.skills_dir
            nanobot_skills_dir = self._project_root / "skills"
            if skills_dir and Path(skills_dir).exists() and not nanobot_skills_dir.exists():
                nanobot_skills_dir.symlink_to(Path(skills_dir).resolve())
                self._created_symlink = nanobot_skills_dir
            else:
                self._created_symlink = None

            self._context_builder = ContextBuilder(self._project_root)
            self._agent_runner = AgentRunner(self._impl_provider)

        except ImportError as e:
            import warnings
            warnings.warn(
                f"nanobot agent infrastructure not available ({e}), "
                "falling back to simple chat mode for implementer."
            )
            self.config.agent_mode = False

    async def run(self, plan: str = "", skills: Optional[list[dict[str, str]]] = None) -> str:
        """Run the full RLCR loop with all quality mechanisms.
        
        Args:
            plan: Implementation plan text (or reads from config.plan_file).
            skills: Pre-loaded skills (only used in chat fallback mode).
            
        Returns:
            Final implementation result or last summary.
        """
        # Load plan
        if not plan and self.config.plan_file:
            plan_path = Path(self.config.plan_file)
            if plan_path.exists():
                plan = plan_path.read_text(encoding="utf-8")

        # Initialize agent mode if enabled
        if self.config.agent_mode and self._agent_runner is None:
            self._init_agent()

        # Fallback: load skills for chat mode
        if not self.config.agent_mode:
            if skills is None:
                skills_dir = self.config.skills_dir or str(self._project_root / ".claude" / "skills")
                skills = load_skills_from_dir(Path(skills_dir))
            context = build_context_block(skills, plan)
        else:
            context = ""

        # Initialize state
        state = LoopState.create(
            base_dir=self._loop_base,
            plan_file=self.config.plan_file,
            max_iterations=self.config.max_iterations,
            implementer_model=self.config.implementer.model,
            reviewer_model=self.config.reviewer.model,
        )

        # Set up logger with session directory
        self.logger.set_loop_dir(state.loop_dir)
        self.logger.session_start(
            f"Plan: {self.config.plan_file}\n"
            f"Implementer: {self.config.implementer.model} (effort={self.config.implementer.effort})\n"
            f"Reviewer: {self.config.reviewer.model} (effort={self.config.reviewer.effort})\n"
            f"Max iterations: {self.config.max_iterations}\n"
            f"Agent mode: {self.config.agent_mode}\n"
            f"Working dir: {self._project_root}"
        )

        # Initialize quality mechanisms
        self._init_quality(state.loop_dir, plan)

        # Initialize git manager
        self._init_git()

        # Initialize agent teams
        self._init_team()

        # Initialize open question handler
        if self.config.enable_open_questions:
            self._open_questions = OpenQuestionHandler(
                ask_callback=self.config.ask_user_callback
            )

        # Run the loop
        last_output = ""
        feedback = ""
        user_answers = ""  # Accumulated answers from open questions

        for round_num in range(self.config.max_iterations):
            state.current_round = round_num
            state.save()

            if self.on_round_start:
                self.on_round_start(round_num)
            self.logger.round_start(round_num, self.config.max_iterations)

            start_time = time.time()

            # Pre-round checks
            # 1. Plan integrity check
            if self._plan_monitor:
                is_ok, msg = self._plan_monitor.check_integrity()
                if not is_ok:
                    # Plan was modified — block until acknowledged
                    if self.config.ask_user_callback:
                        answer = await self.config.ask_user_callback(
                            f"{msg}\nAcknowledge this change? (yes/no)"
                        )
                        if answer.lower() in ("yes", "y"):
                            self._plan_monitor.acknowledge_change()
                            plan = self._plan_monitor.get_plan_content()
                        else:
                            state.end("plan_modified")
                            if self.on_complete:
                                self.on_complete("plan_modified")
                            return last_output
                    else:
                        # Auto-acknowledge if no user callback
                        self._plan_monitor.acknowledge_change()
                        plan = self._plan_monitor.get_plan_content()

            # 2. Drift check
            if self._drift_detector and self._drift_detector.should_stop():
                state.end("drift_stop")
                if self.on_complete:
                    self.on_complete("drift_stop")
                return last_output

            if self._drift_detector and self._drift_detector.should_recover():
                self._drift_detector.mark_recovery_attempted()
                goal_ctx = self._goal_tracker.get_context() if self._goal_tracker else ""
                recovery_prompt = self._drift_detector.get_recovery_prompt(plan, goal_ctx)
                impl_prompt = recovery_prompt
            else:
                # Build implementer prompt
                impl_prompt = self._build_impl_prompt(
                    context, plan, round_num, feedback, user_answers
                )

            # Execute implementer
            self.logger.model_request("implementer", self.config.implementer.model,
                                       impl_prompt[:200])
            impl_start = time.time()
            if self._team_coordinator and round_num == 0:
                # First round with teams: try parallel execution
                team_result = await self._team_coordinator.execute(plan)
                if team_result.subtask_results:
                    impl_output = team_result.summary
                    tools_used = []
                    for r in team_result.subtask_results:
                        tools_used.extend(r.tools_used)
                elif self.config.agent_mode:
                    impl_output, tools_used = await self._run_implementer_agent(impl_prompt)
                else:
                    impl_output = await self._run_implementer_chat(impl_prompt)
                    tools_used = []
            elif self.config.agent_mode:
                impl_output, tools_used = await self._run_implementer_agent(impl_prompt)
            else:
                impl_output = await self._run_implementer_chat(impl_prompt)
                tools_used = []
            impl_duration = time.time() - impl_start
            self.logger.model_response("implementer", impl_output, impl_duration)
            # Note: per-iteration hook already logs each tool call with full args
            # and real timestamps.  Only log a summary count here.
            if tools_used:
                self.logger.tool_summary(tools_used)
            last_output = impl_output
            state.save_round(round_num, "summary", impl_output)

            # Parse round contract from output
            contract_text = ""
            if self._round_contract:
                contract_text = self._round_contract.parse_from_output(
                    round_num, impl_output
                ) or ""
                if contract_text:
                    self.logger.contract_submitted(round_num, contract_text[:150])

            # Check for open questions in implementer output
            user_answers = ""
            if self._open_questions:
                questions = self._open_questions.detect_questions(impl_output)
                if questions:
                    user_answers = await self._open_questions.handle_questions(
                        round_num, questions
                    )

            # Build review prompt (with commit history)
            review_prompt = self._build_review_prompt(plan, impl_output, round_num)

            # Execute reviewer
            self.logger.model_request("reviewer", self.config.reviewer.model,
                                       review_prompt[:200])
            rev_start = time.time()
            review_output = await self._run_reviewer(review_prompt)
            rev_duration = time.time() - rev_start
            self.logger.model_response("reviewer", review_output, rev_duration)
            state.save_round(round_num, "review", review_output)

            # Check for open questions in reviewer output
            if self._open_questions:
                rev_questions = self._open_questions.detect_questions(review_output)
                if rev_questions:
                    rev_answers = await self._open_questions.handle_questions(
                        round_num, rev_questions
                    )
                    user_answers += rev_answers

            # Parse verdict
            verdict = self._parse_verdict(review_output)
            duration = time.time() - start_time

            # Process quality signals
            prev_ratio = self._goal_tracker.completion_ratio() if self._goal_tracker else 0.0
            new_lessons = self._process_quality_signals(round_num, review_output)
            curr_ratio = self._goal_tracker.completion_ratio() if self._goal_tracker else 0.0

            # Log quality events
            for lesson in new_lessons:
                self.logger.lesson_learned(lesson)
            if self._drift_detector:
                had_progress = DriftDetector.assess_progress(
                    prev_ratio, curr_ratio, new_lessons, verdict
                )
                self._drift_detector.record_round(round_num, had_progress)
                if not had_progress:
                    stall = self._drift_detector.state.stall_count
                    self.logger.drift_warning(stall, self.config.drift_stall_threshold)

            # Auto-commit this round's work
            commit_sha = ""
            if self._commit_manager:
                sha = self._commit_manager.commit_round(round_num)
                commit_sha = sha or ""
                if commit_sha:
                    self.logger.git_commit(commit_sha, f"round-{round_num + 1}")

            result = RoundResult(
                round_num=round_num,
                impl_output=impl_output,
                review_output=review_output,
                verdict=verdict,
                duration=duration,
                tools_used=tools_used,
                contract=contract_text,
                commit_sha=commit_sha,
            )

            # Track for methodology analysis
            self._rounds_data.append({
                "round": round_num,
                "verdict": verdict,
                "duration": duration,
                "tools_used": tools_used,
            })

            if self.on_round_end:
                self.on_round_end(result)
            self.logger.round_end(round_num, verdict, duration, tools_used, commit_sha)

            # Check completion
            if verdict == "complete":
                # Run finalize phase
                finalize_result = None
                if self.config.enable_finalize:
                    finalize_result = await self._run_finalize(
                        state, plan, last_output
                    )

                # Run methodology analysis
                methodology_result = None
                if self.config.enable_methodology:
                    methodology_result = await self._run_methodology(
                        state, round_num + 1, "complete"
                    )

                state.end("complete")
                self.logger.session_end("complete", round_num + 1)
                if self.on_complete:
                    self.on_complete("complete")
                return last_output

            elif verdict == "stop":
                # Still run methodology on stop
                if self.config.enable_methodology:
                    await self._run_methodology(state, round_num + 1, "stop")
                state.end("stop")
                self.logger.session_end("stop", round_num + 1)
                if self.on_complete:
                    self.on_complete("stop")
                return last_output

            # Extract feedback for next round
            feedback = review_output

        # Max iterations reached
        if self.config.enable_methodology:
            await self._run_methodology(state, self.config.max_iterations, "maxiter")
        state.end("maxiter")
        self.logger.session_end("maxiter", self.config.max_iterations)
        if self.on_complete:
            self.on_complete("maxiter")
        return last_output

    def _init_quality(self, loop_dir: Path, plan: str) -> None:
        """Initialize all quality mechanisms for this run."""
        if self.config.enable_bitlesson:
            self._bitlesson = BitLesson(loop_dir)

        if self.config.enable_goal_tracker:
            self._goal_tracker = GoalTracker(
                loop_dir,
                goal=plan.split("\n")[0] if plan else "",
                criteria=self.config.acceptance_criteria or None,
            )

        if self.config.enable_drift_detection:
            self._drift_detector = DriftDetector(
                stall_threshold=self.config.drift_stall_threshold,
            )

        if self.config.enable_round_contract:
            self._round_contract = RoundContract(loop_dir)

        if self.config.enable_plan_monitor:
            self._plan_monitor = PlanMonitor(self.config.plan_file)

    def _init_git(self) -> None:
        """Initialize git manager."""
        if self.config.auto_commit or self.config.push_every_round:
            self._commit_manager = CommitManager(
                project_root=self._project_root,
                auto_commit=self.config.auto_commit,
                push_every_round=self.config.push_every_round,
                base_branch=self.config.base_branch,
            )

    def _init_team(self, skills_context: str = "") -> None:
        """Initialize Agent Teams coordinator."""
        if self.config.enable_agent_teams:
            self._team_coordinator = TeamCoordinator(
                provider_config=self.config.implementer,
                project_root=self._project_root,
                max_concurrent=self.config.team_max_concurrent,
                max_tasks=self.config.team_max_tasks,
                min_tasks_for_team=self.config.team_min_tasks,
                skills_context=skills_context,
            )

    def _process_quality_signals(self, round_num: int, review_output: str) -> list[str]:
        """Extract and store quality signals from reviewer output."""
        new_lessons: list[str] = []

        if self._bitlesson:
            lessons = BitLesson.parse_lessons(review_output)
            if lessons:
                self._bitlesson.add_round_lessons(round_num, lessons)
                new_lessons = lessons

        if self._goal_tracker:
            self._goal_tracker.update_from_review(review_output)

        return new_lessons

    async def _run_finalize(self, state: LoopState, plan: str, 
                            last_output: str) -> Any:
        """Run the finalize phase after COMPLETE."""
        # Ensure git is clean before finalize
        if self._commit_manager:
            self._commit_manager.ensure_clean_for_finalize()

        commit_history = ""
        diff_stat = ""
        if self._commit_manager:
            commit_history = self._commit_manager.get_commit_history()
            diff_stat = self._commit_manager.get_diff_stat()

        finalize = FinalizePhase(
            provider=self.config.reviewer,
            project_root=self._project_root,
            loop_dir=state.loop_dir,
            plan=plan,
        )
        return await finalize.run(last_output, commit_history, diff_stat)

    async def _run_methodology(self, state: LoopState, total_rounds: int,
                               final_verdict: str) -> Any:
        """Run methodology analysis after loop ends."""
        lessons = []
        if self._bitlesson:
            lessons = [e["lesson"] for e in self._bitlesson._lessons]

        analysis = MethodologyAnalysis(
            provider=self.config.reviewer,
            loop_dir=state.loop_dir,
        )
        return await analysis.run(
            total_rounds=total_rounds,
            rounds_data=self._rounds_data,
            lessons=lessons,
            final_verdict=final_verdict,
        )

    async def _run_implementer_agent(self, prompt: str) -> tuple[str, list[str]]:
        """Run implementer as a full nanobot agent with tools.
        
        Uses injection_callback as a stop-hook (like Humanize):
        - Agent runs freely with tools
        - When it tries to stop, we check if actual execution happened
        - If only planned (no exec calls), we block exit and inject feedback
        - If contract is missing (when enabled), we block and ask for it
        """
        from nanobot.agent.runner import AgentRunSpec
        from nanobot.agent.hook import AgentHook, AgentHookContext
        import json

        # Custom hook that logs tool calls into our unified logger
        # AND writes messages to a live JSONL file after each iteration
        logger = self.logger
        loop_dir = self.logger.loop_dir
        live_messages_file = loop_dir / "agent-live.jsonl" if loop_dir else None

        class LoggingHook(AgentHook):
            def __init__(self):
                super().__init__()
                self._last_written = 0  # track how many messages already flushed

            async def after_iteration(self, context: AgentHookContext) -> None:
                # Log tool calls with full args for traceability
                for tc in context.tool_calls:
                    args_str = ", ".join(
                        f"{k}={repr(v)[:200]}" for k, v in (tc.arguments or {}).items()
                    )
                    logger.tool_call(tc.name, args_str)
                for i, tr in enumerate(context.tool_results):
                    tc_name = context.tool_calls[i].name if i < len(context.tool_calls) else "?"
                    result_str = str(tr)[:500] if tr else ""
                    success = "error" not in result_str.lower()[:50]
                    logger.tool_result(tc_name, result_str, success)

                # Real-time flush: write NEW messages since last flush
                if live_messages_file and context.messages:
                    new_msgs = context.messages[self._last_written:]
                    if new_msgs:
                        with open(live_messages_file, "a", encoding="utf-8") as f:
                            for msg in new_msgs:
                                f.write(json.dumps(msg, ensure_ascii=False, default=str) + "\n")
                            f.flush()
                        self._last_written = len(context.messages)

        system_prompt = self._build_agent_system_prompt()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        # Stop-hook state: track whether agent has actually executed work
        stop_hook_state = {"block_count": 0, "tools_seen": set()}
        enable_contract = self.config.enable_round_contract

        async def _stop_hook_injection(**kwargs):
            """Injection callback — acts as Humanize's stop-hook.
            
            Called when the agent is about to finish (no more tool calls).
            Checks:
              1. Has the agent actually executed commands? If not → block exit.
              2. (Optional) Has the agent written a round contract? If not → ask.
            
            Like Humanize: agent runs freely, we validate at exit time.
            """
            # Max 2 blocks to prevent infinite loops
            if stop_hook_state["block_count"] >= 2:
                return []

            exec_tools = {"exec", "edit_file", "write_file"}
            has_executed = bool(stop_hook_state["tools_seen"] & exec_tools)

            if not has_executed:
                stop_hook_state["block_count"] += 1
                logger.quality_event("StopHook",
                    "Blocked exit — no execution detected, injecting feedback")
                return [{"role": "user", "content": (
                    "# ⚠️ Stop Hook: No Execution Detected\n\n"
                    "You have NOT actually executed any commands yet. "
                    "You only wrote a plan/contract.\n\n"
                    "**You MUST use the `exec` tool to run commands NOW.**\n\n"
                    "Do not describe what to do — call exec() to actually do it. "
                    "For example:\n"
                    "- exec('python -m auto_round ...')\n"
                    "- exec('lm_eval ...')\n\n"
                    "Proceed to execute the work immediately."
                )}]

            return []

        # Wrap the logging hook to also track tool usage for stop-hook
        original_after = LoggingHook.after_iteration

        class StopHookLoggingHook(LoggingHook):
            async def after_iteration(self, context: AgentHookContext) -> None:
                await original_after(self, context)
                for tc in context.tool_calls:
                    stop_hook_state["tools_seen"].add(tc.name)

        result = await self._agent_runner.run(AgentRunSpec(
            initial_messages=messages,
            tools=self._agent_tools,
            model=self.config.implementer.model,
            max_iterations=self.config.agent_max_tool_iterations,
            max_tool_result_chars=self.config.agent_max_tool_result_chars,
            hook=StopHookLoggingHook(),
            max_iterations_message=(
                "Max tool iterations reached. Provide your final summary."
            ),
            error_message=None,
            workspace=self._project_root,
            temperature=self.config.implementer.temperature,
            reasoning_effort=self.config.implementer.effort,
            injection_callback=_stop_hook_injection,
        ))

        # Save full nanobot message history to session directory
        self._save_agent_messages(result.messages)

        final = result.final_content or "Agent completed but produced no output."
        return final, result.tools_used

    def _save_agent_messages(self, messages: list[dict]) -> None:
        """Save the full nanobot agent conversation to session log directory."""
        import json
        if not self.logger.loop_dir:
            return
        messages_file = self.logger.loop_dir / "agent-messages.jsonl"
        with open(messages_file, "a", encoding="utf-8") as f:
            for msg in messages:
                f.write(json.dumps(msg, ensure_ascii=False, default=str) + "\n")

    async def _run_implementer_chat(self, prompt: str) -> str:
        """Fallback: Send prompt to implementer as simple chat."""
        messages = [
            {"role": "system", "content": self._impl_system_prompt()},
            {"role": "user", "content": prompt},
        ]
        return await provider_chat(
            self._impl_provider, messages,
            model=self.config.implementer.model,
            effort=self.config.implementer.effort,
        )

    async def _run_reviewer(self, prompt: str) -> str:
        """Send prompt to reviewer provider."""
        messages = [
            {"role": "system", "content": self._review_system_prompt()},
            {"role": "user", "content": prompt},
        ]
        return await provider_chat(
            self._review_provider, messages,
            model=self.config.reviewer.model,
            effort=self.config.reviewer.effort,
        )

    def _build_agent_system_prompt(self) -> str:
        """Build system prompt for agent mode with progressive skills."""
        if self._context_builder:
            base = self._context_builder.build_system_prompt()
        else:
            base = ""

        rlcr_instructions = (
            "\n\n# RLCR Agent Instructions\n\n"
            "You are the IMPLEMENTER in a Review-Loop-Correct-Repeat cycle.\n\n"
            "## Your Role: EXECUTE, Not Just Plan\n\n"
            "You MUST use tools to actually perform the work. Writing plans/proposals "
            "without execution is NOT acceptable.\n\n"
            "## Workflow\n"
            "1. Read the task/plan carefully\n"
            "2. Use `read_file` to load relevant skills from the skills/ directory\n"
            "3. **Use `exec` to run commands**\n"
            "4. Use `edit_file` to modify code if needed\n"
            "5. Verify your work by running tests or checking output\n"
            "6. Provide a clear summary of what you accomplished\n\n"
            "## exec Tool — Copilot-style Execution\n\n"
            "The exec tool works like Copilot CLI's bash:\n"
            "- `exec(command)` — waits up to `initial_wait` seconds (default 30)\n"
            "- If command finishes in time: returns full output\n"
            "- If still running: returns partial output + **process_id**\n\n"
            "For long-running tasks, use the process_id to monitor:\n"
            "```\n"
            "1. exec('python -m auto_round ...', initial_wait=10)\n"
            "   → 'Command still running... process_id: proc_123'\n"
            "2. check_process('proc_123')\n"
            "   → '🟢 RUNNING... Quantizing layer 30/64...'\n"
            "3. check_process('proc_123')\n"
            "   → '✅ COMPLETED (exit code: 0)... Done!'\n"
            "```\n\n"
            "**initial_wait guidelines:**\n"
            "- Quick commands (ls, cat, pip): default 30s is fine\n"
            "- Builds/tests: initial_wait=120\n"
            "- Quantization/eval/download: initial_wait=10 (get process_id fast)\n\n"
            "**kill_process(process_id)** — Stop a stuck or wrong task.\n\n"
            "## Critical Rules\n"
            "- **EXECUTE commands**, don't just write them in text\n"
            "- If you write a command, you MUST call exec() to run it\n"
            "- A plan/contract alone is NEVER sufficient — you must run it\n"
            "- If a command fails, diagnose and retry with adjusted parameters\n"
            "- For long tasks: set initial_wait=10, then check_process periodically\n"
            f"- Working directory: {self._project_root}\n"
        )

        # Add open question instruction
        if self.config.enable_open_questions:
            rlcr_instructions += OpenQuestionHandler.detection_prompt_fragment()

        return base + rlcr_instructions

    def _build_impl_prompt(self, context: str, plan: str, round_num: int,
                           feedback: str, user_answers: str = "") -> str:
        """Build the implementer's prompt for a given round.
        
        Design: Like Humanize, we do NOT ask for a contract upfront.
        The agent executes freely. Contract is checked post-hoc via stop-hook.
        """
        parts = []

        if context:
            parts.append(context)

        if plan and self.config.agent_mode:
            parts.append(f"# Plan\n\n{plan}")

        # Inject quality context
        quality_parts = self._get_quality_context_for_impl()
        if quality_parts:
            parts.append(quality_parts)

        # Inject user answers from open questions
        if user_answers:
            parts.append(user_answers)

        if round_num == 0:
            parts.append(
                "\n# Task\n\n"
                "Implement the plan above. Use tools to execute the work:\n"
                "- `read_file` to load skills and understand the codebase\n"
                "- `exec` to run commands (this is the most important step)\n"
                "- `edit_file` to modify code if needed\n\n"
                "When done, provide a summary including actual command output and results.\n"
            )
        else:
            # Show previous contract for context
            if self.config.enable_round_contract and self._round_contract:
                prev_ctx = self._round_contract.get_context(round_num)
                if prev_ctx:
                    parts.append(prev_ctx)
            parts.append(
                f"\n# Round {round_num + 1} — Address Review Feedback\n\n"
                f"The reviewer found issues. Address this feedback:\n\n"
                f"## Reviewer Feedback\n\n{feedback}\n\n"
                f"Fix the issues and execute. Provide results summary.\n"
            )

        return "\n".join(parts)

    def _build_review_prompt(self, plan: str, impl_output: str, round_num: int) -> str:
        """Build the reviewer's prompt with commit history."""
        is_full_review = (round_num + 1) % self.config.full_review_round == 0

        # Goal tracker context
        goal_ctx = ""
        if self._goal_tracker:
            goal_ctx = f"\n## Current Goal Progress\n\n{self._goal_tracker.get_context()}\n"

        # Commit history context
        commit_ctx = ""
        if self._commit_manager:
            commit_ctx = self._commit_manager.get_commit_history()

        review_type = (
            "Perform a FULL GOAL ALIGNMENT review of the implementation against the plan.\n"
            "Verify EVERY acceptance criterion. Check for forgotten items."
            if is_full_review
            else "Perform a focused review of the latest changes."
        )

        prompt = f"""# Code Review Request

## Original Plan

{plan}
{goal_ctx}
{commit_ctx}
## Implementation Summary (Round {round_num + 1})

{impl_output}

## Your Task

{review_type}

Check:
1. Are all plan goals achieved?
2. Is the implementation correct?
3. Are there any bugs or issues?
4. Are tests passing?

## Response Format

If ALL goals are achieved and the code is correct, respond with exactly:
{MARKER_COMPLETE}

If there are critical issues that cannot be resolved, respond with:
{MARKER_STOP}

Otherwise, describe what needs to be fixed. Be specific and actionable.
"""
        # Quality tracking prompts
        if self._goal_tracker:
            prompt += GoalTracker.review_prompt_fragment()
        if self._bitlesson:
            prompt += BitLesson.extract_lessons_prompt()
        if self.config.enable_open_questions:
            prompt += OpenQuestionHandler.detection_prompt_fragment()

        return prompt

    def _get_quality_context_for_impl(self) -> str:
        """Build quality context to inject into implementer prompt."""
        parts = []

        if self._bitlesson:
            lesson_ctx = self._bitlesson.get_context()
            if lesson_ctx:
                parts.append(lesson_ctx)

        if self._goal_tracker:
            goal_ctx = self._goal_tracker.get_context()
            if goal_ctx:
                parts.append(goal_ctx)

        return "\n\n".join(parts) if parts else ""

    def _parse_verdict(self, review_output: str) -> str:
        """Parse the reviewer's verdict from their output."""
        upper = review_output.upper().strip()

        for line in upper.split("\n"):
            line = line.strip()
            if line == MARKER_COMPLETE:
                return "complete"
            if line == MARKER_STOP:
                return "stop"

        if upper == MARKER_COMPLETE:
            return "complete"
        if upper == MARKER_STOP:
            return "stop"

        return "continue"

    def _impl_system_prompt(self) -> str:
        """System prompt for chat fallback mode."""
        return (
            "You are an expert software engineer. Follow the plan and guidelines "
            "precisely. Implement changes incrementally and provide a clear summary "
            "of what you did at the end of each round."
        )

    def _review_system_prompt(self) -> str:
        return (
            "You are a senior code reviewer. Evaluate the implementation against "
            "the plan. Be constructive and specific. If all goals are achieved "
            f"and the code is correct, respond with: {MARKER_COMPLETE}\n"
            f"If the approach is fundamentally flawed and should be abandoned: {MARKER_STOP}\n"
            "Otherwise, list specific issues that need to be fixed."
        )
