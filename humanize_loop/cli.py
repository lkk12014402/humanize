"""CLI entry point for humanize-loop."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt

from .controller import RLCRConfig, RLCRController, RoundResult
from .adapters.nanobot_bridge import ProviderConfig

app = typer.Typer(
    name="humanize-loop",
    help="Multi-agent RLCR loop controller. Uses any LLM as implementer/reviewer.",
    no_args_is_help=True,
)
console = Console()


def _parse_model_effort(spec: str) -> tuple[str, str]:
    """Parse 'model:effort' format, e.g., 'gpt-5.5:high'."""
    if ":" in spec:
        model, effort = spec.rsplit(":", 1)
        if effort in ("xhigh", "high", "medium", "low"):
            return model, effort
    return spec, "high"


async def _cli_ask_user(question: str) -> str:
    """CLI callback for open questions — prompts user interactively."""
    console.print(f"\n[bold yellow]❓ Open Question:[/] {question}")
    answer = Prompt.ask("[bold green]Your answer[/]")
    return answer


@app.command()
def run(
    plan: Path = typer.Argument(..., help="Path to plan.md file"),
    implementer: str = typer.Option(
        "gpt-5.5:high",
        "--implementer", "-i",
        help="Implementer model[:effort]. E.g., gpt-5.5:high, claude-sonnet-4.6",
    ),
    reviewer: str = typer.Option(
        "copilot/gpt-4.1:high",
        "--reviewer", "-r",
        help="Reviewer model[:effort]. E.g., copilot/gpt-4.1:high",
    ),
    skills_dir: Optional[Path] = typer.Option(
        None, "--skills", "-s",
        help="Skills directory (default: .claude/skills/ in project root)",
    ),
    max_iterations: int = typer.Option(
        10, "--max", "-n",
        help="Maximum RLCR iterations",
    ),
    working_dir: Path = typer.Option(
        Path("."), "--workdir", "-C",
        help="Project working directory",
    ),
    api_base: Optional[str] = typer.Option(
        None, "--api-base",
        help="API base URL for generic/local LLM providers",
    ),
    api_key: Optional[str] = typer.Option(
        None, "--api-key",
        help="API key (overrides env vars)",
    ),
    # Quality flags
    no_contract: bool = typer.Option(
        False, "--no-contract",
        help="Disable round contract requirement",
    ),
    no_finalize: bool = typer.Option(
        False, "--no-finalize",
        help="Disable finalize phase after COMPLETE",
    ),
    no_methodology: bool = typer.Option(
        False, "--no-methodology",
        help="Disable methodology analysis after loop ends",
    ),
    no_bitlesson: bool = typer.Option(
        False, "--no-bitlesson",
        help="Disable BitLesson experience accumulation",
    ),
    no_drift: bool = typer.Option(
        False, "--no-drift",
        help="Disable drift detection",
    ),
    drift_threshold: int = typer.Option(
        3, "--drift-threshold",
        help="Rounds without progress before drift triggered",
    ),
    # Git flags
    no_commit: bool = typer.Option(
        False, "--no-commit",
        help="Disable auto-commit after each round",
    ),
    push: bool = typer.Option(
        False, "--push",
        help="Push to remote after each round",
    ),
    base_branch: str = typer.Option(
        "", "--base-branch",
        help="Base branch for diff (default: auto-detect)",
    ),
    # Acceptance criteria
    acceptance_criteria: Optional[list[str]] = typer.Option(
        None, "--ac",
        help="Acceptance criteria (repeat for multiple). E.g., --ac 'Model loads' --ac 'Accuracy >= 70%'",
    ),
    # Agent mode
    no_agent: bool = typer.Option(
        False, "--no-agent",
        help="Use simple chat mode instead of agent mode",
    ),
    # Agent Teams
    team: bool = typer.Option(
        False, "--team",
        help="Enable Agent Teams (parallel multi-agent execution)",
    ),
    team_max_concurrent: int = typer.Option(
        4, "--team-concurrent",
        help="Max concurrent sub-agents in team mode",
    ),
    exec_timeout: int = typer.Option(
        300, "--exec-timeout",
        help="Exec idle timeout: seconds of no output before killing (default 5min). "
             "Process keeps running as long as it produces output.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    debug: bool = typer.Option(False, "--debug", "-vv", help="Extra verbose (show full model responses)"),
):
    """Run an RLCR loop with specified implementer and reviewer."""
    
    # Parse model specs
    impl_model, impl_effort = _parse_model_effort(implementer)
    rev_model, rev_effort = _parse_model_effort(reviewer)

    # Build config
    config = RLCRConfig(
        plan_file=str(plan),
        skills_dir=str(skills_dir) if skills_dir else "",
        max_iterations=max_iterations,
        implementer=ProviderConfig(
            model=impl_model,
            effort=impl_effort,
            api_key=api_key,
            api_base=api_base,
        ),
        reviewer=ProviderConfig(
            model=rev_model,
            effort=rev_effort,
            api_key=api_key,
            api_base=api_base,
        ),
        working_dir=str(working_dir.resolve()),
        project_root=str(working_dir.resolve()),
        agent_mode=not no_agent,
        # Quality
        enable_bitlesson=not no_bitlesson,
        enable_goal_tracker=True,
        enable_drift_detection=not no_drift,
        enable_round_contract=not no_contract,
        enable_plan_monitor=True,
        drift_stall_threshold=drift_threshold,
        acceptance_criteria=acceptance_criteria or [],
        # Git
        auto_commit=not no_commit,
        push_every_round=push,
        base_branch=base_branch,
        # Advanced
        enable_finalize=not no_finalize,
        enable_methodology=not no_methodology,
        enable_open_questions=True,
        ask_user_callback=_cli_ask_user,
        # Agent Teams
        enable_agent_teams=team,
        team_max_concurrent=team_max_concurrent,
        agent_exec_idle_timeout=exec_timeout,
        # Logging
        verbosity=2 if debug else (1 if verbose else 0),
    )

    # Display config
    table = Table(title="RLCR Loop Configuration", show_header=False)
    table.add_column("Key", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Plan", str(plan))
    table.add_row("Implementer", f"{impl_model} (effort={impl_effort})")
    table.add_row("Reviewer", f"{rev_model} (effort={rev_effort})")
    table.add_row("Max Iterations", str(max_iterations))
    table.add_row("Working Dir", str(working_dir.resolve()))
    table.add_row("Agent Mode", "✅" if not no_agent else "❌ (chat fallback)")
    if skills_dir:
        table.add_row("Skills", str(skills_dir))
    # Quality features
    features = []
    if not no_bitlesson:
        features.append("BitLesson")
    features.append("GoalTracker")
    if not no_drift:
        features.append(f"DriftDetect(threshold={drift_threshold})")
    if not no_contract:
        features.append("RoundContract")
    features.append("PlanMonitor")
    if not no_finalize:
        features.append("Finalize")
    if not no_methodology:
        features.append("Methodology")
    features.append("OpenQuestions")
    if team:
        features.append(f"AgentTeams(×{team_max_concurrent})")
    table.add_row("Quality", ", ".join(features))
    table.add_row("Git", f"commit={'✅' if not no_commit else '❌'} push={'✅' if push else '❌'}")
    if acceptance_criteria:
        for i, ac in enumerate(acceptance_criteria):
            table.add_row(f"AC{i+1}", ac)
    console.print(table)
    console.print()

    # Callbacks
    def on_round_start(round_num: int):
        console.print(f"[bold blue]━━━ Round {round_num + 1}/{max_iterations} ━━━[/]")

    def on_round_end(result: RoundResult):
        icon = {"complete": "✅", "stop": "🛑", "continue": "🔄"}[result.verdict]
        extra = ""
        if result.contract:
            extra += " [dim](contract ✓)[/]"
        if result.commit_sha:
            extra += f" [dim]({result.commit_sha[:7]})[/]"
        console.print(
            f"  {icon} Verdict: [bold]{result.verdict}[/] "
            f"({result.duration:.1f}s){extra}"
        )
        if verbose and result.verdict == "continue":
            review_preview = result.review_output[:300]
            console.print(f"  [dim]{review_preview}...[/]")

    def on_complete(reason: str):
        icons = {
            "complete": "🎉", "stop": "🛑", "maxiter": "⏱️",
            "error": "❌", "drift_stop": "🌀", "plan_modified": "📝",
            "cancelled": "🚫",
        }
        console.print()
        console.print(Panel(
            f"{icons.get(reason, '?')} Loop ended: [bold]{reason}[/]",
            border_style="green" if reason == "complete" else "yellow",
        ))

    # Run
    controller = RLCRController(
        config,
        on_round_start=on_round_start,
        on_round_end=on_round_end,
        on_complete=on_complete,
    )

    try:
        result = asyncio.run(controller.run())
        # Show log file location
        if controller.logger.log_file_path:
            log_dir = controller.logger.log_file_path.parent
            console.print(
                f"\n[dim]📄 Session log: {controller.logger.log_file_path}[/]"
            )
            console.print(
                f"[dim]   tail -f {controller.logger.log_file_path}  ← 实时查看运行状态[/]"
            )
            console.print(
                f"[dim]   tail -f {log_dir}/agent-live.jsonl  ← 实时查看完整对话[/]"
            )
        if verbose or debug:
            console.print("\n[bold]Final Output:[/]")
            console.print(result[:2000])
    except KeyboardInterrupt:
        console.print("\n[yellow]Cancelled by user[/]")
        if controller.logger.log_file_path:
            console.print(f"[dim]📄 Log: {controller.logger.log_file_path}[/]")
        sys.exit(130)
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/]")
        if controller.logger.log_file_path:
            console.print(f"[dim]📄 Log: {controller.logger.log_file_path}[/]")
        if verbose or debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)


@app.command()
def status(
    working_dir: Path = typer.Option(Path("."), "--workdir", "-C"),
):
    """Show status of active RLCR loops."""
    from .state import LoopState

    base_dir = working_dir.resolve() / ".humanize" / "rlcr"
    active = LoopState.find_active(base_dir)

    if active:
        console.print(Panel(
            f"[bold green]Active loop found[/]\n"
            f"Dir: {active.loop_dir}\n"
            f"Round: {active.current_round}/{active.max_iterations}\n"
            f"Implementer: {active.implementer_model}\n"
            f"Reviewer: {active.reviewer_model}",
            title="RLCR Status",
        ))
    else:
        console.print("[dim]No active RLCR loops found.[/]")


@app.command()
def cancel(
    working_dir: Path = typer.Option(Path("."), "--workdir", "-C"),
):
    """Cancel the active RLCR loop."""
    from .state import LoopState

    base_dir = working_dir.resolve() / ".humanize" / "rlcr"
    if LoopState.cancel(base_dir):
        console.print("[yellow]Active loop cancelled.[/]")
    else:
        console.print("[dim]No active loop to cancel.[/]")


@app.command()
def providers():
    """List available providers (from nanobot registry)."""
    try:
        from nanobot.providers.registry import PROVIDERS
        table = Table(title="Available Providers (via nanobot)")
        table.add_column("Name", style="cyan")
        table.add_column("Backend", style="green")
        table.add_column("Keywords", style="dim")

        for spec in PROVIDERS:
            table.add_row(spec.name, spec.backend, ", ".join(spec.keywords[:3]))
        console.print(table)
    except ImportError:
        console.print("[yellow]nanobot not installed. Available backends:[/]")
        console.print("  - OpenAI-compatible (any endpoint)")
        console.print("  - Install nanobot-ai for 20+ providers")


@app.command()
def logs(
    working_dir: Path = typer.Option(Path("."), "--workdir", "-C"),
    follow: bool = typer.Option(False, "--follow", "-f", help="Follow log output (like tail -f)"),
    lines: int = typer.Option(50, "--lines", "-n", help="Number of lines to show"),
):
    """Show session logs from the latest or active RLCR loop."""
    import subprocess

    base_dir = working_dir.resolve() / ".humanize" / "rlcr"
    if not base_dir.exists():
        console.print("[dim]No RLCR sessions found.[/]")
        return

    # Find latest session directory (sorted by timestamp name)
    sessions = sorted(base_dir.iterdir(), reverse=True)
    log_file = None
    for session_dir in sessions:
        candidate = session_dir / "session.log"
        if candidate.exists():
            log_file = candidate
            break

    if not log_file:
        console.print("[dim]No session.log found. Run with -v to enable logging.[/]")
        console.print(f"[dim]Checked: {base_dir}[/]")
        return

    console.print(f"[bold]📄 Log file:[/] {log_file}")
    console.print(f"[dim]Also available: round-*-summary.md, round-*-review.md[/]")
    console.print()

    if follow:
        console.print("[dim]Following... (Ctrl+C to stop)[/]\n")
        subprocess.run(["tail", "-f", str(log_file)])
    else:
        # Show last N lines
        content = log_file.read_text(encoding="utf-8")
        lines_list = content.splitlines()
        display = lines_list[-lines:] if len(lines_list) > lines else lines_list
        for line in display:
            console.print(line)


if __name__ == "__main__":
    app()
