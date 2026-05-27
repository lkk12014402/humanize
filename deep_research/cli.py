"""Deep Research Agent - CLI Entry Point.

Supports two modes:
- Agent mode (default): Tool-calling orchestrator via humanize-loop AgentRunner
- Legacy mode: Pre-orchestrated pipeline (backward compat)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from .config import (
    DeepResearchConfig,
    EnsembleConfig,
    ModelConfig,
    ModelsConfig,
    PipelineConfig,
    RewriteConfig,
    SearchConfig,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Deep Research Agent - Autonomous deep research report generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  # Agent mode (default) — autonomous tool-calling orchestrator
  python -m deep_research "中国新能源汽车产业的发展趋势" \\
    --tavily-key tvly-xxx --api-key sk-xxx --api-base http://10.239.15.43/v1

  # Use GPT-5.2 as orchestrator, minimax as reviewer
  python -m deep_research "AI对医疗行业的影响" \\
    --orchestrator-model gpt-5.2 --openai-key sk-xxx \\
    --reviewer-model minimax-m2.7 --reviewer-api-base http://10.239.15.43/v1

  # From config file
  python -m deep_research --config research_config.json "your query here"

  # Legacy pipeline mode (backward compat)
  python -m deep_research --mode legacy "your query" --tavily-key tvly-xxx
""",
    )

    parser.add_argument("query", nargs="?", help="Research question/topic")
    parser.add_argument("--query-file", help="Read query from file")
    parser.add_argument("--config", help="Path to JSON config file")
    parser.add_argument("--mode", choices=["agent", "legacy"], default="agent",
                       help="'agent' (tool-calling, default) or 'legacy' (pre-orchestrated)")

    # Search settings
    search_group = parser.add_argument_group("Search")
    search_group.add_argument("--tavily-key", help="Tavily API key (or TAVILY_API_KEY env)")
    search_group.add_argument("--search-depth", choices=["basic", "advanced"], default="advanced")
    search_group.add_argument("--max-results", type=int, default=5)
    search_group.add_argument("--search-budget", type=int, default=20,
                             help="Max total search calls (agent mode)")

    # Model settings (shared defaults)
    model_group = parser.add_argument_group("Models (shared defaults)")
    model_group.add_argument("--openai-key", help="OpenAI API key")
    model_group.add_argument("--api-base", help="Default API base URL")
    model_group.add_argument("--api-key", help="Default API key")
    model_group.add_argument("--model", help="Default model for all roles")

    # Per-role model overrides (Agent mode)
    role_group = parser.add_argument_group("Per-role model overrides")
    role_group.add_argument("--orchestrator-model")
    role_group.add_argument("--orchestrator-api-base")
    role_group.add_argument("--orchestrator-api-key")

    role_group.add_argument("--reviewer-model")
    role_group.add_argument("--reviewer-api-base")
    role_group.add_argument("--reviewer-api-key")

    role_group.add_argument("--rewriter-model")
    role_group.add_argument("--rewriter-api-base")
    role_group.add_argument("--rewriter-api-key")

    role_group.add_argument("--researcher-model")
    role_group.add_argument("--researcher-api-base")
    role_group.add_argument("--researcher-api-key")

    # Legacy mode aliases
    role_group.add_argument("--planner-model")
    role_group.add_argument("--planner-api-base")
    role_group.add_argument("--planner-api-key")
    role_group.add_argument("--writer-model")
    role_group.add_argument("--writer-api-base")
    role_group.add_argument("--writer-api-key")
    role_group.add_argument("--merger-model")
    role_group.add_argument("--merger-api-base")
    role_group.add_argument("--merger-api-key")

    # Pipeline settings
    pipe_group = parser.add_argument_group("Pipeline")
    pipe_group.add_argument("--ensemble", action="store_true")
    pipe_group.add_argument("--no-rewrite", action="store_true")
    pipe_group.add_argument("--specialist", action="store_true", default=True,
                           help="Enable multi-agent specialist mode (default: on)")
    pipe_group.add_argument("--no-specialist", action="store_true",
                           help="Disable multi-agent specialist mode (single-agent)")
    pipe_group.add_argument("--max-specialists", type=int, default=4,
                           help="Max concurrent specialists (default 4)")
    pipe_group.add_argument("--max-revisions", type=int, default=2)
    pipe_group.add_argument("--max-iterations", type=int, default=30,
                           help="Max agent tool-call rounds")
    pipe_group.add_argument("--timeout", type=float, default=3600.0,
                           help="Pipeline timeout in seconds (default 3600)")
    pipe_group.add_argument("--api-timeout", type=float, default=600.0,
                           help="Per-request API timeout in seconds (default 600)")
    pipe_group.add_argument("--retry-max", type=int, default=5,
                           help="Max retries for API calls (default 5)")
    pipe_group.add_argument("--rewriter-max-tokens", type=int, default=16384,
                           help="Max output tokens for rewriter LLM (default 16384)")

    # Output settings
    out_group = parser.add_argument_group("Output")
    out_group.add_argument("--output", "-o", help="Output file path")
    out_group.add_argument("--output-dir", default="./output")
    out_group.add_argument("--format", choices=["markdown", "jsonl"], default="markdown")

    # Runtime
    rt_group = parser.add_argument_group("Runtime")
    rt_group.add_argument("--verbose", "-v", action="store_true")
    rt_group.add_argument("--log-dir", default="./logs")

    return parser.parse_args()


def _get_key(args, role_key: str) -> str:
    """Resolve API key for a role: role-specific → openai-key → api-key → env."""
    val = getattr(args, f"{role_key}_api_key", None)
    if val:
        return val
    if args.openai_key:
        return args.openai_key
    if args.api_key:
        return args.api_key
    return os.environ.get("OPENAI_API_KEY", "")


def _get_base(args, role_key: str) -> str:
    """Resolve API base for a role: role-specific → api-base → None."""
    val = getattr(args, f"{role_key}_api_base", None)
    if val:
        return val
    return args.api_base


def _get_model(args, role_key: str, default: str) -> str:
    """Resolve model for a role: role-specific → --model → default."""
    val = getattr(args, f"{role_key}_model", None)
    if val:
        return val
    if args.model:
        return args.model
    return default


def build_config(args) -> DeepResearchConfig:
    """Build the full config from CLI arguments."""
    # If config file specified, load and return
    if args.config:
        config_path = Path(args.config)
        if config_path.exists():
            with open(config_path) as f:
                data = json.load(f)
            config = DeepResearchConfig.from_dict(data)
            # Override tavily key from CLI if provided
            tavily = args.tavily_key or os.environ.get("TAVILY_API_KEY", "")
            if tavily:
                config.search.tavily_api_key = tavily
            return config

    config = DeepResearchConfig()
    config.mode = args.mode

    # Search
    config.search = SearchConfig(
        tavily_api_key=args.tavily_key or os.environ.get("TAVILY_API_KEY", ""),
        max_results_per_query=args.max_results,
        search_depth=args.search_depth,
    )

    # Models (Agent mode)
    default_model = args.model or "minimax-m2.7"
    config.models = ModelsConfig(
        orchestrator=ModelConfig(
            model=_get_model(args, "orchestrator", default_model),
            api_key=_get_key(args, "orchestrator"),
            api_base=_get_base(args, "orchestrator"),
        ),
        reviewer=ModelConfig(
            model=_get_model(args, "reviewer", default_model),
            api_key=_get_key(args, "reviewer"),
            api_base=_get_base(args, "reviewer"),
            temperature=0.2,
        ),
        rewriter=ModelConfig(
            model=_get_model(args, "rewriter", default_model),
            api_key=_get_key(args, "rewriter"),
            api_base=_get_base(args, "rewriter"),
            max_tokens=args.rewriter_max_tokens,
        ),
        researcher=ModelConfig(
            model=_get_model(args, "researcher", default_model),
            api_key=_get_key(args, "researcher"),
            api_base=_get_base(args, "researcher"),
            temperature=0.4,
        ),
    )

    # Pipeline parameters
    use_specialists = not getattr(args, 'no_specialist', False)
    config.pipeline = PipelineConfig(
        search_budget=args.search_budget,
        search_max_results=args.max_results,
        agent_max_iterations=args.max_iterations,
        max_revisions=args.max_revisions,
        use_specialists=use_specialists,
        max_specialists_per_query=getattr(args, 'max_specialists', 4),
    )

    # P0: Timeout & Retry
    config.timeout_seconds = args.timeout
    config.api_request_timeout = args.api_timeout
    config.retry_max_retries = args.retry_max

    # Ensemble
    config.ensemble = EnsembleConfig(enabled=args.ensemble)

    # Rewrite
    config.rewrite = RewriteConfig(enabled=not args.no_rewrite)

    # Output
    config.output_dir = args.output_dir
    config.output_format = args.format
    config.verbose = args.verbose
    config.log_dir = args.log_dir

    return config


async def run_research(query: str, config: DeepResearchConfig) -> str:
    """Execute research and return the final report."""
    if config.mode == "agent":
        from .orchestrator import OrchestratorAgent
        agent = OrchestratorAgent(config)
        return await agent.run(query)
    else:
        # Legacy pre-orchestrated pipeline
        from .pipeline import ResearchPipeline
        from .ensemble import EnsembleResearcher
        if config.ensemble.enabled:
            ensemble = EnsembleResearcher(config)
            result = await ensemble.run(query)
            return result.final_report
        else:
            pipeline = ResearchPipeline(config.pipeline, config.search, config.rewrite)
            result = await pipeline.run(query)
            return result.report


def main():
    args = parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Get query
    query = args.query
    if not query and args.query_file:
        query = Path(args.query_file).read_text(encoding="utf-8").strip()
    if not query:
        print("Error: No query provided. Use positional argument or --query-file.", file=sys.stderr)
        sys.exit(1)

    # Validate tavily key
    tavily_key = args.tavily_key or os.environ.get("TAVILY_API_KEY", "")
    if not tavily_key:
        print("Error: --tavily-key or TAVILY_API_KEY env required.", file=sys.stderr)
        sys.exit(1)

    # Build config
    config = build_config(args)

    # Print banner
    print(f"\n{'='*60}")
    print(f"Deep Research Agent")
    print(f"{'='*60}")
    print(f"Query: {query[:100]}{'...' if len(query) > 100 else ''}")
    print(f"Mode: {config.mode.upper()}")
    if config.mode == "agent":
        print(f"Orchestrator: {config.models.orchestrator.model}")
        print(f"Reviewer: {config.models.reviewer.model}")
        print(f"Rewriter: {config.models.rewriter.model}")
        print(f"Search budget: {config.pipeline.search_budget}")
        print(f"Max iterations: {config.pipeline.agent_max_iterations}")
    print(f"{'='*60}\n")

    start = time.time()
    report = asyncio.run(run_research(query, config))
    elapsed = time.time() - start

    # Output
    output_path = args.output
    if not output_path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_query = query[:50].replace(" ", "_").replace("/", "_")
        ext = "md" if args.format == "markdown" else "jsonl"
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(output_dir / f"{timestamp}_{safe_query}.{ext}")

    if args.format == "jsonl":
        output_data = {
            "query": query,
            "response": report,
            "metadata": {
                "duration_seconds": elapsed,
                "mode": config.mode,
                "model": config.models.orchestrator.model,
                "timestamp": datetime.now().isoformat(),
            },
        }
        Path(output_path).write_text(
            json.dumps(output_data, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    else:
        Path(output_path).write_text(report, encoding="utf-8")

    print(f"\n{'='*60}")
    print(f"DONE in {elapsed:.1f}s")
    print(f"Report: {output_path} ({len(report)} chars, ~{len(report.split())} words)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
