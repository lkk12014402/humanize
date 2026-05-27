"""Batch runner for DeepResearch Bench evaluation.

Reads the DRB task file and runs the agent on each task,
producing a JSONL output compatible with DRB's evaluation pipeline.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

from .config import DeepResearchConfig
from .pipeline import ResearchPipeline
from .ensemble import EnsembleResearcher

logger = logging.getLogger(__name__)


async def run_single_task(
    query: str,
    config: DeepResearchConfig,
    task_idx: int,
    total: int,
) -> dict:
    """Run a single research task and return the result dict."""
    logger.info("Task [%d/%d]: %s", task_idx + 1, total, query[:60])
    start = time.time()

    try:
        if config.ensemble.enabled:
            ensemble = EnsembleResearcher(config)
            result = await ensemble.run(query)
            report = result.final_report
        else:
            pipeline = ResearchPipeline(config.pipeline, config.search, config.rewrite)
            result = await pipeline.run(query)
            report = result.report

        elapsed = time.time() - start
        logger.info(
            "Task [%d/%d] DONE: %d chars in %.1fs",
            task_idx + 1, total, len(report), elapsed,
        )

        return {
            "query": query,
            "response": report,
            "metadata": {
                "duration_seconds": elapsed,
                "chars": len(report),
                "mode": "ensemble" if config.ensemble.enabled else "single",
            },
        }
    except Exception as e:
        elapsed = time.time() - start
        logger.error("Task [%d/%d] FAILED after %.1fs: %s", task_idx + 1, total, elapsed, e)
        return {
            "query": query,
            "response": f"ERROR: {str(e)}",
            "metadata": {"error": str(e), "duration_seconds": elapsed},
        }


async def run_batch(
    tasks_file: str,
    config: DeepResearchConfig,
    output_file: str,
    concurrency: int = 1,
    start_idx: int = 0,
    end_idx: int = -1,
):
    """Run batch evaluation on DRB tasks.

    Args:
        tasks_file: Path to DRB tasks JSONL file.
        config: Research configuration.
        output_file: Output JSONL path.
        concurrency: How many tasks to run in parallel.
        start_idx: Start from this task index (for resuming).
        end_idx: End at this task index (-1 for all).
    """
    # Load tasks
    tasks = []
    with open(tasks_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                tasks.append(data.get("query", data.get("question", "")))

    if end_idx == -1:
        end_idx = len(tasks)
    tasks = tasks[start_idx:end_idx]
    total = len(tasks)

    logger.info("Batch run: %d tasks (idx %d-%d), concurrency=%d", total, start_idx, end_idx, concurrency)

    # Run with concurrency control
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Append mode for resumability
    semaphore = asyncio.Semaphore(concurrency)
    completed = 0

    async def run_with_sem(query, idx):
        nonlocal completed
        async with semaphore:
            result = await run_single_task(query, config, idx, total)
            # Write result immediately (append mode)
            with open(output_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            completed += 1
            return result

    # Execute all tasks
    coros = [run_with_sem(q, i + start_idx) for i, q in enumerate(tasks)]
    results = await asyncio.gather(*coros)

    logger.info("Batch complete: %d/%d tasks succeeded", completed, total)
    return results


def main():
    """CLI entry point for batch evaluation."""
    import argparse

    parser = argparse.ArgumentParser(description="Batch runner for DRB evaluation")
    parser.add_argument("tasks_file", help="Path to DRB tasks JSONL")
    parser.add_argument("--config", required=True, help="Path to config JSON")
    parser.add_argument("--output", "-o", required=True, help="Output JSONL path")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)
    parser.add_argument("--verbose", "-v", action="store_true")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Load config
    with open(args.config) as f:
        config = DeepResearchConfig.from_dict(json.load(f))

    # Run
    asyncio.run(run_batch(
        args.tasks_file,
        config,
        args.output,
        concurrency=args.concurrency,
        start_idx=args.start,
        end_idx=args.end,
    ))


if __name__ == "__main__":
    main()
