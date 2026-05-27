"""Utility functions for output formatting."""

from __future__ import annotations

import json
from pathlib import Path


def to_drb_jsonl(query: str, report: str, output_path: str):
    """Save report in DeepResearch Bench compatible JSONL format.

    Format matches: {"query": "...", "response": "..."}
    """
    data = {"query": query, "response": report}
    Path(output_path).write_text(
        json.dumps(data, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def batch_to_drb_jsonl(results: list[dict], output_path: str):
    """Save multiple results in JSONL format for DRB evaluation.

    Each dict should have 'query' and 'response' keys.
    """
    lines = []
    for item in results:
        lines.append(json.dumps(item, ensure_ascii=False))
    Path(output_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
