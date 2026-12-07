#!/usr/bin/env python3
"""Standalone OpenRouter judge compatibility check (cheap, one call)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_steering.judge import JudgeBudget, OpenRouterJudge  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="openai/gpt-4.1-mini")
    args = parser.parse_args()
    if not (os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")):
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "Set OPENROUTER_API_KEY before running verify_judge.",
                },
                indent=2,
            )
        )
        sys.exit(2)
    judge = OpenRouterJudge(
        model=args.model,
        budget=JudgeBudget(max_calls=5, max_estimated_usd=0.05),
    )
    info = judge.verify_compatibility()
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
