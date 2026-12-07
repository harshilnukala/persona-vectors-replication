#!/usr/bin/env python3
"""Standalone OpenRouter judge compatibility check (cheap, one call).

Uses the same judge settings as experiment configs when --config is provided.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_steering.judge import (  # noqa: E402
    DEFAULT_JUDGE_MODEL,
    JudgeBudget,
    OpenRouterJudge,
    RECOMMENDED_JUDGE_MODELS,
    judge_settings_from_config,
)
from persona_steering.secrets_util import load_api_key  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=None,
        help="Optional experiment YAML; judge settings are read from it when set.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override judge model (defaults to config or openai/gpt-4o-mini).",
    )
    args = parser.parse_args()

    judge_cfg: dict = {}
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        judge_cfg = dict(raw.get("judge") or {})
        budget_cfg = dict(raw.get("budget") or {})
    else:
        budget_cfg = {}

    settings = judge_settings_from_config(judge_cfg)
    if args.model:
        settings["model"] = args.model

    if not load_api_key():
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "Set OPENROUTER_API_KEY before running verify_judge.",
                    "recommended_models": list(RECOMMENDED_JUDGE_MODELS),
                },
                indent=2,
            )
        )
        sys.exit(2)

    judge = OpenRouterJudge(
        model=str(settings["model"]),
        fallback_models=list(settings["fallback_models"]),
        provider_order=list(settings["provider_order"]),
        require_parameters=bool(settings["require_parameters"]),
        require_logprobs=bool(settings["require_logprobs"]),
        max_retries=int(settings["max_retries"]),
        timeout_s=float(settings["timeout_s"]),
        budget=JudgeBudget(
            max_calls=5,
            max_estimated_usd=0.05,
            price_in_per_mtok=float(settings["price_in_per_mtok"]),
            price_out_per_mtok=float(settings["price_out_per_mtok"]),
            estimated_tokens_in_per_call=int(settings["estimated_tokens_in_per_call"]),
            estimated_tokens_out_per_call=int(settings["estimated_tokens_out_per_call"]),
        ),
    )
    try:
        info = judge.verify_compatibility()
    except Exception as e:  # noqa: BLE001
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": str(e),
                    "requested_model": settings["model"],
                    "default_model": DEFAULT_JUDGE_MODEL,
                    "require_parameters": settings["require_parameters"],
                    "recommended_models": list(RECOMMENDED_JUDGE_MODELS),
                    "budget_cap_usd": budget_cfg.get("max_estimated_judge_usd"),
                },
                indent=2,
                default=str,
            )
        )
        sys.exit(1)
    print(json.dumps(info, indent=2, default=str))


if __name__ == "__main__":
    main()
