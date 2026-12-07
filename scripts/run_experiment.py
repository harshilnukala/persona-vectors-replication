#!/usr/bin/env python3
"""CLI entrypoint for smoke/full persona-vector experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persona_steering.config import load_config  # noqa: E402
from persona_steering.pipeline import ExperimentRunner  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML config (configs/smoke.yaml or configs/full.yaml)",
    )
    parser.add_argument(
        "--stage",
        default="all",
        choices=[
            "all",
            "verify_judge",
            "extract",
            "vectors",
            "select_layer",
            "select_coef",
            "main_eval",
            "ext1",
            "ext2",
            "plots",
        ],
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    runner = ExperimentRunner(cfg)

    dispatch = {
        "verify_judge": runner.verify_judge,
        "extract": lambda: runner.run_extract_responses().shape,
        "vectors": runner.build_vectors,
        "select_layer": runner.select_layer_on_validation,
        "select_coef": runner.select_coef_on_validation,
        "main_eval": lambda: runner.run_main_eval().to_dict(orient="records"),
        "ext1": lambda: runner.run_extension_prompt_formats().to_dict(orient="records"),
        "ext2": lambda: runner.run_extension_random_baseline().to_dict(orient="records"),
        "plots": runner.make_plots,
        "all": runner.run_all,
    }
    result = dispatch[args.stage]()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
