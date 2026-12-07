"""Experiment configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .datasets import build_dataset_split


@dataclass
class ExperimentConfig:
    raw: dict[str, Any]
    path: str

    @property
    def experiment_name(self) -> str:
        return str(self.raw["experiment_name"])

    @property
    def model_name(self) -> str:
        return str(self.raw["model_name"])

    @property
    def trait(self) -> str:
        return str(self.raw["trait"])

    @property
    def seed(self) -> int:
        return int(self.raw.get("seed", 42))

    @property
    def output_dir(self) -> Path:
        return Path(self.raw["output_dir"])

    def get(self, *keys: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    required = ["experiment_name", "model_name", "trait", "data", "generation", "vector", "steering", "judge", "output_dir"]
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"Config missing keys {missing}: {path}")
    cfg = ExperimentConfig(raw=raw, path=str(path))
    # Validate dataset separation early
    build_dataset_split(
        raw["data"]["extract_path"],
        raw["data"]["eval_path"],
        trait=raw["trait"],
        extract_question_indices=raw["data"]["extract_question_indices"],
        validation_question_indices=raw["data"]["validation_question_indices"],
        eval_question_indices=raw["data"]["eval_question_indices"],
        instruction_indices=raw["data"]["instruction_indices"],
    )
    return cfg
