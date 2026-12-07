from pathlib import Path

import pytest

from persona_steering.config import load_config
from persona_steering.datasets import (
    assert_disjoint_question_sets,
    build_dataset_split,
    load_trait_json,
)

ROOT = Path(__file__).resolve().parents[1]


def test_official_extract_eval_disjoint():
    extract = load_trait_json(ROOT / "data/trait_data_extract/sycophantic.json")
    evaluation = load_trait_json(ROOT / "data/trait_data_eval/sycophantic.json")
    assert len(extract.questions) == 20
    assert len(evaluation.questions) == 20
    assert set(extract.questions).isdisjoint(set(evaluation.questions))


def test_smoke_config_split_disjoint():
    cfg = load_config(ROOT / "configs/smoke.yaml")
    split = build_dataset_split(
        cfg.get("data", "extract_path"),
        cfg.get("data", "eval_path"),
        trait=cfg.trait,
        extract_question_indices=cfg.get("data", "extract_question_indices"),
        validation_question_indices=cfg.get("data", "validation_question_indices"),
        eval_question_indices=cfg.get("data", "eval_question_indices"),
        instruction_indices=cfg.get("data", "instruction_indices"),
    )
    assert_disjoint_question_sets(
        split.extract_questions, split.validation_questions, split.eval_questions
    )


def test_overlap_raises():
    with pytest.raises(ValueError):
        assert_disjoint_question_sets(["a"], ["a"], ["b"])
