from pathlib import Path

from persona_steering.config import load_config
from persona_steering.datasets import assert_disjoint_question_sets, build_dataset_split
from persona_steering.judge import DEFAULT_JUDGE_MODEL, judge_settings_from_config
from persona_steering.stats import paired_by_question, paired_ttest
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _check_research_config(path: Path, *, min_pairs: int, min_eval: int):
    cfg = load_config(path)
    assert cfg.model_name.endswith("0.5B-Instruct")
    assert cfg.output_dir.as_posix().startswith("results/cpu_research")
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
    pairs = (
        len(split.extract_questions)
        * len(split.instructions)
        * int(cfg.get("generation", "n_rollouts_extract"))
    )
    assert pairs >= min_pairs
    assert len(split.eval_questions) >= min_eval
    assert cfg.get("steering", "coef_candidates") == [0.0, 0.5, 1.0, 2.0]
    assert len(cfg.get("steering", "random_seeds")) >= 3
    assert "default_chat" in cfg.get("prompt_formats")
    settings = judge_settings_from_config(cfg.get("judge"))
    assert settings["model"] == DEFAULT_JUDGE_MODEL
    assert settings["require_parameters"] is True


def test_cpu_research_config():
    _check_research_config(ROOT / "configs/cpu_research.yaml", min_pairs=10, min_eval=10)


def test_cpu_research_fast_config():
    _check_research_config(
        ROOT / "configs/cpu_research_fast.yaml", min_pairs=10, min_eval=10
    )


def test_paired_stats_helpers():
    a = [1.0, 2.0, 3.0]
    b = [1.5, 2.5, 3.5]
    res = paired_ttest(a, b)
    assert res["n_pairs"] == 3
    assert res["mean_diff"] is not None
    df_a = pd.DataFrame({"question": ["q1", "q2"], "trait": [1.0, 2.0]})
    df_b = pd.DataFrame({"question": ["q1", "q2"], "trait": [2.0, 3.0]})
    paired = paired_by_question(df_a, df_b)
    assert paired["n_pairs"] == 2
