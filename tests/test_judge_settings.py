from pathlib import Path

import yaml

from persona_steering.judge import (
    DEFAULT_JUDGE_MODEL,
    OpenRouterJudge,
    judge_settings_from_config,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_judge(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(raw["judge"])


def test_configs_share_compatible_judge_defaults():
    configs = [
        ROOT / "configs/smoke.yaml",
        ROOT / "configs/full.yaml",
        ROOT / "configs/cpu_smoke.yaml",
        ROOT / "configs/cpu_research.yaml",
        ROOT / "configs/cpu_research_fast.yaml",
    ]
    for path in configs:
        settings = judge_settings_from_config(_load_judge(path))
        assert settings["model"] == DEFAULT_JUDGE_MODEL
        assert settings["require_parameters"] is True
        assert settings["require_logprobs"] is True
        assert "openai" in settings["provider_order"]
        assert settings["fallback_models"]


def test_provider_extra_body_require_parameters(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-testkey1234567890")
    judge = OpenRouterJudge(model=DEFAULT_JUDGE_MODEL)
    body = judge._provider_extra_body()
    assert body["provider"]["require_parameters"] is True
    assert body["provider"]["order"][0] == "openai"


def test_safe_exc_redacts_api_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-testkey1234567890")
    judge = OpenRouterJudge(model=DEFAULT_JUDGE_MODEL)
    msg = judge._safe_exc(RuntimeError("boom sk-testkey1234567890 boom"))
    assert "sk-testkey1234567890" not in msg
    assert "[REDACTED]" in msg


def test_judge_defaults_yaml_matches_package_default():
    defaults = yaml.safe_load((ROOT / "configs/judge_defaults.yaml").read_text())
    assert defaults["model"] == DEFAULT_JUDGE_MODEL
    assert defaults["require_parameters"] is True
