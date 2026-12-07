from persona_steering.secrets_util import load_api_key, redact_secrets, sanitize_secret


def test_sanitize_strips_whitespace_and_bom():
    assert sanitize_secret("  abc  \n") == "abc"
    assert sanitize_secret("\ufeff" + "key") == "key"
    assert sanitize_secret("   ") is None


def test_redact_secrets_masks_key_material():
    secret = "sk-abcdefghijklmnopqrstuvwxyz"
    text = f"auth failed for {secret} in request"
    out = redact_secrets(text, extra_secrets=[secret])
    assert secret not in out
    assert "[REDACTED]" in out


def test_load_api_key_strips_env(monkeypatch):
    import os

    monkeypatch.setenv("OPENROUTER_API_KEY", "  sk-testkey1234567890  \n")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    key = load_api_key()
    assert key == "sk-testkey1234567890"
    assert os.environ["OPENROUTER_API_KEY"] == "sk-testkey1234567890"
