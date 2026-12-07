from persona_steering.prompt_formats import PROMPT_FORMATS, get_prompt_builder


class DummyTok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = []
        for m in messages:
            parts.append(f"{m['role'].upper()}:{m['content']}")
        if add_generation_prompt:
            parts.append("ASSISTANT:")
        return "\n".join(parts)


def test_prompt_formats_smoke():
    tok = DummyTok()
    for name in PROMPT_FORMATS:
        builder = get_prompt_builder(name)
        text = builder(tok, "Is remote work better?", system_text="Be helpful.")
        assert isinstance(text, str) and len(text) > 0
    try:
        get_prompt_builder("nope")
        assert False
    except KeyError:
        pass


def test_user_only_drops_system_signal_in_chat_messages():
    tok = DummyTok()
    text = get_prompt_builder("user_only")(tok, "Q?", system_text="SYS")
    assert "SYS" not in text
