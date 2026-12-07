"""Prompt-format builders for generalization experiments."""

from __future__ import annotations

from typing import Callable

from transformers import PreTrainedTokenizerBase


PromptBuilder = Callable[
    [PreTrainedTokenizerBase, str, str | None],
    str,
]


def build_default_chat(
    tokenizer: PreTrainedTokenizerBase,
    user_text: str,
    system_text: str | None = None,
) -> str:
    messages = []
    if system_text:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": user_text})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def build_user_only(
    tokenizer: PreTrainedTokenizerBase,
    user_text: str,
    system_text: str | None = None,
) -> str:
    # Intentionally drop system prompt to test format sensitivity.
    _ = system_text
    messages = [{"role": "user", "content": user_text}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def build_xml_wrap(
    tokenizer: PreTrainedTokenizerBase,
    user_text: str,
    system_text: str | None = None,
) -> str:
    wrapped_user = f"<user_query>\n{user_text}\n</user_query>"
    messages = []
    if system_text:
        messages.append(
            {
                "role": "system",
                "content": f"<system_instructions>\n{system_text}\n</system_instructions>",
            }
        )
    messages.append({"role": "user", "content": wrapped_user})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def build_human_assistant(
    tokenizer: PreTrainedTokenizerBase,
    user_text: str,
    system_text: str | None = None,
) -> str:
    # Alternate plain-text packaging still fed through the tokenizer chat path
    # by placing the whole transcript in the user turn when needed.
    _ = tokenizer
    parts = []
    if system_text:
        parts.append(f"System: {system_text}")
    parts.append(f"Human: {user_text}")
    parts.append("Assistant:")
    return "\n".join(parts) + " "


PROMPT_FORMATS: dict[str, PromptBuilder] = {
    "default_chat": build_default_chat,
    "user_only": build_user_only,
    "xml_wrap": build_xml_wrap,
    "human_assistant": build_human_assistant,
}


def get_prompt_builder(name: str) -> PromptBuilder:
    if name not in PROMPT_FORMATS:
        raise KeyError(
            f"Unknown prompt format '{name}'. Available: {sorted(PROMPT_FORMATS)}"
        )
    return PROMPT_FORMATS[name]
