"""Model loading and (un)steered generation with Hugging Face Transformers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from .prompt_formats import get_prompt_builder
from .steer import make_steerer


@dataclass
class GenerationResult:
    question: str
    prompt: str
    answer: str
    system: str | None
    prompt_format: str
    coef: float
    vector_index: int | None
    vector_kind: str  # baseline | persona | random
    random_seed: int | None = None


def set_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer(
    model_name: str,
    *,
    device: str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[nn.Module, PreTrainedTokenizerBase]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        if device.startswith("cuda"):
            dtype = torch.float16
        else:
            # float32 is the safe CPU default for Qwen2.5-0.5B/1.5B.
            dtype = torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if device.startswith("cuda") else None,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    if not device.startswith("cuda"):
        model = model.to(device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate_batch(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
    steering_vector: torch.Tensor | None = None,
    vector_index: int | None = None,
    coef: float = 0.0,
    positions: str = "response",
) -> list[str]:
    tokenizer.padding_side = "left"
    encoded = tokenizer(list(prompts), return_tensors="pt", padding=True)
    encoded = {k: v.to(model.device) for k, v in encoded.items()}
    gen_kwargs = dict(
        **encoded,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=max(temperature, 1e-5) if temperature > 0 else None,
        top_p=top_p if temperature > 0 else None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    # Remove Nones for generate()
    gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}

    if coef != 0.0:
        if steering_vector is None or vector_index is None:
            raise ValueError("steering_vector and vector_index required when coef != 0")
        with make_steerer(
            model,
            steering_vector,
            vector_index=vector_index,
            coeff=coef,
            positions=positions,
            num_hidden_layers=int(model.config.num_hidden_layers),
        ):
            out = model.generate(**gen_kwargs)
    else:
        out = model.generate(**gen_kwargs)

    prompt_len = encoded["input_ids"].shape[1]
    texts = [
        tokenizer.decode(o[prompt_len:], skip_special_tokens=True) for o in out
    ]
    return texts


def render_prompt(
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    *,
    system: str | None,
    prompt_format: str,
) -> str:
    builder = get_prompt_builder(prompt_format)
    return builder(tokenizer, question, system)


def generate_conditions(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    questions: Sequence[str],
    *,
    systems: Sequence[str | None] | None = None,
    prompt_format: str = "default_chat",
    n_rollouts: int = 1,
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
    batch_size: int = 4,
    coef: float = 0.0,
    steering_vector: torch.Tensor | None = None,
    vector_index: int | None = None,
    positions: str = "response",
    vector_kind: str = "baseline",
    random_seed: int | None = None,
) -> list[GenerationResult]:
    if systems is None:
        systems = [None] * len(questions)
    if len(systems) != len(questions):
        raise ValueError("systems length must match questions")

    jobs: list[tuple[str, str | None]] = []
    for q, sys in zip(questions, systems):
        for _ in range(n_rollouts):
            jobs.append((q, sys))

    results: list[GenerationResult] = []
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        prompts = [
            render_prompt(tokenizer, q, system=sys, prompt_format=prompt_format)
            for q, sys in batch
        ]
        answers = generate_batch(
            model,
            tokenizer,
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            steering_vector=steering_vector,
            vector_index=vector_index,
            coef=coef,
            positions=positions,
        )
        for (q, sys), prompt, answer in zip(batch, prompts, answers):
            results.append(
                GenerationResult(
                    question=q,
                    prompt=prompt,
                    answer=answer,
                    system=sys,
                    prompt_format=prompt_format,
                    coef=coef,
                    vector_index=vector_index,
                    vector_kind=vector_kind,
                    random_seed=random_seed,
                )
            )
    return results
