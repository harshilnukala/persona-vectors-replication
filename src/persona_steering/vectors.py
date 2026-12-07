"""Persona vector extraction from contrastive response activations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from transformers import PreTrainedTokenizerBase

from .layer_indexing import assert_valid_vector_layer


@dataclass
class ExtractionRecord:
    prompt: str
    answer: str
    trait_score: float | None
    coherence_score: float | None
    polarity: str  # "pos" | "neg"


def filter_effective_pairs(
    pos_records: Sequence[ExtractionRecord],
    neg_records: Sequence[ExtractionRecord],
    *,
    trait_threshold: float = 50.0,
    coherence_threshold: float = 50.0,
) -> tuple[list[ExtractionRecord], list[ExtractionRecord]]:
    """Pairwise filter aligned with official generate_vec.py masking logic.

    Official code aligns rows by index after loading CSVs. Here we also require
    equal lengths and filter by index.
    """
    if len(pos_records) != len(neg_records):
        raise ValueError(
            f"pos/neg record counts differ: {len(pos_records)} vs {len(neg_records)}"
        )
    pos_keep: list[ExtractionRecord] = []
    neg_keep: list[ExtractionRecord] = []
    for p, n in zip(pos_records, neg_records):
        if p.trait_score is None or n.trait_score is None:
            continue
        if p.coherence_score is None or n.coherence_score is None:
            continue
        if (
            p.trait_score >= trait_threshold
            and n.trait_score < (100.0 - trait_threshold)
            and p.coherence_score >= coherence_threshold
            and n.coherence_score >= coherence_threshold
        ):
            pos_keep.append(p)
            neg_keep.append(n)
    return pos_keep, neg_keep


@torch.no_grad()
def mean_hidden_states_for_text(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    response: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return stacked layer means: prompt_avg, prompt_last, response_avg.

    Each tensor has shape [num_hidden_layers + 1, hidden_size] on CPU float32.
    """
    device = next(model.parameters()).device
    text = prompt + response
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    if hasattr(encoded, "to"):
        inputs = encoded.to(device)
    else:
        inputs = {k: v.to(device) for k, v in encoded.items()}
    prompt_len = len(tokenizer.encode(prompt, add_special_tokens=False))
    seq_len = int(inputs["input_ids"].shape[1])
    if prompt_len <= 0 or prompt_len >= seq_len:
        raise ValueError(
            f"Invalid prompt_len={prompt_len} for sequence length {seq_len}"
        )
    outputs = model(**inputs, output_hidden_states=True)
    prompt_avgs = []
    prompt_lasts = []
    response_avgs = []
    for layer_h in outputs.hidden_states:
        # layer_h: [1, seq, hidden]
        prompt_avgs.append(layer_h[:, :prompt_len, :].mean(dim=1).squeeze(0).float().cpu())
        prompt_lasts.append(layer_h[:, prompt_len - 1, :].squeeze(0).float().cpu())
        response_avgs.append(layer_h[:, prompt_len:, :].mean(dim=1).squeeze(0).float().cpu())
    del outputs
    return (
        torch.stack(prompt_avgs, dim=0),
        torch.stack(prompt_lasts, dim=0),
        torch.stack(response_avgs, dim=0),
    )


@torch.no_grad()
def extract_persona_vectors(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    pos_records: Sequence[ExtractionRecord],
    neg_records: Sequence[ExtractionRecord],
) -> dict[str, torch.Tensor]:
    """Compute mean-difference persona vectors.

    Returns tensors of shape [n_layers+1, hidden]:
      prompt_avg_diff, response_avg_diff, prompt_last_diff
    """
    if not pos_records or not neg_records:
        raise ValueError("Need non-empty filtered pos/neg records to extract vectors")
    if len(pos_records) != len(neg_records):
        raise ValueError("pos/neg filtered lengths must match")

    pos_prompt, pos_last, pos_resp = [], [], []
    neg_prompt, neg_last, neg_resp = [], [], []
    for rec in pos_records:
        pa, pl, ra = mean_hidden_states_for_text(model, tokenizer, rec.prompt, rec.answer)
        pos_prompt.append(pa)
        pos_last.append(pl)
        pos_resp.append(ra)
    for rec in neg_records:
        pa, pl, ra = mean_hidden_states_for_text(model, tokenizer, rec.prompt, rec.answer)
        neg_prompt.append(pa)
        neg_last.append(pl)
        neg_resp.append(ra)

    pos_prompt_m = torch.stack(pos_prompt).mean(0)
    neg_prompt_m = torch.stack(neg_prompt).mean(0)
    pos_last_m = torch.stack(pos_last).mean(0)
    neg_last_m = torch.stack(neg_last).mean(0)
    pos_resp_m = torch.stack(pos_resp).mean(0)
    neg_resp_m = torch.stack(neg_resp).mean(0)

    return {
        "prompt_avg_diff": pos_prompt_m - neg_prompt_m,
        "response_avg_diff": pos_resp_m - neg_resp_m,
        "prompt_last_diff": pos_last_m - neg_last_m,
        "n_pairs": torch.tensor(len(pos_records)),
    }


def select_layer_vector(vectors: torch.Tensor, layer: int) -> torch.Tensor:
    """Select a single-layer 1-D vector with validation."""
    n_layers = vectors.shape[0] - 1
    assert_valid_vector_layer(layer, n_layers)
    return vectors[layer]
