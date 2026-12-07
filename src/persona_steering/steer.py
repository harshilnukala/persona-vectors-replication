"""Activation steering wrappers with explicit layer-index verification."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence, Union

import torch

from .layer_indexing import (
    assert_valid_vector_layer,
    vector_index_to_hook_layer_idx,
    verify_correspondence,
)

_THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party" / "persona_vectors"
if str(_THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(_THIRD_PARTY))

from activation_steer import ActivationSteerer  # noqa: E402  # type: ignore


def make_steerer(
    model: torch.nn.Module,
    steering_vector: Union[torch.Tensor, Sequence[float]],
    *,
    vector_index: int,
    coeff: float,
    positions: str = "response",
    num_hidden_layers: int | None = None,
    debug: bool = False,
) -> ActivationSteerer:
    """Create an ActivationSteerer hooked at the block matching `vector_index`.

    `vector_index` is the index into the [n_layers+1, hidden] persona-vector tensor
    produced by extraction (`hidden_states[vector_index]`).
    """
    if num_hidden_layers is None:
        num_hidden_layers = int(model.config.num_hidden_layers)
    assert_valid_vector_layer(vector_index, num_hidden_layers)
    hook_idx = vector_index_to_hook_layer_idx(vector_index)
    if not verify_correspondence(vector_index, hook_idx):
        raise RuntimeError("Internal layer correspondence check failed")
    return ActivationSteerer(
        model,
        steering_vector,
        coeff=coeff,
        layer_idx=hook_idx,
        positions=positions,
        debug=debug,
    )


def l2_normalize(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return v / (v.norm(p=2) + eps)


def match_l2_norm(source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Return `source` rescaled so ||source||_2 == ||reference||_2."""
    if source.ndim != 1 or reference.ndim != 1:
        raise ValueError("match_l2_norm expects 1-D tensors")
    ref_norm = reference.norm(p=2)
    src_norm = source.norm(p=2)
    if float(src_norm) < 1e-12:
        raise ValueError("Cannot norm-match a near-zero source vector")
    return source * (ref_norm / src_norm)


def random_norm_matched_vector(
    reference: torch.Tensor,
    *,
    seed: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    raw = torch.randn(reference.numel(), generator=g, dtype=torch.float32)
    matched = match_l2_norm(raw, reference.detach().float().cpu())
    return matched.to(device=device or reference.device, dtype=dtype or reference.dtype)
