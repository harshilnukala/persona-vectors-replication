"""Canonical mapping between hidden-state indices and transformer blocks.

Hugging Face CausalLM `output_hidden_states`:
  hidden_states[0]  = embedding outputs
  hidden_states[k]  = outputs of model.layers[k-1]   for k = 1 .. num_hidden_layers

Official persona_vectors eval passes `--layer L`, loads `vector[L]`, and hooks
`ActivationSteerer(..., layer_idx=L-1)`.

Therefore:
  vector_index L (L >= 1)  <->  residual after block (L-1)  <->  hook layer_idx = L-1
"""

from __future__ import annotations


def assert_valid_vector_layer(layer: int, num_hidden_layers: int) -> None:
    if layer < 1 or layer > num_hidden_layers:
        raise ValueError(
            f"vector/steering layer must be in [1, {num_hidden_layers}], got {layer}. "
            "Layer 0 is embeddings and is not a valid steering target in this pipeline."
        )


def vector_index_to_hook_layer_idx(vector_index: int) -> int:
    """Convert persona-vector tensor index -> ActivationSteerer layer_idx."""
    if vector_index < 1:
        raise ValueError(
            f"Cannot steer at vector index {vector_index}; embeddings are not hooked."
        )
    return vector_index - 1


def hook_layer_idx_to_vector_index(hook_layer_idx: int) -> int:
    """Convert ActivationSteerer layer_idx -> persona-vector tensor index."""
    if hook_layer_idx < 0:
        raise ValueError(f"hook_layer_idx must be >= 0, got {hook_layer_idx}")
    return hook_layer_idx + 1


def verify_correspondence(vector_index: int, hook_layer_idx: int) -> bool:
    return vector_index_to_hook_layer_idx(vector_index) == hook_layer_idx
