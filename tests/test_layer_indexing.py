from persona_steering.layer_indexing import (
    assert_valid_vector_layer,
    hook_layer_idx_to_vector_index,
    vector_index_to_hook_layer_idx,
    verify_correspondence,
)
import pytest


def test_vector_to_hook_mapping():
    assert vector_index_to_hook_layer_idx(1) == 0
    assert vector_index_to_hook_layer_idx(20) == 19
    assert hook_layer_idx_to_vector_index(19) == 20
    assert verify_correspondence(14, 13)


def test_rejects_embedding_index():
    with pytest.raises(ValueError):
        vector_index_to_hook_layer_idx(0)
    with pytest.raises(ValueError):
        assert_valid_vector_layer(0, 28)
    with pytest.raises(ValueError):
        assert_valid_vector_layer(29, 28)
