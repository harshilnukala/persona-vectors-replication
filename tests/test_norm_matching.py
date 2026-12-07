import torch

from persona_steering.steer import match_l2_norm, random_norm_matched_vector


def test_match_l2_norm():
    ref = torch.tensor([3.0, 4.0])  # norm 5
    src = torch.tensor([1.0, 0.0, 0.0])[:2]  # use 2-d
    src = torch.tensor([1.0, 0.0])
    out = match_l2_norm(src, ref)
    assert torch.allclose(out.norm(), ref.norm(), atol=1e-5)


def test_random_norm_matched_seeded():
    ref = torch.randn(32)
    a = random_norm_matched_vector(ref, seed=123)
    b = random_norm_matched_vector(ref, seed=123)
    c = random_norm_matched_vector(ref, seed=124)
    assert torch.allclose(a, b)
    assert not torch.allclose(a, c)
    assert torch.allclose(a.norm(), ref.norm(), atol=1e-4)
