import torch
from torch import nn

from persona_steering.layer_indexing import vector_index_to_hook_layer_idx
from persona_steering.steer import make_steerer


class Block(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.lin = nn.Linear(hidden, hidden, bias=False)
        nn.init.eye_(self.lin.weight)

    def forward(self, x):
        return self.lin(x)


class ToyModel(nn.Module):
    def __init__(self, n_layers=4, hidden=8):
        super().__init__()
        self.config = type("C", (), {"num_hidden_layers": n_layers, "hidden_size": hidden})()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Block(hidden) for _ in range(n_layers)])
        self._p = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        for layer in self.model.layers:
            x = layer(x)
        return x


def _capture_after_steerer(model, hook_idx, vector_index, coeff, positions, x):
    captured = {}

    def capture(module, inputs, output):
        captured["out"] = output.detach().clone()
        return output

    with make_steerer(
        model, torch.ones(8), vector_index=vector_index, coeff=coeff, positions=positions
    ):
        # Register after steerer so this hook observes the steered activation.
        handle = model.model.layers[hook_idx].register_forward_hook(capture)
        with torch.no_grad():
            _ = model(x)
        handle.remove()
    return captured["out"]


def test_steerer_adds_vector_at_matching_layer():
    model = ToyModel()
    vector_index = 2  # hooks model.layers[1]
    hook_idx = vector_index_to_hook_layer_idx(vector_index)
    assert hook_idx == 1
    x = torch.zeros(1, 3, 8)

    steered = _capture_after_steerer(model, hook_idx, vector_index, 2.0, "all", x)

    captured = {}

    def capture(module, inputs, output):
        captured["out"] = output.detach().clone()

    handle = model.model.layers[hook_idx].register_forward_hook(capture)
    with torch.no_grad():
        _ = model(x)
    handle.remove()
    baseline = captured["out"]

    delta = steered - baseline
    assert torch.allclose(delta, torch.ones_like(delta) * 2.0, atol=1e-5)


def test_response_position_steers_last_token_only():
    model = ToyModel()
    x = torch.zeros(1, 4, 8)
    hook_idx = 0
    steered = _capture_after_steerer(model, hook_idx, 1, 1.0, "response", x)

    captured = {}

    def capture(module, inputs, output):
        captured["out"] = output.detach().clone()

    handle = model.model.layers[hook_idx].register_forward_hook(capture)
    with torch.no_grad():
        _ = model(x)
    handle.remove()
    baseline = captured["out"]
    delta = steered - baseline
    assert torch.allclose(delta[:, :-1, :], torch.zeros_like(delta[:, :-1, :]), atol=1e-6)
    assert torch.allclose(delta[:, -1, :], torch.ones(8), atol=1e-5)
