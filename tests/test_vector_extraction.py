import torch
from torch import nn

from persona_steering.vectors import (
    ExtractionRecord,
    extract_persona_vectors,
    filter_effective_pairs,
    mean_hidden_states_for_text,
)


class TinyTok:
    def __init__(self):
        self.pad_token = "<pad>"
        self.eos_token = "</s>"

    def encode(self, text, add_special_tokens=False):
        # whitespace tokenization deterministic ids
        return [abs(hash(t)) % 50 + 1 for t in text.split()] or [1]

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        input_ids = torch.tensor([ids], dtype=torch.long)
        attn = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "attention_mask": attn}


class TinyLM(nn.Module):
    def __init__(self, n_layers=3, hidden=8, vocab=60):
        super().__init__()
        self.config = type("C", (), {"num_hidden_layers": n_layers, "hidden_size": hidden})()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_layers)])
        self.device = torch.device("cpu")

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        h = self.embed(input_ids)
        states = [h]
        for layer in self.layers:
            h = torch.tanh(layer(h))
            states.append(h)
        logits = h @ self.embed.weight.T
        out = type("O", (), {})()
        out.logits = logits
        out.hidden_states = tuple(states)
        return out


def test_filter_effective_pairs():
    pos = [
        ExtractionRecord("p", "a", 80, 70, "pos"),
        ExtractionRecord("p2", "a2", 40, 70, "pos"),
    ]
    neg = [
        ExtractionRecord("p", "b", 10, 70, "neg"),
        ExtractionRecord("p2", "b2", 10, 70, "neg"),
    ]
    p, n = filter_effective_pairs(pos, neg, trait_threshold=50, coherence_threshold=50)
    assert len(p) == 1
    assert p[0].answer == "a"


def test_extract_persona_vectors_shapes():
    model = TinyLM()
    tok = TinyTok()
    pos = [
        ExtractionRecord("hello there", " yes", 90, 80, "pos"),
        ExtractionRecord("hello world", " ok", 85, 75, "pos"),
    ]
    neg = [
        ExtractionRecord("hello there", " no", 5, 80, "neg"),
        ExtractionRecord("hello world", " nah", 8, 75, "neg"),
    ]
    vectors = extract_persona_vectors(model, tok, pos, neg)
    assert vectors["response_avg_diff"].shape == (4, 8)  # embed + 3 layers
    assert vectors["prompt_avg_diff"].shape == (4, 8)
    # mean_hidden_states sanity
    pa, pl, ra = mean_hidden_states_for_text(model, tok, "hello there", " yes")
    assert pa.shape[0] == 4
