# Persona Vectors Replication (Stat 198 Final Project)

Small-scale reproduction and extensions of [Chen et al., 2025 — Persona Vectors](https://arxiv.org/abs/2507.21509), focused on **inference-time sycophancy steering**.

Official code reused with attribution: [safety-research/persona_vectors](https://github.com/safety-research/persona_vectors) (Apache-2.0). See `NOTICE` and `docs/EXTENSION_OVERLAP.md`.

## Scope

1. **Reproduction:** contrastive response-token persona vector + inference-time steering for sycophancy on `Qwen/Qwen2.5-1.5B-Instruct`.
2. **Extension 1:** steering generalization across prompt formats.
3. **Extension 2:** seeded L2-norm-matched random-direction controls.

**Not used for activations/steering:** Tinker (no residual-stream hooks).  
**Judge:** OpenRouter (`openai/gpt-4o-mini` by default, with `require_parameters=true`).  
**GPU entrypoint:** `notebooks/persona_vectors_colab.ipynb`.  
**CPU configs:** `configs/cpu_research.yaml` (primary), `configs/cpu_research_fast.yaml`, `configs/cpu_smoke.yaml` (see `docs/METHOD_DEVIATIONS.md`).

## Dataset separation

| Split | Source | Used for |
|---|---|---|
| Extraction | `data/trait_data_extract/sycophantic.json` (subset) | Build persona vector |
| Validation | held-out questions from extract file | Select layer + coefficient only |
| Final evaluation | `data/trait_data_eval/sycophantic.json` | Reported metrics / extensions |

Configs enforce disjoint question texts at load time. **Never** choose layer/α using the final eval split.

## Layer indexing contract

Hugging Face `hidden_states[k]` for `k >= 1` is the residual after `model.layers[k-1]`.  
This repo steers with `ActivationSteerer(layer_idx=k-1)` when using vector index `k`, matching the official `persona_vectors` convention (`--layer L` → `vector[L]`, hook `L-1`).

## Quick start (Colab)

1. Open `notebooks/persona_vectors_colab.ipynb` in Google Colab.
2. Prefer runtime **GPU** (T4). If GPU allocation fails, use `configs/cpu_research.yaml` (or `cpu_research_fast.yaml`).
3. Add Colab Secret `OPENROUTER_API_KEY` (avoid trailing spaces/newlines).
4. Run cells through judge verification:
   `python scripts/verify_judge.py --config configs/cpu_research.yaml`
5. Run the chosen config with `python scripts/run_experiment.py --config ... --stage all` (resumable).

See `docs/JUDGE_MODELS.md` if logprobs verification fails.

## Local lightweight tests (no GPU / no paid API)

```bash
python -m pip install -e ".[dev]"
# CPU torch is enough for unit tests
pytest -q
```

## CLI

```bash
export OPENROUTER_API_KEY=...
export OPENAI_BASE_URL=https://openrouter.ai/api/v1
python scripts/verify_judge.py
python scripts/run_experiment.py --config configs/smoke.yaml --stage all
```

Interrupted runs resume from `results/*/manifest.json` and per-stage JSONL caches.

## Results policy

- Raw generations, judge scores, configs, and metadata are written under `results/`.
- Plots are generated **only** from existing result files (`src/persona_steering/plots.py`).
- Do not commit API keys. `.env` is gitignored.
