# Methodological deviations from Chen et al. (2025)

This document records intentional deviations from the original Persona Vectors
paper / official repository. It does **not** contain experimental results.

## Judge model (OpenRouter)

**Paper / official code:** `gpt-4.1-mini` with OpenAI-style numeric logprob
aggregation over scores 0–100.

**This repository (default):** `openai/gpt-4o-mini` via OpenRouter, with
`provider.require_parameters=true` so requests are only routed to endpoints that
advertise support for the requested parameters (including `logprobs` /
`top_logprobs`).

**Why:** As of 2026-12, OpenRouter’s published endpoints for
`openai/gpt-4.1-mini` and `openai/gpt-4.1-nano` **do not advertise `logprobs`**.
Under default routing those providers can ignore `logprobs` and return empty
logprob payloads (the failure observed in Colab). With `require_parameters=true`,
those models have no eligible endpoints. `openai/gpt-4o-mini` endpoints on both
OpenAI and Azure advertise `logprobs` and `top_logprobs`, and are cheaper
(~$0.15 / $0.60 per 1M tokens) than GPT-4.1 Mini.

**Scientific impact:** The scoring *procedure* (0–100 trait rubric + coherence
rubric + logprob-weighted numeric aggregation) remains aligned with the official
implementation. Absolute score calibration may differ from GPT-4.1 Mini; keep the
judge model fixed across all conditions within a run and report the model id in
metadata.

## CPU-only configurations

| Config | Purpose | Approx. extract pairs | Eval Qs |
|---|---|---|---|
| `configs/cpu_smoke.yaml` | Pipeline sanity check | 1 | 1 |
| `configs/cpu_research_fast.yaml` | Overnight-friendly research | ≤10 | 10 |
| `configs/cpu_research.yaml` | Primary CPU research scale | ≤20 | 15 |

All use:

- Subject model: `Qwen/Qwen2.5-0.5B-Instruct` (paper: 7B/8B; GPU smoke: 1.5B)
- Separate extract / validation / final-eval question sets
- Coefficient grid including unsteered baseline
- Coherence alongside sycophancy, with SEM + bootstrap CIs
- Paired-by-question tests where conditions share prompts

**Scientific impact:** Even `cpu_research.yaml` is a **reduced-scale** setting, not a
faithful match to Chen et al.’s 7B/8B experiments. Treat null/weak effects as
scale-limited unless replicated on GPU with `smoke`/`full`. Prefer GPU when available.

## Unchanged relative to the paper’s core method

- Contrastive pos/neg system prompts from official sycophantic trait artifacts
- Separate extraction / validation / final-evaluation question sets
- Response-token mean-difference persona vectors
- Inference-time residual-stream steering via forward hooks
- Layer / coefficient selection on validation only
