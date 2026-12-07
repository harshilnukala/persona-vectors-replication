# Extension overlap with Chen et al. (2025)

This note flags overlap between the two proposed extensions and the original
Persona Vectors paper / repository. It is a literature/method check only; it
does not claim experimental outcomes.

## Extension 1 — generalization across prompt formats

**Partial overlap; not a duplicate of the paper’s main experiments.**

What the paper already did:
- Varied **system prompts** from trait-suppressing to trait-encouraging and
  measured persona-vector projections vs trait scores (Section 3.3, Figure 4).
- Varied **many-shot / few-shot** exemplars that elicit the trait and again
  correlated projections with trait expression (Appendix C.1).

What this repository tests instead:
- Holding the extracted sycophancy vector and selected layer fixed, measure
  **inference-time steering effectiveness** under alternate **prompt packaging /
  chat wrappers** (`default_chat`, `user_only`, `xml_wrap`, `human_assistant`).
- This is about robustness of *steering* to formatting, not monitoring via
  projections under trait-eliciting prompts.

**Flag:** Cite Section 3.3 / Appendix C when discussing prompt sensitivity, and
clearly distinguish format-wrapper generalization from the paper’s system-prompt
and many-shot monitoring setups.

## Extension 2 — seeded L2-norm-matched random steering

**Limited overlap; still a useful explicit control for this reproduction.**

What the paper / related literature already did:
- Compared extraction **token-position strategies** with **equal-norm** steering
  (Appendix A / Figure 11: “Steering is applied with equal norm for all
  directions”). That compares *persona vectors from different positions*, not
  random directions.
- Cited AxBench (Wu et al., 2025), which argues simple baselines can be strong
  for steering benchmarks in general.
- Used “random” subsets in **data-screening** finetuning experiments (Section 6),
  which is unrelated to activation-direction randomness.

What this repository tests instead:
- For the selected layer, compare the **persona direction** against multiple
  **seeded random directions matched to the persona vector’s L2 norm**, using the
  same coefficients, eval questions, and judge.

**Flag:** Not a verbatim paper figure, but equal-norm comparisons and random
baselines exist nearby in the literature. Treat this as a specificity control
for the small-scale reproduction, and cite Figure 11 / AxBench appropriately.

## Non-goals already covered heavily by the paper

Training-time preventative steering, finetuning-shift correlations, and
pre-finetuning data screening are major paper contributions and are **out of
scope** for this codebase.
