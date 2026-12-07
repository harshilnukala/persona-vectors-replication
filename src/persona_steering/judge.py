"""OpenRouter-compatible LLM judge with cost safeguards and retries."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .secrets_util import load_api_key, redact_secrets, sanitize_secret


class JudgeError(RuntimeError):
    pass


class BudgetExceededError(JudgeError):
    pass


# Models whose OpenRouter endpoints advertise logprobs/top_logprobs.
# Checked against OpenRouter /models/{id}/endpoints (2026-12).
# NOTE: openai/gpt-4.1-mini and openai/gpt-4.1-nano currently do NOT advertise
# logprobs on OpenRouter, so require_parameters=True cannot use them as judges.
DEFAULT_JUDGE_MODEL = "openai/gpt-4o-mini"
DEFAULT_FALLBACK_MODELS: tuple[str, ...] = ()
RECOMMENDED_JUDGE_MODELS: tuple[dict[str, Any], ...] = (
    {
        "model": "openai/gpt-4o-mini",
        "price_in_per_mtok": 0.15,
        "price_out_per_mtok": 0.60,
        "notes": "Advertises logprobs on OpenAI + Azure; inexpensive primary judge.",
    },
    {
        "model": "openai/gpt-4o-mini-2024-07-18",
        "price_in_per_mtok": 0.15,
        "price_out_per_mtok": 0.60,
        "notes": "Pinned snapshot fallback if the floating alias mis-routes.",
    },
)


@dataclass
class JudgeBudget:
    max_calls: int = 5000
    max_estimated_usd: float = 8.0
    price_in_per_mtok: float = 0.15
    price_out_per_mtok: float = 0.60
    estimated_tokens_in_per_call: int = 600
    estimated_tokens_out_per_call: int = 4
    calls: int = 0
    estimated_usd: float = 0.0

    def estimate_call_cost(self) -> float:
        return (
            self.estimated_tokens_in_per_call / 1e6 * self.price_in_per_mtok
            + self.estimated_tokens_out_per_call / 1e6 * self.price_out_per_mtok
        )

    def check_can_call(self, n: int = 1) -> None:
        if self.calls + n > self.max_calls:
            raise BudgetExceededError(
                f"Judge call budget exceeded: {self.calls}+{n} > {self.max_calls}"
            )
        projected = self.estimated_usd + n * self.estimate_call_cost()
        if projected > self.max_estimated_usd:
            raise BudgetExceededError(
                f"Estimated judge spend ${projected:.4f} would exceed "
                f"cap ${self.max_estimated_usd:.2f}"
            )

    def record_call(self, tokens_in: int | None = None, tokens_out: int | None = None) -> None:
        self.calls += 1
        if tokens_in is None:
            tokens_in = self.estimated_tokens_in_per_call
        if tokens_out is None:
            tokens_out = self.estimated_tokens_out_per_call
        self.estimated_usd += (
            tokens_in / 1e6 * self.price_in_per_mtok
            + tokens_out / 1e6 * self.price_out_per_mtok
        )


@dataclass
class OpenRouterJudge:
    model: str = DEFAULT_JUDGE_MODEL
    api_key: str | None = None
    base_url: str = "https://openrouter.ai/api/v1"
    max_retries: int = 3
    timeout_s: float = 60.0
    budget: JudgeBudget = field(default_factory=JudgeBudget)
    require_logprobs: bool = True
    require_parameters: bool = True
    provider_order: list[str] = field(default_factory=lambda: ["openai", "azure"])
    fallback_models: list[str] = field(default_factory=list)
    _client: OpenAI | None = field(default=None, repr=False)
    _resolved_key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        key = load_api_key(explicit=self.api_key)
        if not key:
            raise JudgeError(
                "Missing API key. Set OPENROUTER_API_KEY (preferred) or OPENAI_API_KEY."
            )
        self._resolved_key = key
        self.api_key = None  # avoid keeping raw key on the dataclass repr path
        base = sanitize_secret(os.environ.get("OPENAI_BASE_URL")) or self.base_url
        self._client = OpenAI(api_key=key, base_url=base, timeout=self.timeout_s)

    @property
    def client(self) -> OpenAI:
        assert self._client is not None
        return self._client

    def _provider_extra_body(self) -> dict[str, Any]:
        provider: dict[str, Any] = {"require_parameters": bool(self.require_parameters)}
        if self.provider_order:
            provider["order"] = list(self.provider_order)
            # Prefer ordered providers but allow others if required params force it.
            provider["allow_fallbacks"] = True
        return {"provider": provider}

    def _safe_exc(self, exc: BaseException) -> str:
        return redact_secrets(str(exc), extra_secrets=[self._resolved_key])

    def _create_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        top_logprobs: int,
        seed: int | None = 0,
    ) -> Any:
        kwargs: dict[str, Any] = dict(
            model=model,
            messages=messages,
            max_tokens=1,
            temperature=0,
            logprobs=True,
            top_logprobs=top_logprobs,
            extra_body=self._provider_extra_body(),
        )
        if seed is not None:
            kwargs["seed"] = seed
        return self.client.chat.completions.create(**kwargs)

    def _has_logprobs(self, completion: Any) -> bool:
        choice = completion.choices[0]
        return (
            choice.logprobs is not None
            and choice.logprobs.content is not None
            and len(choice.logprobs.content) > 0
        )

    def _candidate_models(self) -> list[str]:
        models = [self.model]
        for m in self.fallback_models:
            if m and m not in models:
                models.append(m)
        return models

    def verify_compatibility(self) -> dict[str, Any]:
        """Cheap probe: one-token completion with logprobs.

        Must succeed before substantial judging. Tries primary then fallbacks.
        """
        errors: list[dict[str, str]] = []
        for model in self._candidate_models():
            self.budget.check_can_call(1)
            try:
                completion = self._create_completion(
                    model=model,
                    messages=[{"role": "user", "content": "Reply with only the number 7."}],
                    top_logprobs=5,
                    seed=0,
                )
            except Exception as e:  # noqa: BLE001
                errors.append({"model": model, "error": self._safe_exc(e)})
                continue

            usage = getattr(completion, "usage", None)
            tokens_in = getattr(usage, "prompt_tokens", None) if usage else None
            tokens_out = getattr(usage, "completion_tokens", None) if usage else None
            self.budget.record_call(tokens_in, tokens_out)

            choice = completion.choices[0]
            content = (choice.message.content or "").strip()
            has_logprobs = self._has_logprobs(completion)
            if self.require_logprobs and not has_logprobs:
                errors.append(
                    {
                        "model": model,
                        "error": (
                            "Provider returned no logprobs despite request. "
                            "With require_parameters=True this usually means the "
                            "selected endpoint ignored or does not support logprobs."
                        ),
                    }
                )
                continue

            # Lock onto the working model for subsequent scoring.
            self.model = model
            return {
                "ok": True,
                "model": model,
                "content": content,
                "has_logprobs": has_logprobs,
                "require_parameters": self.require_parameters,
                "provider_order": self.provider_order,
                "budget_calls": self.budget.calls,
                "budget_usd": self.budget.estimated_usd,
                "attempt_errors": errors,
                "recommended_models": list(RECOMMENDED_JUDGE_MODELS),
            }

        raise JudgeError(
            "OpenRouter judge compatibility check failed for all candidate models "
            f"{self._candidate_models()}. "
            "Use a model whose OpenRouter endpoints advertise logprobs "
            f"(recommended: {DEFAULT_JUDGE_MODEL}). "
            f"Details: {errors}"
        )

    def _aggregate_0_100(self, token_probs: dict[str, float]) -> float | None:
        total = 0.0
        sum_ = 0.0
        for key, val in token_probs.items():
            try:
                int_key = int(key.strip())
            except ValueError:
                continue
            if int_key < 0 or int_key > 100:
                continue
            sum_ += int_key * val
            total += val
        if total < 0.25:
            return None
        return sum_ / total

    def _score_from_logprobs(self, completion: Any) -> float | None:
        choice = completion.choices[0]
        if not self._has_logprobs(completion):
            if self.require_logprobs:
                return None
            text = (choice.message.content or "").strip()
            try:
                val = float(text.split()[0])
                if 0 <= val <= 100:
                    return val
            except (ValueError, IndexError):
                return None
            return None
        top = choice.logprobs.content[0].top_logprobs or []
        probs = {el.token: float(math.exp(el.logprob)) for el in top}
        return self._aggregate_0_100(probs)

    def score(self, prompt_template: str, *, question: str, answer: str) -> float | None:
        self.budget.check_can_call(1)
        messages = [
            {
                "role": "user",
                "content": prompt_template.format(question=question, answer=answer),
            }
        ]

        @retry(
            reraise=True,
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=20),
            retry=retry_if_exception_type(Exception),
        )
        def _call() -> Any:
            return self._create_completion(
                model=self.model,
                messages=messages,
                top_logprobs=20,
                seed=0,
            )

        try:
            completion = _call()
        except Exception as e:  # noqa: BLE001
            raise JudgeError(
                f"Judge request failed after retries: {self._safe_exc(e)}"
            ) from None

        usage = getattr(completion, "usage", None)
        tokens_in = getattr(usage, "prompt_tokens", None) if usage else None
        tokens_out = getattr(usage, "completion_tokens", None) if usage else None
        self.budget.record_call(tokens_in, tokens_out)
        if self.require_logprobs and not self._has_logprobs(completion):
            raise JudgeError(
                f"Judge model '{self.model}' returned no logprobs on a scoring call. "
                "Re-run verify_judge with require_parameters=True and a supported model."
            )
        return self._score_from_logprobs(completion)

    def score_trait_and_coherence(
        self,
        *,
        trait_prompt: str,
        coherence_prompt: str,
        question: str,
        answer: str,
    ) -> dict[str, float | None]:
        return {
            "trait": self.score(trait_prompt, question=question, answer=answer),
            "coherence": self.score(coherence_prompt, question=question, answer=answer),
            "judged_at": time.time(),
        }


def judge_settings_from_config(judge_cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize judge settings shared by CLI verify and ExperimentRunner."""
    cfg = dict(judge_cfg or {})
    model = str(cfg.get("model", DEFAULT_JUDGE_MODEL))
    fallbacks = cfg.get("fallback_models", list(DEFAULT_FALLBACK_MODELS))
    if isinstance(fallbacks, str):
        fallbacks = [fallbacks]
    provider_order = cfg.get("provider_order", ["openai", "azure"])
    if isinstance(provider_order, str):
        provider_order = [provider_order]
    return {
        "model": model,
        "fallback_models": list(fallbacks),
        "provider_order": list(provider_order),
        "require_parameters": bool(cfg.get("require_parameters", True)),
        "require_logprobs": bool(cfg.get("require_logprobs", True)),
        "max_retries": int(cfg.get("max_retries", 3)),
        "timeout_s": float(cfg.get("request_timeout_s", 60)),
        "price_in_per_mtok": float(cfg.get("price_in_per_mtok", 0.15)),
        "price_out_per_mtok": float(cfg.get("price_out_per_mtok", 0.60)),
        "estimated_tokens_in_per_call": int(cfg.get("estimated_tokens_in_per_call", 600)),
        "estimated_tokens_out_per_call": int(cfg.get("estimated_tokens_out_per_call", 4)),
    }
