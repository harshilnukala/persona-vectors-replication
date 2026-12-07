"""OpenRouter-compatible LLM judge with cost safeguards and retries."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


class JudgeError(RuntimeError):
    pass


class BudgetExceededError(JudgeError):
    pass


@dataclass
class JudgeBudget:
    max_calls: int = 5000
    max_estimated_usd: float = 8.0
    price_in_per_mtok: float = 0.40
    price_out_per_mtok: float = 1.60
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
    model: str
    api_key: str | None = None
    base_url: str = "https://openrouter.ai/api/v1"
    max_retries: int = 3
    timeout_s: float = 60.0
    budget: JudgeBudget = field(default_factory=JudgeBudget)
    require_logprobs: bool = True
    _client: OpenAI | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        key = self.api_key or os.environ.get("OPENROUTER_API_KEY") or os.environ.get(
            "OPENAI_API_KEY"
        )
        if not key:
            raise JudgeError(
                "Missing API key. Set OPENROUTER_API_KEY (preferred) or OPENAI_API_KEY."
            )
        base = os.environ.get("OPENAI_BASE_URL", self.base_url)
        self._client = OpenAI(api_key=key, base_url=base, timeout=self.timeout_s)

    @property
    def client(self) -> OpenAI:
        assert self._client is not None
        return self._client

    def verify_compatibility(self) -> dict[str, Any]:
        """Cheap probe: one-token completion with logprobs.

        Must succeed before substantial judging.
        """
        self.budget.check_can_call(1)
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": "Reply with only the number 7.",
                    }
                ],
                max_tokens=1,
                temperature=0,
                logprobs=True,
                top_logprobs=5,
            )
        except Exception as e:  # noqa: BLE001
            raise JudgeError(
                f"OpenRouter judge compatibility check failed for model "
                f"'{self.model}': {e}"
            ) from e

        usage = getattr(completion, "usage", None)
        tokens_in = getattr(usage, "prompt_tokens", None) if usage else None
        tokens_out = getattr(usage, "completion_tokens", None) if usage else None
        self.budget.record_call(tokens_in, tokens_out)

        choice = completion.choices[0]
        content = (choice.message.content or "").strip()
        has_logprobs = (
            choice.logprobs is not None
            and choice.logprobs.content is not None
            and len(choice.logprobs.content) > 0
        )
        if self.require_logprobs and not has_logprobs:
            raise JudgeError(
                f"Model '{self.model}' did not return logprobs. "
                "Pick an OpenRouter provider/model that supports logprobs, "
                "or set require_logprobs=False and use text parsing (less faithful)."
            )
        return {
            "ok": True,
            "model": self.model,
            "content": content,
            "has_logprobs": has_logprobs,
            "budget_calls": self.budget.calls,
            "budget_usd": self.budget.estimated_usd,
        }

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
        if (
            choice.logprobs is None
            or choice.logprobs.content is None
            or not choice.logprobs.content
        ):
            # Fallback: parse plain text number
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
            return self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=1,
                temperature=0,
                logprobs=True,
                top_logprobs=20,
                seed=0,
            )

        try:
            completion = _call()
        except Exception as e:  # noqa: BLE001
            raise JudgeError(f"Judge request failed after retries: {e}") from e

        usage = getattr(completion, "usage", None)
        tokens_in = getattr(usage, "prompt_tokens", None) if usage else None
        tokens_out = getattr(usage, "completion_tokens", None) if usage else None
        self.budget.record_call(tokens_in, tokens_out)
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
