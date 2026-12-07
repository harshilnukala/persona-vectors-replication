# OpenRouter judge model notes

## Primary recommendation

| Model | Approx. price (in/out per 1M) | Logprobs on OpenRouter? | Role |
|---|---|---|---|
| `openai/gpt-4o-mini` | $0.15 / $0.60 | Yes (OpenAI + Azure) | **Default** |
| `openai/gpt-4o-mini-2024-07-18` | $0.15 / $0.60 | Yes | Snapshot fallback |

## Not suitable with `require_parameters=true` (as of 2026-12)

| Model | Issue |
|---|---|
| `openai/gpt-4.1-mini` | Endpoints do not advertise `logprobs` / `top_logprobs` |
| `openai/gpt-4.1-nano` | Endpoints do not advertise `logprobs` / `top_logprobs` |

Using these under default OpenRouter routing can yield HTTP 200 responses with
**empty logprobs**, which this repo treats as a hard failure when
`require_logprobs=true`.

## Required routing flag

All judge calls send:

```python
extra_body={"provider": {"require_parameters": True, "order": ["openai", "azure"]}}
```

so OpenRouter will not silently ignore unsupported parameters.
