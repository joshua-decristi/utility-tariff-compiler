"""First call to each model (hillclimb v6 §2.1 rule 5, spec §14.3): one small live call through the guard.

It checks what the ledger relies on:
- the call was served by the pinned endpoint (response ``provider`` = the roster's ``provider_name``);
- ``usage.prompt_tokens``, ``usage.completion_tokens`` and ``usage.cost`` are present and numeric;
- the provider's cost does not exceed the worst case the ledger reserved;
- the real prompt tokens do not exceed the client's estimate (otherwise every reservation under-counts).
- the completion tokens do not exceed ``max_tokens`` (spec §14.3: it covers reasoning; the worst case assumes it).
The request uses the model's reasoning setting from the P0.5 plan (``prereg/p05-plan.json`` ``probes``; ``utc probe``
reads it there), so the probe checks the same setting the spike sends.
Any failure, including a failed call or a missing key under the switch, stops all paid work (``Ledger.stop``)
until the owner clears it. Without the switch the probe reports ``paid_calls_disabled`` and stops nothing.
"""

from __future__ import annotations

from typing import Any

from tariff_compiler.llm.client import CallFailed, KeyNotFound, OpenRouterClient, PaidCallsDisabled, ReasoningRequired
from tariff_compiler.llm.models import price_for

PROBE_MESSAGES = [{"role": "user", "content": "Reply with the single word OK."}]
PROBE_MAX_TOKENS = 256  # default; the plan pins each model's probe max_tokens


def _finish_reason(raw: dict[str, Any]) -> Any:
    try:
        return raw["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def probe(client: OpenRouterClient, model: str, *, reasoning: dict[str, Any] | None,
          max_tokens: int = PROBE_MAX_TOKENS, experiment: str = "spike") -> dict[str, Any]:
    """``reasoning`` is sent as given (a disable on a mandatory-reasoning model is refused at $0 and stops paid work)."""
    price = price_for(model)
    out: dict[str, Any] = {"model": model, "pinned_endpoint": price.endpoint, "expected_provider": price.provider_name,
                           "price_in_per_m": price.usd_per_m_in, "price_out_per_m": price.usd_per_m_out,
                           "reasoning": reasoning, "max_tokens": max_tokens}
    try:
        r = client.chat(experiment=experiment, model=model, messages=PROBE_MESSAGES, max_tokens=max_tokens,
                        temperature=0.0, reasoning=reasoning, read_cache=False)
    except PaidCallsDisabled:
        return out | {"ok": False, "problems": ["paid_calls_disabled"], "stopped": False}
    except (CallFailed, KeyNotFound, ReasoningRequired) as e:
        kind = {CallFailed: "call_failed", KeyNotFound: "key_not_found", ReasoningRequired: "reasoning_required"}[type(e)]
        problems = [f"{kind}:{e}"]
        client.ledger.stop(f"probe {model}: " + "; ".join(problems))
        return out | {"ok": False, "problems": problems, "stopped": True}
    usage = r.raw.get("usage") or {}
    served = r.raw.get("provider")
    cost = usage.get("cost")
    problems: list[str] = []
    if not isinstance(served, str):
        problems.append("missing:provider")
    elif served.strip().lower() != price.provider_name.lower():
        problems.append(f"route:served_by={served}")
    for f in ("prompt_tokens", "completion_tokens", "cost"):
        if not _num(usage.get(f)):
            problems.append(f"missing:usage.{f}")
    if _num(cost) and cost > r.reserved_usd:
        problems.append(f"cost_over_worst_case:{cost}>{r.reserved_usd}")
    if _num(usage.get("prompt_tokens")) and usage["prompt_tokens"] > r.prompt_tokens_est:
        problems.append(f"prompt_tokens_over_estimate:{usage['prompt_tokens']}>{r.prompt_tokens_est}")
    if _num(usage.get("completion_tokens")) and usage["completion_tokens"] > max_tokens:
        # Spec §14.3: max_tokens covers reasoning. If the provider bills more, every reservation under-counts,
        # even when a discounted provider cost still fits under this call's reservation.
        problems.append(f"completion_tokens_over_max_tokens:{usage['completion_tokens']}>{max_tokens}")
    computed = None
    if _num(usage.get("prompt_tokens")) and _num(usage.get("completion_tokens")):
        computed = (usage["prompt_tokens"] * price.usd_per_m_in + usage["completion_tokens"] * price.usd_per_m_out) / 1e6
    out |= {
        "served_by": served, "prompt_tokens": usage.get("prompt_tokens"), "prompt_tokens_est": r.prompt_tokens_est,
        "completion_tokens": usage.get("completion_tokens"), "provider_cost_usd": cost, "list_price_cost_usd": computed,
        "reserved_worst_case_usd": r.reserved_usd, "charged_usd": r.charged_usd, "route": r.route,
        # informational: reasoning tokens (if reported) and whether any reply text survived the max_tokens cap
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "finish_reason": _finish_reason(r.raw), "content_empty": not r.content.strip(),
        "ok": not problems, "problems": problems, "stopped": bool(problems),
    }
    if problems:
        client.ledger.stop(f"probe {model}: " + "; ".join(problems))
    return out
