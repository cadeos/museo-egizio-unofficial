from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelPricing:
    """Costi in USD per 1 milione di token."""

    input_per_million: float
    output_per_million: float


# Tariffe indicative — sovrascrivibili in config.yaml (pricing.models).
_DEFAULT_PRICING: dict[str, ModelPricing] = {
    "default": ModelPricing(1.0, 3.0),
    "gpt-5": ModelPricing(2.5, 10.0),
    "gpt-5-mini": ModelPricing(0.4, 1.6),
    "gpt-4o": ModelPricing(2.5, 10.0),
    "gpt-4o-mini": ModelPricing(0.15, 0.6),
    "o1": ModelPricing(15.0, 60.0),
    "o3": ModelPricing(10.0, 40.0),
    "o4-mini": ModelPricing(1.1, 4.4),
}


def resolve_pricing(model: str, custom: dict[str, dict[str, float]] | None = None) -> ModelPricing:
    """Trova la tariffa più specifica per il modello (match per prefisso, case-insensitive)."""
    table: dict[str, ModelPricing] = dict(_DEFAULT_PRICING)
    for key, values in (custom or {}).items():
        table[key.lower()] = ModelPricing(
            float(values.get("input", 0)),
            float(values.get("output", 0)),
        )

    model_key = model.lower()
    best_key = "default"
    best_len = -1
    for key in table:
        if model_key.startswith(key) and len(key) > best_len:
            best_key = key
            best_len = len(key)
    return table[best_key]


def usage_from_agent_result(result: Any) -> dict[str, int] | None:
    """Estrae token usage da un AgentResult Strands (o oggetto equivalente)."""
    if result is None:
        return None
    metrics = getattr(result, "metrics", None)
    if metrics is None:
        return None
    usage = getattr(metrics, "accumulated_usage", None)
    if not usage:
        return None
    return {
        "input_tokens": int(usage.get("inputTokens", 0)),
        "output_tokens": int(usage.get("outputTokens", 0)),
        "total_tokens": int(usage.get("totalTokens", 0)),
        "cache_read_input_tokens": int(usage.get("cacheReadInputTokens", 0) or 0),
        "cache_write_input_tokens": int(usage.get("cacheWriteInputTokens", 0) or 0),
    }


def estimate_cost(usage: dict[str, int], model: str, custom_pricing: dict | None = None) -> dict[str, Any]:
    """Calcola costi stimati a partire dal conteggio token (agnostico al provider)."""
    pricing = resolve_pricing(model, custom_pricing)
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    input_usd = input_tokens / 1_000_000 * pricing.input_per_million
    output_usd = output_tokens / 1_000_000 * pricing.output_per_million
    return {
        "model": model,
        "pricing_key": _pricing_key_for_model(model, custom_pricing),
        "input_usd": round(input_usd, 6),
        "output_usd": round(output_usd, 6),
        "total_usd": round(input_usd + output_usd, 6),
        "rates": {
            "input_per_million": pricing.input_per_million,
            "output_per_million": pricing.output_per_million,
        },
    }


def build_usage_report(
    result: Any,
    *,
    model: str,
    custom_pricing: dict | None = None,
) -> dict[str, Any] | None:
    """Report completo token + costi per l'evento `done` della chat."""
    usage = usage_from_agent_result(result)
    if not usage:
        return None
    cost = estimate_cost(usage, model, custom_pricing)
    return {
        "tokens": usage,
        "cost": cost,
    }


def _pricing_key_for_model(model: str, custom: dict | None) -> str:
    pricing = resolve_pricing(model, custom)
    table: dict[str, ModelPricing] = dict(_DEFAULT_PRICING)
    for key, values in (custom or {}).items():
        table[key.lower()] = ModelPricing(
            float(values.get("input", 0)),
            float(values.get("output", 0)),
        )
    model_key = model.lower()
    for key, value in table.items():
        if model_key.startswith(key) and value == pricing:
            return key
    return "default"
