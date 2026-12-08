"""Model pricing registry and token usage extraction for cost-aware evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from promptsight.utils.tokens import estimate_tokens


@dataclass(frozen=True)
class ModelPricing:
    """Per-1M token USD pricing configuration for an LLM."""

    input_per_1m: float
    output_per_1m: float
    cached_input_per_1m: Optional[float] = None


@dataclass
class TokenUsage:
    """Token consumption and estimated USD cost for a single evaluation case."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    source: str = "estimated"  # "provider" | "estimated"


# Reference public API pricing (USD per 1M tokens) as baseline defaults.
# Users can pass custom ModelPricing(...) overrides per runner.
MODEL_PRICING: Dict[str, ModelPricing] = {
    "gpt-4o": ModelPricing(input_per_1m=2.50, output_per_1m=10.00, cached_input_per_1m=1.25),
    "gpt-4o-mini": ModelPricing(input_per_1m=0.15, output_per_1m=0.60, cached_input_per_1m=0.075),
    "gpt-4.1": ModelPricing(input_per_1m=2.00, output_per_1m=8.00, cached_input_per_1m=0.50),
    "gpt-4.1-mini": ModelPricing(input_per_1m=0.40, output_per_1m=1.60, cached_input_per_1m=0.10),
    "o1": ModelPricing(input_per_1m=15.00, output_per_1m=60.00, cached_input_per_1m=7.50),
    "o3-mini": ModelPricing(input_per_1m=1.10, output_per_1m=4.40, cached_input_per_1m=0.55),
    "claude-3-5-sonnet": ModelPricing(
        input_per_1m=3.00, output_per_1m=15.00, cached_input_per_1m=0.30
    ),
    "claude-3-7-sonnet": ModelPricing(
        input_per_1m=3.00, output_per_1m=15.00, cached_input_per_1m=0.30
    ),
    "claude-3-5-haiku": ModelPricing(
        input_per_1m=0.80, output_per_1m=4.00, cached_input_per_1m=0.08
    ),
    "gemini-2.5-pro": ModelPricing(input_per_1m=1.25, output_per_1m=10.00),
    "gemini-2.5-flash": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
}


def resolve_model_pricing(
    model: Optional[str],
    custom_pricing: Optional[ModelPricing] = None,
) -> Optional[ModelPricing]:
    """Find best matching ModelPricing using longest-prefix matching."""
    if custom_pricing is not None:
        return custom_pricing
    if not model:
        return None

    normalized = model.strip().lower()
    if ":" in normalized:
        normalized = normalized.split(":", 1)[1]

    if normalized in MODEL_PRICING:
        return MODEL_PRICING[normalized]

    # Longest matching prefix (so 'gpt-4o-mini' matches before 'gpt-4o')
    for key in sorted(MODEL_PRICING.keys(), key=len, reverse=True):
        if normalized.startswith(key) or key in normalized:
            return MODEL_PRICING[key]
    return None


def calculate_cost(
    input_tokens: int,
    output_tokens: int,
    *,
    model: Optional[str] = None,
    pricing: Optional[ModelPricing] = None,
) -> float:
    """Compute estimated USD cost from token counts and model pricing."""
    rate = resolve_model_pricing(model, pricing)
    if rate is None:
        return 0.0
    in_cost = (input_tokens / 1_000_000.0) * rate.input_per_1m
    out_cost = (output_tokens / 1_000_000.0) * rate.output_per_1m
    return round(in_cost + out_cost, 8)


def extract_usage_from_response(response: Any) -> Optional[Tuple[int, int]]:
    """Extract (input_tokens, output_tokens) from LangChain AIMessage metadata if available."""
    usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        in_tok = usage_meta.get("input_tokens")
        out_tok = usage_meta.get("output_tokens")
        if isinstance(in_tok, int) and isinstance(out_tok, int):
            return in_tok, out_tok

    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(token_usage, dict):
            in_tok = token_usage.get("prompt_tokens") or token_usage.get("input_tokens")
            out_tok = token_usage.get("completion_tokens") or token_usage.get("output_tokens")
            if isinstance(in_tok, int) and isinstance(out_tok, int):
                return in_tok, out_tok

    return None


def measure_token_usage(
    input_payload: Any,
    output_payload: Any,
    *,
    model: Optional[str] = None,
    pricing: Optional[ModelPricing] = None,
) -> TokenUsage:
    """Resolve provider token usage or estimate usage for an input/output pair."""
    extracted = extract_usage_from_response(output_payload)
    if extracted is not None:
        in_tok, out_tok = extracted
        source = "provider"
    else:
        in_text = (
            json.dumps(input_payload, default=str)
            if isinstance(input_payload, dict)
            else str(input_payload)
        )
        out_content = getattr(output_payload, "content", output_payload)
        if hasattr(output_payload, "model_dump"):
            out_text = output_payload.model_dump_json()
        elif isinstance(out_content, (dict, list)):
            out_text = json.dumps(out_content, default=str)
        elif out_content is None:
            out_text = ""
        else:
            out_text = str(out_content)

        in_tok = estimate_tokens(in_text, model=model)
        out_tok = estimate_tokens(out_text, model=model)
        source = "estimated"

    total = in_tok + out_tok
    cost = calculate_cost(in_tok, out_tok, model=model, pricing=pricing)
    return TokenUsage(
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=total,
        estimated_cost_usd=cost,
        source=source,
    )
