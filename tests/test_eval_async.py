"""Tests for AsyncGoldenSetRunner, concurrency control, token/cost ledger, and HTML/MD reports."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from promptsight import (
    AsyncGoldenSetRunner,
    GoldenSet,
    ModelPricing,
    TokenUsage,
)
from promptsight.eval import calculate_cost, resolve_model_pricing
from promptsight.utils.tokens import estimate_tokens


class _SlowAsyncChain:
    """Test runnable tracking max in-flight concurrency and elapsed time."""

    def __init__(self, delay_sec: float = 0.05) -> None:
        self.delay_sec = delay_sec
        self.in_flight = 0
        self.peak_concurrency = 0

    async def ainvoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        self.in_flight += 1
        self.peak_concurrency = max(self.peak_concurrency, self.in_flight)
        try:
            await asyncio.sleep(self.delay_sec)
            return {"echo": inputs.get("text", ""), "status": "ok"}
        finally:
            self.in_flight -= 1


def test_token_estimator_and_pricing_calculation():
    """Token estimation and model pricing calculate deterministic usage & cost."""
    tokens = estimate_tokens("Hello world, this is a prompt test.")
    assert tokens > 0
    assert estimate_tokens("") == 0

    pricing = resolve_model_pricing("gpt-4o-mini")
    assert pricing is not None
    cost = calculate_cost(input_tokens=1_000_000, output_tokens=1_000_000, model="gpt-4o-mini")
    assert cost == pytest.approx(pricing.input_per_1m + pricing.output_per_1m)

    custom_cost = calculate_cost(
        input_tokens=500_000,
        output_tokens=250_000,
        pricing=ModelPricing(input_per_1m=2.0, output_per_1m=8.0),
    )
    assert custom_cost == pytest.approx(1.0 + 2.0)


@pytest.mark.anyio
async def test_async_runner_concurrency_and_order_preservation():
    """AsyncGoldenSetRunner runs concurrently respecting semaphore and preserves case order."""
    cases = [
        {
            "id": f"case_{i:02d}",
            "input": {"text": f"msg_{i}"},
            "expected": {"echo": f"msg_{i}", "status": "ok"},
        }
        for i in range(8)
    ]
    gs = GoldenSet.from_list(cases, name="async_perf_set")
    chain = _SlowAsyncChain(delay_sec=0.05)

    runner = AsyncGoldenSetRunner(
        chain=chain,
        golden_set=gs,
        model="gpt-4o-mini",
        max_concurrency=3,
    )

    t0 = time.perf_counter()
    report = await runner.arun()
    elapsed = time.perf_counter() - t0

    assert report.total_cases == 8
    assert report.passed_cases == 8
    assert report.pass_rate == 1.0
    # 8 cases at 50ms sequentially would take >= 400ms; concurrency=3 takes ~150ms
    assert elapsed < 0.35
    assert 1 <= chain.peak_concurrency <= 3
    # Verify deterministic input ordering in report results
    assert [r.case_id for r in report.results] == [f"case_{i:02d}" for i in range(8)]
    assert report.total_tokens > 0
    assert report.total_cost_usd > 0.0


def test_sync_and_provider_usage_metadata_reporting():
    """Provider usage_metadata tokens are captured cleanly and exported to HTML/MD/JSON."""

    def _respond_with_metadata(inputs: Dict[str, Any]) -> AIMessage:
        return AIMessage(
            content=f"Processed {inputs['text']}",
            usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
        )

    gs = GoldenSet.from_list(
        [
            {"id": "m1", "input": {"text": "alpha"}, "expected": "Processed alpha"},
            {"id": "m2", "input": {"text": "<script>alert(1)</script>"}, "expected": "wrong"},
        ],
        name="metadata_eval",
    )

    # Custom chain comparing AIMessage content
    chain = RunnableLambda(_respond_with_metadata)
    from promptsight.eval import CustomFunctionEvaluator

    runner = AsyncGoldenSetRunner(
        chain=chain,
        golden_set=gs,
        evaluators=[
            CustomFunctionEvaluator(
                lambda case, out: (
                    out.content == case.expected_output,
                    1.0 if out.content == case.expected_output else 0.0,
                    {},
                )
            )
        ],
        model="claude-3-5-sonnet",
    )

    report = runner.run()
    assert report.passed_cases == 1
    assert report.failed_cases == 1
    assert report.total_input_tokens == 240
    assert report.total_output_tokens == 60
    assert report.total_tokens == 300
    assert report.total_cost_usd > 0.0
    assert isinstance(report.results[0].token_usage, TokenUsage)
    assert report.results[0].token_usage.source == "provider"

    md = report.to_markdown()
    assert "Tokens" in md
    assert "Estimated Cost" in md

    html_doc = report.to_html()
    assert "<!DOCTYPE html>" in html_doc
    assert "metadata_eval" in html_doc
    # Ensure HTML escaping neutralizes raw script tags
    assert "<script>alert(1)</script>" not in html_doc
    assert "&lt;script&gt;" in html_doc

    json_str = report.to_json()
    assert '"total_tokens": 300' in json_str
