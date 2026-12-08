"""Reproducible offline benchmark suite for PromptSight.

Measures empirically:
1. Schema token optimization across `full`, `concise`, and `tools_only` modes.
2. Anthropic Prompt Caching cacheable token prefix ratio.
3. Anti-pattern quality gate detection comparing naive ad-hoc prompts vs PromptSight presets.
4. AsyncGoldenSetRunner vs sequential execution throughput on I/O-bound evaluation suites.
5. Compilation determinism (bit-for-bit SHA-256 parity across repeated builds).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from promptsight import (
    AsyncGoldenSetRunner,
    GoldenSet,
    PromptBuilder,
    create_agent_reasoner_prompt,
    create_classification_prompt,
    create_extraction_prompt,
    create_rag_prompt,
)
from promptsight.utils.tokens import estimate_tokens


class Address(BaseModel):
    street: str = Field(description="Street address and apartment number")
    city: str = Field(description="City name")
    country: str = Field(description="ISO-3166 country code")
    postal_code: str = Field(description="Postal or ZIP code")


class LineItem(BaseModel):
    sku: str = Field(description="Stock keeping unit identifier")
    description: str = Field(description="Product or service line description")
    quantity: float = Field(description="Numeric item quantity")
    unit_price: float = Field(description="Unit price in document currency")
    tax_rate: float = Field(default=0.0, description="Applicable tax rate percentage")


class EnterpriseInvoice(BaseModel):
    invoice_id: str = Field(description="Unique invoice identifier from document header")
    issue_date: str = Field(description="Normalized ISO-8601 issue date YYYY-MM-DD")
    due_date: str | None = Field(default=None, description="Payment due date YYYY-MM-DD")
    vendor_name: str = Field(description="Legal name of issuing supplier")
    vendor_address: Address = Field(description="Registered vendor billing address")
    currency: str = Field(description="3-letter ISO currency code")
    subtotal: float = Field(description="Pre-tax line items total")
    total_tax: float = Field(description="Computed tax total")
    grand_total: float = Field(description="Final payable invoice amount")
    line_items: List[LineItem] = Field(
        default_factory=list, description="Extracted itemized invoice entries"
    )


EnterpriseInvoice.model_rebuild()


def benchmark_schema_modes() -> Dict[str, Any]:
    """Compare token usage across full, concise, and tools_only schema modes."""
    counts: Dict[str, int] = {}
    for mode in ("full", "concise", "tools_only"):
        builder = create_extraction_prompt(
            schema=EnterpriseInvoice,
            domain="enterprise invoice",
            input_variable="invoice_text",
        )
        builder.output_schema(EnterpriseInvoice, mode=mode)  # type: ignore[arg-type]
        counts[mode] = estimate_tokens(builder.render_system())

    full_tok = counts["full"]
    concise_pct = round((1.0 - counts["concise"] / full_tok) * 100.0, 1)
    tools_only_pct = round((1.0 - counts["tools_only"] / full_tok) * 100.0, 1)

    return {
        "full_tokens": full_tok,
        "concise_tokens": counts["concise"],
        "tools_only_tokens": counts["tools_only"],
        "concise_savings_pct": concise_pct,
        "tools_only_savings_pct": tools_only_pct,
    }


def benchmark_anthropic_cache_ratio() -> Dict[str, Any]:
    """Measure static cacheable prefix vs dynamic runtime payload size."""
    builder = (
        create_extraction_prompt(
            schema=EnterpriseInvoice,
            domain="enterprise invoice",
            input_variable="invoice_text",
        )
        .example(
            input_data={"invoice_text": "Acme Corp Inv #881 Total: $420.00"},
            output_data={"invoice_id": "881", "grand_total": 420.0},
        )
        .example(
            input_data={"invoice_text": "Globex Inv #442 Total: $1,250.00"},
            output_data={"invoice_id": "442", "grand_total": 1250.0},
        )
    )
    payload = builder.to_anthropic(
        variables={"invoice_text": "Short sample incoming email body."},
        cache_system=True,
        cache_few_shot=True,
    )
    sys_tokens = estimate_tokens(payload.system[0]["text"])  # type: ignore[index]
    few_shot_tokens = sum(
        estimate_tokens(m["content"][0]["text"] if isinstance(m["content"], list) else m["content"])
        for m in payload.messages[:-1]
    )
    user_tokens = estimate_tokens(payload.messages[-1]["content"])
    total = sys_tokens + few_shot_tokens + user_tokens
    cached_pct = round(((sys_tokens + few_shot_tokens) / total) * 100.0, 1)
    return {
        "system_tokens": sys_tokens,
        "few_shot_tokens": few_shot_tokens,
        "dynamic_user_tokens": user_tokens,
        "cacheable_prefix_pct": cached_pct,
    }


def benchmark_quality_gate_and_escaping() -> Dict[str, Any]:
    """Compare anti-pattern counts & f-string template safety across naive vs PromptSight."""
    naive_builder = (
        PromptBuilder()
        .role("an expert")
        .task("Handle and process the incoming JSON {payload: 123}")
    )
    naive_issues = naive_builder.validate(strict=False)

    # Attempting naive LangChain ChatPromptTemplate.from_messages without PromptSight fails on JSON braces
    raw_fstring_crash = False
    try:
        tpl = ChatPromptTemplate.from_messages(
            [("system", 'Return JSON like {"status": "ok"}'), ("human", "{input}")]
        )
        tpl.format_messages(input="test")
    except (KeyError, ValueError):
        raw_fstring_crash = True

    presets = {
        "extraction": create_extraction_prompt(EnterpriseInvoice),
        "classification": create_classification_prompt(["billing", "bug", "other"]),
        "rag": create_rag_prompt(),
        "agent_reasoner": create_agent_reasoner_prompt(tools_catalog='[{"name": "search"}]'),
    }
    preset_issues = {name: len(b.validate(strict=False)) for name, b in presets.items()}

    # PromptSight builds safely even with JSON braces in context/examples
    promptsight_template_ok = True
    for b in presets.values():
        b.build(strict=True)

    return {
        "naive_issues_detected": len(naive_issues),
        "naive_issue_codes": [i.code for i in naive_issues],
        "raw_langchain_json_brace_crash": raw_fstring_crash,
        "promptsight_preset_issues": preset_issues,
        "promptsight_fstring_safe": promptsight_template_ok,
    }


def benchmark_determinism(runs: int = 20) -> Dict[str, Any]:
    """Verify bit-for-bit SHA-256 identity across repeated prompt compilations."""
    builder = (
        PromptBuilder()
        .role("Lead Data Quality Engineer")
        .goal("audit customer records")
        .context("Rule A", tag="rules")
        .context("Doc B", tag="docs")
        .context("Meta C", tag="meta")
        .inputs(record="Raw CSV row")
        .task("Validate fields", "Normalize schema")
        .constraints("Use only source values.")
        .output_schema(Address, mode="concise")
        .verify("All fields grounded.")
    )
    hashes = {
        hashlib.sha256(builder.render_system().encode("utf-8")).hexdigest() for _ in range(runs)
    }
    return {"runs": runs, "unique_sha256_hashes": len(hashes), "deterministic": len(hashes) == 1}


async def _benchmark_async_eval_coroutine(
    cases_count: int = 20, delay_sec: float = 0.02
) -> Dict[str, Any]:
    class _SimulatedIOChain:
        def invoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            time.sleep(delay_sec)
            return {"status": "ok", "item": inputs["item"]}

        async def ainvoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            await asyncio.sleep(delay_sec)
            return {"status": "ok", "item": inputs["item"]}

    cases = [
        {
            "id": f"c_{i:02d}",
            "input": {"item": str(i)},
            "expected": {"status": "ok", "item": str(i)},
        }
        for i in range(cases_count)
    ]
    gs = GoldenSet.from_list(cases, name="throughput_bench")
    runner = AsyncGoldenSetRunner(chain=_SimulatedIOChain(), golden_set=gs, model="gpt-4o-mini")

    sync_t0 = time.perf_counter()
    sync_report = runner.run()
    sync_ms = (time.perf_counter() - sync_t0) * 1000

    async_t0 = time.perf_counter()
    async_report = await runner.arun(max_concurrency=10)
    async_ms = (time.perf_counter() - async_t0) * 1000

    return {
        "cases": cases_count,
        "simulated_io_ms": int(delay_sec * 1000),
        "sync_wall_ms": round(sync_ms, 1),
        "async_wall_ms": round(async_ms, 1),
        "speedup_x": round(sync_ms / async_ms, 2) if async_ms > 0 else 0.0,
        "sync_pass_rate": sync_report.pass_rate,
        "async_pass_rate": async_report.pass_rate,
    }


def run_all() -> Dict[str, Any]:
    """Execute all offline PromptSight benchmarks and return structured metrics."""
    return {
        "schema_modes": benchmark_schema_modes(),
        "anthropic_caching": benchmark_anthropic_cache_ratio(),
        "quality_gate": benchmark_quality_gate_and_escaping(),
        "determinism": benchmark_determinism(),
        "async_eval": asyncio.run(_benchmark_async_eval_coroutine()),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run PromptSight offline benchmarks.")
    parser.add_argument("-o", "--output", help="Optional JSON file path to save results.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    results = run_all()
    rendered = json.dumps(results, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
