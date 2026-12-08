# ⚡ Async Evaluation & Token/Cost Ledger

`AsyncGoldenSetRunner` accelerates prompt regression testing via bounded async concurrency while computing per-case token usage, estimated USD costs, and CI-ready Markdown/HTML reports.

---

## 1. Concurrent Execution (`arun()`)

```python
import asyncio
from promptsight import AsyncGoldenSetRunner, GoldenSet

golden_set = GoldenSet.from_file("tests/golden_set.json")

runner = AsyncGoldenSetRunner(
    chain=my_chain,
    golden_set=golden_set,
    model="gpt-4o-mini",
    max_concurrency=10,
)

report = asyncio.run(runner.arun())
print(report.to_markdown())
```

- Uses `asyncio.Semaphore(max_concurrency)` to stay safely within provider rate limits.
- Invokes `chain.ainvoke(...)` natively when supported, falling back automatically to `asyncio.to_thread(chain.invoke, ...)` for synchronous runnables.
- Preserves exact input case ordering in `report.results`.

---

## 2. Token & Cost Ledger

When evaluating LangChain responses (`AIMessage`), `GoldenSetRunner` inspects `usage_metadata` / `response_metadata` for exact provider token counts (`source="provider"`). When unavailable, it computes deterministic estimates via `estimate_tokens` (`tiktoken` if installed, or calibrated heuristic fallback).

Override built-in rates cleanly via `ModelPricing`:

```python
from promptsight import AsyncGoldenSetRunner, ModelPricing

runner = AsyncGoldenSetRunner(
    chain=my_chain,
    golden_set=golden_set,
    pricing=ModelPricing(input_per_1m=1.50, output_per_1m=6.00),
)
```

---

## 3. Exporting CI Reports (Markdown, HTML, JSON)

```python
# Markdown summary table (for GitHub PR comments)
Path("eval_summary.md").write_text(report.to_markdown(), encoding="utf-8")

# Self-contained HTML report artifact
Path("eval_report.html").write_text(report.to_html(), encoding="utf-8")

# Machine-readable JSON telemetry
Path("eval_metrics.json").write_text(report.to_json(), encoding="utf-8")
```

Or directly via CLI:

```bash
promptsight eval \
  --prompt prompts/extractor.yaml \
  --dataset tests/golden_set.json \
  --model openai:gpt-4o-mini \
  --concurrency 8 \
  --report-md reports/summary.md \
  --report-html reports/summary.html
```
