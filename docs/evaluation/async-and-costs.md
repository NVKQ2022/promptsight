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

---

## 4. Edge-Case Coverage Audit, Baseline Diffing & LLM-as-Judge

Avoid happy-path bias by auditing the 5 canonical edge-case categories (`normal`, `missing_info`, `ambiguous`, `boundary`, `malformed`):

```python
from promptsight import GoldenSet, LLMJudgeEvaluator, build_edge_case_skeleton

# 1. Bootstrap a 5-category edge-case skeleton from any PromptBuilder
skeleton = build_edge_case_skeleton(builder)
print(skeleton.coverage_report().summary())

# 2. Grade semantic answers with LLM-as-Judge
judge = LLMJudgeEvaluator(llm=judge_llm, min_score=0.8)

# 3. Diff current run against a baseline report to block regressions
diff = current_report.diff("reports/baseline.json")
if diff.has_regressions:
    print(diff.to_markdown())
```

