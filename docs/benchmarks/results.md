# 📊 Empirical Benchmarks & Verification

All metrics below are generated reproducibly by running the offline benchmark suite in [`benchmarks/run_benchmark.py`](../../benchmarks/run_benchmark.py):

```bash
python benchmarks/run_benchmark.py
```

---

## 1. Schema Token Optimization (`EnterpriseInvoice` nested model)

| Mode | Estimated System Tokens | Token Reduction vs `full` | Intended Runtime Target |
|---|---:|---:|---|
| `full` | 1,251 | Baseline (0.0%) | Completion APIs / no tool definitions |
| `concise` | 522 | **58.3%** | Light type summary alongside tools |
| `tools_only` | 358 | **71.4%** | Function calling / `with_structured_output()` |

---

## 2. Anthropic Prompt Caching Prefix Ratio

Compiling an invoice extraction prompt with 2 few-shot examples via `builder.to_anthropic(cache_system=True, cache_few_shot=True)` isolates static system instructions (`1,251` tokens) and few-shot turns (`55` tokens) ahead of the dynamic user input (`16` tokens), achieving a **98.8% cacheable prefix ratio**.

---

## 3. Compile-Time Quality Gate & F-String Safety

| Check | Naive Ad-Hoc Prompt | PromptSight Presets (`extraction`, `classification`, `rag`, `agent_reasoner`) |
|---|---|---|
| Anti-Pattern Violations Detected | 5 issues (`DECORATIVE_ROLE`, 2x `VAGUE_VERB`, `MISSING_OUTPUT_FORMAT`, `MISSING_VERIFICATION`) | **0 issues across all 4 presets** |
| Raw JSON Curly Brace Safety | Raises `KeyError` / `ValueError` in `ChatPromptTemplate.from_messages()` | **100% Safe (`escape_fstring_braces`)** |
| Determinism (20 repeated compiles) | N/A | **1 unique SHA-256 digest (100% deterministic)** |

---

## 4. `AsyncGoldenSetRunner` Throughput

Running a 20-case Golden Set benchmark with simulated 20 ms per-case I/O latency:

| Runner Mode | Total Wall Time | Pass Rate | Speedup |
|---|---:|---:|---:|
| Sequential (`runner.run()`) | 414.0 ms | 100.0% | 1.00x |
| Async Concurrent (`runner.arun(max_concurrency=10)`) | **45.1 ms** | 100.0% | **9.18x** |
