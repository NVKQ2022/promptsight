# ✍️ PromptSight

> **The type-safe prompt compiler, linter, and evaluation harness for production LLMs.**

[![CI](https://github.com/NVKQ2022/promptsight/actions/workflows/ci.yml/badge.svg)](https://github.com/NVKQ2022/promptsight/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-core-green.svg)](https://github.com/langchain-ai/langchain)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

`promptsight` turns prompt engineering principles into testable, version-controlled code. Write structured prompts using a fluent Python API or declarative YAML specs, catch anti-patterns and prompt-injection risks in your terminal/pre-commit hooks, and compile directly to OpenAI, Anthropic (with prompt caching), LangChain LCEL, or local LLMs.

---

## ✨ Key Features

- **🏛️ Opinionated Prompt Architecture**: Canonical sections for Role & Goal, Delimited Context, Runtime Inputs, Decomposed Tasks, Explicit Constraints, Deterministic Output Schema, and Self-Check Verification.
- **📄 Prompt-as-Code (YAML / JSON)**: Version-control prompts in Git as declarative YAML/JSON specifications; load and restore with strict validation via `PromptBuilder.from_yaml()` and `.to_yaml()`.
- **🌐 Zero Lock-In Multi-Provider Compilers**: Export directly to OpenAI / LiteLLM messages (`.to_messages()`), Anthropic Claude with Prompt Caching (`.to_anthropic()`), LangChain LCEL (`.build()`), or raw text (`.to_raw()`).
- **💻 Developer CLI & Pre-Commit Hook**: Lint YAML specs and Python `PromptBuilder()` chains via safe AST scanning (`promptsight lint --strict`), compile prompts (`promptsight compile`), run benchmarks (`promptsight eval`), or generate prompts (`promptsight generate`).
- **⚡ High-Throughput Async Eval & Cost Ledger**: Concurrent `AsyncGoldenSetRunner` with bounded semaphore concurrency, token/USD cost estimation, and Markdown/HTML/JSON CI reports.
- **🛡️ Production Guardrail Middlewares**: Built-in `AntiPatternValidator`, `TokenBudgetMiddleware`, `PromptInjectionGuardMiddleware`, `ModelAdapterMiddleware` (`claude`, `openai`, `o1`/`o3`/`r1`), and `StrictGroundingMiddleware`.
- **🎯 Battle-Tested Presets**: Pre-engineered presets for **Structured Extraction**, **Classification**, **Grounded RAG Q&A**, **Tool-Calling Agent Reasoner**, and **Data Cleansing**.

---

## 📦 Installation

```bash
# Core framework (Pydantic + PyYAML + CLI + OpenAI/Anthropic/Raw compilers — zero LangChain required)
pip install promptsight

# With LangChain ChatPromptTemplate / LCEL / AI Generator support
pip install "promptsight[langchain]"

# Everything including exact tiktoken BPE counting
pip install "promptsight[all]"
```

Or with `uv`:

```bash
uv add promptsight
# or: uv add "promptsight[langchain]"
```

---

## 📖 Documentation

Comprehensive guides and architectural references are available in the [`docs/`](docs/) directory:

- 📘 **[How to Use PromptSight (Start Here — Complete End-to-End Guide)](docs/how-to-use.md)**
- 🏛️ **[System Architecture & SOLID Design](docs/architecture/overview.md)**
- 📋 **[PromptBuilder API Reference](docs/core/builder.md)**
- 📄 **[Prompt-as-Code (YAML/JSON Specifications)](docs/core/spec.md)**
- 🌐 **[Multi-Provider Compilers & Prompt Caching](docs/compilers/multi-provider.md)**
- 💻 **[CLI & Pre-Commit Quality Gate](docs/cli/overview.md)**
- 🤖 **[AI Prompt Generator (Meta-Prompting)](docs/meta/ai-prompt-generator.md)**
- 📐 **[PromptSections AST & Specification Standard](docs/core/sections.md)**
- 🛡️ **[Middleware & Production Guardrails](docs/middleware/production-guardrails.md)**
- ⚡ **[Renderers & Dual-Schema Token Optimization](docs/renderers/overview.md)**
- 🧩 **[Chain Strategies & LCEL Bridge](docs/chains/strategies.md)**
- 🎯 **[Presets: Extraction](docs/presets/extraction.md), [Classification](docs/presets/classification.md), & [RAG / Agent / Cleansing](docs/presets/rag-agent-cleansing.md)**
- 🔍 **[Dynamic Few-Shot Selectors](docs/few-shot/dynamic-selectors.md)**
- 📊 **[Async Evaluation & Cost Ledger](docs/evaluation/async-and-costs.md)**
- 📈 **[Empirical Benchmarks](docs/benchmarks/results.md)**

---

## 🚀 Quickstart

### 1. The Fluent Builder Pattern

```python
from pydantic import BaseModel, Field
from promptsight import PromptBuilder

class CodeReview(BaseModel):
    summary: str = Field(description="High-level summary of review")
    issues_found: int = Field(description="Total count of issues")

prompt = (
    PromptBuilder()
    .role("Senior Security Engineer")
    .goal("review python code for security vulnerabilities")
    .context("Target environment: Python 3.12, Linux production server", tag="env_context")
    .inputs(code="Source code snippet to review")
    .task(
        "Step 1: Parse the provided code.",
        "Step 2: Check for OWASP Top 10 vulnerabilities.",
        "Step 3: Output findings strictly adhering to the schema."
    )
    .constraints(
        "Only report vulnerabilities directly present in the source code.",
        "Do not invent speculative issues."
    )
    .output_schema(CodeReview)
    .verify(
        "Every reported issue cites exact lines",
        "No ungrounded assumptions"
    )
    .build()  # Returns LangChain ChatPromptTemplate
)

# Use with any LangChain LLM
# chain = prompt | llm.with_structured_output(CodeReview)
# result = chain.invoke({"code": "def run(): ..."})
```

### 2. Multi-Provider Export (OpenAI, Anthropic & Claude Prompt Caching)

PromptSight compiles to any LLM provider without forcing runtime framework dependencies:

```python
# A. Export to OpenAI / LiteLLM / Ollama chat messages format
messages = prompt_builder.to_messages(variables={"code": "def process(): ..."})
# client.chat.completions.create(model="gpt-4o", messages=messages)

# B. Export to Anthropic Claude with Prompt Caching (up to 90% cost reduction)
payload = prompt_builder.to_anthropic(
    variables={"code": "def process(): ..."},
    cache_system=True,      # Breakpoint on static instructions
    cache_few_shot=True,    # Breakpoint on few-shot demonstrations
)
# anthropic_client.messages.create(model="claude-3-5-sonnet-20241022", **payload.to_dict())

# C. Export tool definition for structured extraction
tool = prompt_builder.to_openai_tool()
```

### 3. Prompt-as-Code (YAML & GitOps)

Version control your prompts as declarative files instead of hardcoding strings in Python:

```python
# Load prompt specification from YAML file with strict anti-pattern checking
builder = PromptBuilder.from_yaml("prompts/auditor.yaml", schema=CodeReview, strict=True)

# Export any programmatic builder to YAML
yaml_content = builder.to_yaml(path="prompts/auditor.yaml")
```

### 4. Auto-Generate Prompts from User Tasks (Meta-Prompting)

Have an LLM design production-grade prompts for you following the specification (§20):

```python
from promptsight import generate_prompt_from_task

spec = generate_prompt_from_task(
    user_task="Extract invoice total, vendor, line items, and flag overdue balances from emails.",
    llm=llm,
)

# 1. Output clean Markdown ready to copy/paste
print(spec.to_markdown())

# 2. Or convert directly to a live LangChain PromptBuilder
builder = spec.to_builder()
prompt = builder.build()
```

---

## 🎯 Prioritized Use Cases

### Use Case 1: Structured Data Extraction

Extract structured entities from raw, unstructured documents without hallucination:

```python
from typing import List, Optional
from pydantic import BaseModel, Field
from promptsight import create_extraction_prompt

class LineItem(BaseModel):
    item_name: str
    price: float

class Invoice(BaseModel):
    vendor: str
    invoice_id: Optional[str] = None
    total_amount: float
    items: List[LineItem] = Field(default_factory=list)

# Pre-engineered prompt with strict grounding & missing-data handling
extraction_builder = create_extraction_prompt(
    schema=Invoice,
    domain="invoice",
    input_variable="invoice_text",
    allow_missing=True,  # Missing fields safely become null rather than hallucinated
)

prompt = extraction_builder.build()
# chain = extraction_builder.to_chain(llm, mode="structured")
# invoice = chain.invoke({"invoice_text": "Acme Corp Invoice #998 Total: $120.00"})
```

### Use Case 2: Classification & Intent Routing

Classify text strictly within an allowed taxonomy with reasoning & evidence citations:

```python
from promptsight import create_classification_prompt

categories = ["billing", "technical_support", "account_access", "other"]

classification_builder = create_classification_prompt(
    categories=categories,
    domain="customer support ticket",
    input_variable="ticket_body",
    fallback_category="other",
)

prompt = classification_builder.build()
# chain = classification_builder.to_chain(llm, mode="structured")
# result = chain.invoke({"ticket_body": "I forgot my password and cannot sign in."})
# result -> DefaultClassificationResult(category='account_access', reasoning=..., evidence_span=...)
```

### Additional Production Presets
- **Grounded RAG Q&A**: `create_rag_prompt()` with strict citations and insufficient-context refusal ([docs](docs/presets/rag-agent-cleansing.md))
- **Tool-Calling Agent Reasoner**: `create_agent_reasoner_prompt()` enforcing catalog constraints and argument grounding ([docs](docs/presets/rag-agent-cleansing.md))
- **Data Cleansing & Schema Repair**: `create_data_cleansing_prompt()` normalizing noisy records ([docs](docs/presets/rag-agent-cleansing.md))

---

## 🔌 Middleware System

Attach cross-cutting concerns using `.use(middleware)`:

```python
from promptsight import (
    PromptBuilder,
    StrictGroundingMiddleware,
    AutoDelimiterMiddleware,
    AntiPatternValidator,
)

builder = (
    PromptBuilder()
    .role("Data Analyst")
    .task("Analyze the dataset")
    .output_format("JSON")
    .use(StrictGroundingMiddleware(allow_guessing=False)) # Injects non-hallucination rules
    .use(AutoDelimiterMiddleware(default_tag="data"))      # Delimits runtime inputs
    .use(AntiPatternValidator(strict=True))                # Enforces quality gate at compile time
)
```

You can also pass custom functions as middleware:

```python
def add_citation_rule(sections):
    sections.constraints.append("Always cite page or paragraph numbers.")
    return sections

builder.use(add_citation_rule)
```

---

## 🛡️ Anti-Pattern Quality Gate

`promptsight` checks your prompt at build time against common prompt pitfalls:
- ❌ **Vague verbs**: flags `"handle"`, `"process"`, `"deal with"` -> suggests specific verbs like `"extract"`, `"classify"`.
- ❌ **Decorative roles**: flags `"You are an expert"` -> encourages domain-specific roles.
- ❌ **Missing format**: flags absence of an output schema or format specification.
- ❌ **Missing verification**: warns if no self-check checklist is defined.
- ❌ **Negative-only constraints**: warns when prompts only specify what *not* to do instead of stating desired positive behavior.

Run `.validate(strict=True)` to turn warnings into compile-time exceptions.

---

## ⚡ Dual-Schema Token Optimization

Avoid burning redundant tokens when using function-calling models (`with_structured_output`):

```python
# mode="full": Complete JSON Schema in prompt (default for completion models)
# mode="concise": Compact bullet summary of fields and types (saves ~60% schema tokens)
# mode="tools_only": Zero prompt schema tokens — model relies strictly on tool definition
builder.output_schema(Invoice, mode="tools_only")
```

---

## 🔍 Dynamic Few-Shot Selection

Pass any LangChain `BaseExampleSelector` (e.g. Chroma/FAISS semantic search) or custom selector:

```python
from promptsight import PromptBuilder

builder = (
    PromptBuilder()
    .role("Customer Support")
    .task("Categorize request")
    .inputs(input="User request")
    .example_selector(my_semantic_similarity_selector)
)
```

---

## 📊 Golden Set Regression Testing ([Specification](docs/spec.md) §17)

Treat prompts as versioned code with automated regression benchmarking:

```python
from promptsight import GoldenSet, GoldenSetRunner

# 1. Load golden test cases
golden_set = GoldenSet.from_file("tests/golden_set.json")

# 2. Benchmark your chain
runner = GoldenSetRunner(chain=chain, golden_set=golden_set)
report = runner.run()

# 3. Print or export clean markdown summary for CI/CD
print(report.summary())
# -> Pass Rate, Latency, and individual case breakdown
```

---

## 💻 CLI & Pre-Commit Quality Gate

Run static checks, multi-provider compiles, Golden Set benchmarks, and AI prompt generation from your terminal:

```bash
# Lint YAML prompt specs and Python PromptBuilder chains (safe AST analysis)
promptsight lint prompts/ --strict

# Compile YAML spec directly to Anthropic with Prompt Caching breakpoints
promptsight compile prompts/extractor.yaml --target anthropic --cache-system

# Run async Golden Set evaluation with Markdown + HTML CI artifacts
promptsight eval --prompt prompts/extractor.yaml --dataset golden.json --concurrency 8 --report-html report.html
```

Or add to `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: https://github.com/NVKQ2022/promptsight
    rev: v0.1.0
    hooks:
      - id: promptsight-lint-strict
```

---

## 📈 Empirical Benchmarks ([Reproduce](benchmarks/run_benchmark.py))

| Metric | Result | Reference |
|---|---|---|
| Schema token reduction (`concise` vs `full`) | **58.3% fewer tokens** (`522` vs `1,251`) | [Benchmark Report](docs/benchmarks/results.md) |
| Schema token reduction (`tools_only` vs `full`) | **71.4% fewer tokens** (`358` vs `1,251`) | [Benchmark Report](docs/benchmarks/results.md) |
| Anthropic Prompt Caching prefix ratio | **98.8% cacheable** | [Benchmark Report](docs/benchmarks/results.md) |
| `AsyncGoldenSetRunner` throughput (`max_concurrency=10`) | **9.18x speedup** (`45.1 ms` vs `414.0 ms`) | [Benchmark Report](docs/benchmarks/results.md) |

---

## 🧪 Testing

Run test suite:

```bash
pytest
```

---

## 📄 License

MIT © [NVKQ2022](https://github.com/NVKQ2022)
