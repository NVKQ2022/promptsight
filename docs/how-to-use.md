# 📘 How to Use PromptSight (Complete End-to-End Guide)

This guide walks through the complete workflow for building, hardening, linting, compiling, and regression-testing production LLM prompts using **PromptSight**.

---

## Step 1: Installation

Install with `pip` or `uv`:

```bash
pip install promptsight
# or
uv add promptsight
```

Verify the CLI is available:

```bash
promptsight --version
```

---

## Step 2: Choose How You Author Prompts

PromptSight gives you **three ways** to create a prompt — pick whichever fits your team best:

| Workflow | Best For | Entrypoint |
|---|---|---|
| **1. Built-in Presets** | Extraction, Classification, RAG, Agents, Data Cleansing | `create_*_prompt(...)` |
| **2. Fluent Python Builder** | Type-safe prompts tightly coupled to Pydantic schemas | `PromptBuilder()` |
| **3. Prompt-as-Code (YAML / JSON)** | Git-versioned prompts editable without touching Python | `PromptBuilder.from_yaml(...)` |
| **4. AI Meta-Prompting** | Drafting a prompt automatically from a task sentence | `generate_prompt_from_task(...)` or `promptsight generate` |

---

## Step 3: Build a Prompt (Python or YAML)

Every reliable prompt follows the same core contract: **what to do, what NOT to invent, how to handle missing/ambiguous input, what shape to output, and how to verify**.

### Option A — Fluent Python API

```python
from typing import Optional
from pydantic import BaseModel, Field
from promptsight import (
    FailureModeMiddleware,
    PromptBuilder,
    PromptInjectionGuardMiddleware,
    StrictGroundingMiddleware,
    TokenBudgetMiddleware,
)

class SupportTicketSummary(BaseModel):
    category: str = Field(description="One of: billing, bug, account_access, other")
    order_id: Optional[str] = Field(default=None, description="Order ID if present, else null")
    summary: str = Field(description="1-sentence factual summary")
    status: str = Field(description="One of: verified, uncertain, unsupported")

builder = (
    PromptBuilder()
    .role("Senior Customer Support Triage Specialist")
    .goal("extract structured metadata and assign an accurate triage category")
    .context("Escalation threshold: any charge over $500 requires billing review.", tag="policy")
    .inputs(ticket_text="Raw customer support message")
    .task(
        "Step 1: Read the message delimited inside <ticket_text>.",
        "Step 2: Extract any referenced order_id without guessing.",
        "Step 3: Select one category and write a factual 1-sentence summary.",
    )
    .constraints(
        "Use only facts explicitly stated in <ticket_text>.",
        "If order_id is not mentioned, return null.",
    )
    .output_schema(SupportTicketSummary, mode="concise")
    .example(
        input_data={"ticket_text": "My invoice for order ORD-4412 was double-charged."},
        output_data={
            "category": "billing",
            "order_id": "ORD-4412",
            "summary": "Customer reports a duplicate charge on order ORD-4412.",
            "status": "verified",
        },
    )
    .verify(
        "order_id matches text verbatim or is null",
        "category is strictly one of the allowed categories",
    )
    # Optional production middlewares:
    .use(StrictGroundingMiddleware(allow_guessing=False))
    .use(FailureModeMiddleware())
    .use(PromptInjectionGuardMiddleware())
    .use(TokenBudgetMiddleware(max_tokens=1500))
)
```

### Option B — Declarative YAML (`prompts/ticket_triage.yaml`)

Export any builder to YAML (`builder.to_yaml("prompts/ticket_triage.yaml")`) or author a YAML spec directly:

```yaml
version: "1.0"
name: "TicketTriage"
role: "Senior Customer Support Triage Specialist"
goal: "extract structured metadata and assign an accurate triage category"
context:
  - name: "policy"
    tag: "policy"
    content: "Escalation threshold: any charge over $500 requires billing review."
    treat_as_data: true
inputs:
  ticket_text: "Raw customer support message"
tasks:
  - "Step 1: Read the message delimited inside <ticket_text>."
  - "Step 2: Extract any referenced order_id without guessing."
  - "Step 3: Select one category and write a factual 1-sentence summary."
constraints:
  - "Use only facts explicitly stated in <ticket_text>."
  - "If order_id is not mentioned, return null."
output_format: "JSON matching SupportTicketSummary"
schema_mode: "concise"
examples:
  - input: '{"ticket_text": "My invoice for order ORD-4412 was double-charged."}'
    output: '{"category": "billing", "order_id": "ORD-4412", "summary": "Customer reports a duplicate charge on order ORD-4412.", "status": "verified"}'
verifications:
  - "order_id matches text verbatim or is null"
  - "category is strictly one of the allowed categories"
```

Load it cleanly in Python and bind your Pydantic model:

```python
from promptsight import PromptBuilder

builder = PromptBuilder.from_yaml(
    "prompts/ticket_triage.yaml",
    schema=SupportTicketSummary,
    strict=True,  # Fails immediately if validation errors are present
)
```

### Option C — Start from a Hardened Preset in 5 Lines

For standard patterns, skip boilerplate completely:

```python
from promptsight import (
    create_extraction_prompt,
    create_classification_prompt,
    create_rag_prompt,
    create_agent_reasoner_prompt,
    create_data_cleansing_prompt,
)

# Grounded Q&A with citations & automatic refusal
rag_builder = create_rag_prompt(domain="product docs", require_citations=True)

# Structured extraction with missing-field null handling
ext_builder = create_extraction_prompt(schema=SupportTicketSummary, domain="support ticket")
```

### Option D — Draft a Prompt with an LLM (§20 Meta-Prompting)

```bash
promptsight generate \
  "Extract flight confirmation code, passenger names, and departure airport from emails" \
  --model openai:gpt-4o-mini \
  --output prompts/flight_extractor.yaml
```

---

## Step 4: Catch Prompt Bugs Before Calling Any LLM (Quality Gate)

Before spending tokens in production, run PromptSight's static quality gate in Python or from the terminal.

### In Python

```python
issues = builder.validate(strict=False)
for issue in issues:
    print(issue)

# Or raise ValueError automatically on errors (missing task, invalid example JSON/schema, etc.)
builder.validate(strict=True)
```

What gets checked automatically:
- Vague task verbs (`"handle"`, `"process"`) and decorative roles (`"an expert"`).
- Mismatches between few-shot JSON examples and your Pydantic `output_schema` (`INVALID_EXAMPLE_SCHEMA`).
- Uncalibrated numeric confidence requests (`"how confident 0-100"` → `ARBITRARY_CONFIDENCE_SCORE`).
- Missing verification checklist, negative-only constraints, un-delimited `user_template` inputs, and token budget violations (when middlewares are attached).

### Via CLI & Pre-Commit Hook

Lint YAML specs and Python `PromptBuilder()` chains (AST-based — never executes your code):

```bash
promptsight lint prompts/ --strict
```

Or add to `.pre-commit-config.yaml` so flawed prompts cannot be committed:

```yaml
repos:
  - repo: https://github.com/NVKQ2022/promptsight
    rev: v0.1.0
    hooks:
      - id: promptsight-lint-strict
```

---

## Step 5: Compile & Call Your LLM Provider

Once validated, export the same prompt to whichever runtime stack you use:

### 1. OpenAI, LiteLLM, Groq, vLLM, or Ollama

```python
messages = builder.to_messages(
    variables={"ticket_text": "Cannot log in after password reset."}
)
tool_def = builder.to_openai_tool()

# client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=[tool_def])
```

### 2. Anthropic Claude (with Prompt Caching)

```python
payload = builder.to_anthropic(
    variables={"ticket_text": "Cannot log in after password reset."},
    cache_system=True,
    cache_few_shot=True,
    include_tool=True,
)

# anthropic_client.messages.create(model="claude-3-5-sonnet-20241022", max_tokens=1024, **payload.to_dict())
```

### 3. LangChain LCEL

```python
# Build ChatPromptTemplate (with JSON/code curly braces safely escaped)
prompt_template = builder.build(strict=True)

# Or compile directly into a bound runnable chain:
chain = builder.to_chain(llm, mode="structured", strict=True)
result = chain.invoke({"ticket_text": "Cannot log in after password reset."})
```

### 4. Command-Line Compilation (for Non-Python Services)

```bash
promptsight compile prompts/ticket_triage.yaml --target anthropic --cache-system
```

---

## Step 6: Test Against Edge Cases & Block Regressions

Never ship a prompt edit tested only on 1–2 happy-path examples.

### 1. Bootstrap a 5-Category Edge-Case Test Suite

Generate a starter test dataset tagged with all 5 canonical categories (`normal`, `missing_info`, `ambiguous`, `boundary`, `malformed`):

```bash
promptsight eval-init prompts/ticket_triage.yaml -o tests/ticket_golden.yaml
```

Edit `tests/ticket_golden.yaml` to fill in realistic test inputs and expected outputs or grading criteria.

### 2. Run Async Evaluation & Save a Baseline Artifact

```bash
promptsight eval \
  --prompt prompts/ticket_triage.yaml \
  --dataset tests/ticket_golden.yaml \
  --model openai:gpt-4o-mini \
  --concurrency 8 \
  --min-pass-rate 0.9 \
  --min-coverage 0.8 \
  --save-json reports/baseline.json \
  --report-md reports/eval.md \
  --report-html reports/eval.html
```

Or in Python using `AsyncGoldenSetRunner` and `LLMJudgeEvaluator`:

```python
import asyncio
from promptsight import AsyncGoldenSetRunner, GoldenSet, LLMJudgeEvaluator

golden_set = GoldenSet.from_file("tests/ticket_golden.yaml")
print(golden_set.coverage_report().summary())

runner = AsyncGoldenSetRunner(
    chain=chain,
    golden_set=golden_set,
    evaluators=[LLMJudgeEvaluator(llm=judge_llm, min_score=0.8)],
    model="gpt-4o-mini",
    max_concurrency=10,
)
report = asyncio.run(runner.arun())
report.save_json("reports/baseline.json")
```

### 3. Detect Prompt Regressions on Every Change

When you iterate on a prompt, compare against your saved baseline:

```bash
promptsight eval \
  --prompt prompts/ticket_triage.yaml \
  --dataset tests/ticket_golden.yaml \
  --model openai:gpt-4o-mini \
  --baseline reports/baseline.json
```

If **any previously passing case fails** in the new run (`diff.has_regressions == True`), the CLI exits with code `1` and outputs a Markdown regression diff table showing `new_failures`, `fixed_cases`, latency delta, and cost delta.

---

## Next Reading

- **[PromptBuilder API Reference](core/builder.md)**
- **[Prompt-as-Code YAML/JSON Reference](core/spec.md)**
- **[Production Guardrail Middlewares](middleware/production-guardrails.md)**
- **[CLI & Pre-Commit Hooks](cli/overview.md)**
- **[Async Evaluation, Cost Ledger & Edge-Case Coverage](evaluation/async-and-costs.md)**
