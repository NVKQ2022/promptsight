# 🛡️ Production Guardrail Middlewares

PromptSight includes three production-hardening middlewares covering token economics, prompt injection defense, and multi-model adaptation.

---

## 1. `TokenBudgetMiddleware` (Prompt Cost Control)

Estimates token usage across system instructions, few-shot examples, and schemas using `tiktoken` (when installed) or a calibrated character-token heuristic, warning or failing builds that exceed your budget.

```python
from promptsight import PromptBuilder, TokenBudgetMiddleware

builder = (
    PromptBuilder()
    .role("Financial Analyst")
    .task("Summarize the quarterly transcript")
    .output_schema(MyLargeSchema, mode="full")
    .verify("All claims match the transcript.")
    .use(TokenBudgetMiddleware(max_tokens=1500, warn_at_ratio=0.85, fail_on_exceed=True))
)

# Raises ValueError with remediation pointing to the largest token section
prompt = builder.build(strict=True)
```

---

## 2. `PromptInjectionGuardMiddleware` (Untrusted Input Isolation)

Detects unsafe placement of runtime template variables (e.g. inside `treat_as_data=False` contexts or un-delimited task strings) and automatically enforces explicit untrusted-data boundary rules:

```python
from promptsight import PromptBuilder, PromptInjectionGuardMiddleware

builder = (
    PromptBuilder()
    .role("Customer Support Classifier")
    .inputs(ticket_text="Untrusted user message")
    .task("Classify <ticket_text> into support categories.")
    .output_format("JSON")
    .verify("Category matches allowed taxonomy.")
    .use(PromptInjectionGuardMiddleware(enforce_boundary_rule=True))
)
```

---

## 3. `ModelAdapterMiddleware` (Architecture-Specific Tuning)

Adapts prompt instructions to target LLM families:

- **`"claude"` / `"anthropic"`**: Adds strict output boundary rules suppressing conversational preamble.
- **`"reasoning"` / `"o1"` / `"o3"` / `"r1"`**: Automatically strips redundant `"Think step by step"` / Chain-of-Thought directives that degrade reasoning models, while preserving task objectives and schema contracts.
- **`"openai"` / `"gpt"`**: Retains crisp Markdown headers and structured schema alignment.

```python
from promptsight import ModelAdapterMiddleware

# Tailor prompt automatically for o3 / reasoning models
builder.use(ModelAdapterMiddleware("o3"))
```

---

## 4. `FailureModeMiddleware` & Few-Shot Schema Consistency (§9, §14)

- **`FewShotSchemaConsistencyRule`** *(enabled by default)*: Validates that JSON few-shot example outputs conform strictly to your Pydantic `output_schema`, emitting `INVALID_EXAMPLE_SCHEMA` errors at compile time.
- **`ArbitraryConfidenceRule`** *(enabled by default)*: Flags uncalibrated numeric confidence asks (`0-100` / `"how confident"`) per `spec.md` §14–§15.
- **`FailureModeMiddleware`** / **`MissingFailureModeRule`**: Audits prompts with runtime inputs for explicit missing-information/ambiguity fallback behavior and injects §14 rules:

```python
from promptsight import FailureModeMiddleware, PromptBuilder

builder = (
    PromptBuilder()
    .role("Contract Reviewer")
    .inputs(contract_text="Legal text")
    .task("Extract renewal dates and termination window.")
    .output_schema(ContractTerms)
    .verify("All extracted dates match contract_text.")
    .use(FailureModeMiddleware(strict=False))
)
```

