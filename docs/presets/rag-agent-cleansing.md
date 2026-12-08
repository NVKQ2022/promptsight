# 🎯 Expanded Presets: RAG, Agent Reasoner & Data Cleansing

Alongside `create_extraction_prompt()` and `create_classification_prompt()`, PromptSight provides three additional production-hardened presets out of the box.

---

## 1. Grounded RAG Q&A (`create_rag_prompt`)

Enforces strict context grounding, explicit source citations, and explicit abstention when retrieved context is insufficient:

```python
from promptsight import create_rag_prompt

rag_builder = create_rag_prompt(
    domain="enterprise HR policies",
    context_variable="retrieved_docs",
    question_variable="question",
    require_citations=True,
)
prompt = rag_builder.build(strict=True)
```

Returns structured `DefaultRAGResult(answer, citations, insufficient_context)` by default.

---

## 2. Tool-Calling & Agent Reasoner (`create_agent_reasoner_prompt`)

Equips tool-calling workflows with strict catalog adherence, argument grounding, and clarification fallback via `DefaultAgentPlan`:

```python
from promptsight import create_agent_reasoner_prompt

agent_builder = create_agent_reasoner_prompt(
    tools_catalog=my_tools_json,
    domain="customer operations",
    max_steps=4,
)
prompt = agent_builder.build(strict=True)
```

---

## 3. Data Cleansing & Schema Repair (`create_data_cleansing_prompt`)

Standardizes noisy legacy records (messy CSVs, OCR outputs, unnormalized dates/casing) into validated Pydantic models:

```python
from promptsight import create_data_cleansing_prompt

cleanser_builder = create_data_cleansing_prompt(
    schema=CleanCustomerRecord,
    domain="CRM exports",
    input_variable="raw_row",
    normalization_rules=[
        "Trim whitespace and normalize names to Title Case.",
        "Convert dates to YYYY-MM-DD ISO-8601 format.",
    ],
)
```
