# 📄 Prompt-as-Code (YAML & JSON Declarative Specifications)

PromptSight enables **Prompt-as-Code**: treating prompt engineering specifications as first-class, version-controlled declarative assets rather than hardcoded text strings inside Python files.

---

## 1. Declarative YAML Specification

A prompt specification adheres directly to the 8 canonical sections of the Prompt Engineering Specification:

```yaml
version: "1.0"
name: "InvoiceExtractor"
role: "Senior Financial Auditor"
goal: "Extract line items, tax, and totals from invoices without hallucination"
context:
  - name: "accounting_rules"
    tag: "rules"
    content: "All currency values must normalize to USD."
    treat_as_data: true
inputs:
  invoice_text: "Raw invoice text body"
tasks:
  - "Step 1: Identify vendor metadata."
  - "Step 2: Parse line items and prices."
  - "Step 3: Verify line items sum up to grand total."
constraints:
  - "Ground all extracted values strictly in the invoice text."
  - "Leave unmentioned optional fields as null."
output_format: "JSON adhering to the schema"
schema_mode: "concise"
examples:
  - input: "Acme Corp Inv #101: 2 Widgets @ $10. Total: $20.00"
    output: '{"vendor": "Acme Corp", "total": 20.0}'
    description: "Basic invoice"
verifications:
  - "Vendor name is verified against document header."
  - "Math adds up to grand total."
metadata:
  target_model: "claude-3-5-sonnet"
```

---

## 2. Loading and Restoring in Python

### Load from File or String

```python
from promptsight import PromptBuilder

# Load directly from YAML file
builder = PromptBuilder.from_yaml("prompts/invoice_extractor.yaml")

# Or load from JSON file
builder = PromptBuilder.from_json("prompts/invoice_extractor.json")
```

### Binding a Pydantic Model on Load

When your application has typed Pydantic models, you can bind them directly during loading:

```python
from pydantic import BaseModel
from promptsight import PromptBuilder

class InvoiceModel(BaseModel):
    vendor: str
    total: float

builder = PromptBuilder.from_yaml(
    "prompts/invoice_extractor.yaml",
    schema=InvoiceModel,
    strict=True,  # Fails fast if prompt anti-patterns exist
)
```

---

## 3. Exporting to YAML and JSON

You can export any programmatic `PromptBuilder` into a declarative specification:

```python
builder = (
    PromptBuilder()
    .role("Data Analyst")
    .task("Analyze records")
    .output_format("JSON")
)

# Export to string
yaml_str = builder.to_yaml(name="DataAnalystPrompt")
json_str = builder.to_json(name="DataAnalystPrompt")

# Or write directly to disk
builder.to_yaml(path="prompts/analyst.yaml", name="DataAnalystPrompt")
builder.to_json(path="prompts/analyst.json", name="DataAnalystPrompt")
```

---

## 4. Strict Validation at Load Time

By setting `strict=True`, `PromptBuilder.from_yaml()` and `.from_json()` enforce quality gates at load time. If a YAML prompt violates core constraints (such as missing primary tasks), it raises a `ValueError` immediately:

```python
try:
    builder = PromptBuilder.from_yaml("unverified_prompt.yaml", strict=True)
except ValueError as e:
    print(f"Prompt failed quality gate: {e}")
```

---

## 5. IDE YAML Autocomplete (`PromptSpec` JSON Schema)

PromptSight ships a JSON Schema at [`schemas/prompt-spec.v1.schema.json`](../../schemas/prompt-spec.v1.schema.json) (and `promptsight schema`) for instant editor autocomplete and inline validation in VS Code / JetBrains:

```yaml
# yaml-language-server: $schema=https://raw.githubusercontent.com/NVKQ2022/promptsight/main/schemas/prompt-spec.v1.schema.json
version: "1.0"
name: "InvoiceExtractor"
role: "Senior Financial Auditor"
```

Export locally anytime via CLI:

```bash
promptsight schema -o schemas/prompt-spec.v1.schema.json
```

