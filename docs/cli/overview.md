# 💻 PromptSight CLI & Pre-Commit Quality Gate

PromptSight ships a standalone, zero-overhead command-line tool (`promptsight`) designed to bring the **Ruff / ESLint workflow** to prompt engineering. Validate prompt specs, detect anti-patterns in Python builders via AST analysis, compile multi-provider payloads, run Golden Set evaluations, and generate new prompts directly from your terminal or CI/CD pipelines.

---

## 1. Static Linting (`promptsight lint`)

Scan YAML/JSON `PromptSpec` files and Python modules containing `PromptBuilder()` chains:

```bash
# Scan a prompts directory (exits 1 on ERRORs, displays WARNINGs)
promptsight lint prompts/

# Fail on any warning as well as errors (ideal for CI and pre-commit)
promptsight lint prompts/ --strict

# Machine-readable JSON output for CI pipelines or IDE tooling
promptsight lint prompts/ --format json
```

### Safe Python AST Scanning
When inspecting `.py` files, `promptsight lint` uses Python's `ast` module — **it never imports or executes your Python code**. Static `PromptBuilder()` call chains are extracted safely to detect vague verbs (`"handle"`, `"process"`), decorative roles (`"an expert"`), negative-only constraints, and missing schemas.

### Non-Prompt YAML/JSON Files
During directory scans, non-prompt configuration files (such as GitHub Actions workflows, `mkdocs.yml`, or Golden Set datasets) are automatically skipped without false errors.

---

## 2. Pre-Commit Hook Integration

Prevent flawed prompts from ever entering your repository by adding PromptSight to `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: https://github.com/NVKQ2022/promptsight
    rev: v0.1.0
    hooks:
      # Standard lint (fails on ERRORs)
      - id: promptsight-lint

      # Or strict quality gate (fails on both ERRORs and WARNINGs)
      # - id: promptsight-lint-strict
```

---

## 3. Multi-Provider Compilation (`promptsight compile`)

Compile a declarative `.yaml` or `.json` prompt specification into provider-native payloads for inspection or cross-language pipelines:

```bash
# OpenAI / LiteLLM chat messages with runtime variables
promptsight compile prompts/auditor.yaml --target openai --vars '{"code": "eval(x)"}'

# Anthropic Claude payload with Prompt Caching breakpoints enabled
promptsight compile prompts/auditor.yaml --target anthropic --cache-system --cache-few-shot

# Plain formatted string for completion APIs or local LLMs
promptsight compile prompts/auditor.yaml --target raw --output compiled_prompt.txt
```

---

## 4. Regression Testing (`promptsight eval`)

Execute a Golden Set benchmark directly from the terminal with threshold enforcement:

```bash
# Evaluate using a LangChain model identifier
promptsight eval \
  --prompt prompts/auditor.yaml \
  --dataset tests/golden_set.json \
  --model openai:gpt-4o-mini \
  --min-pass-rate 0.95 \
  --report-md reports/eval_summary.md

# Or load a custom Python runnable / factory (`module:callable_or_runnable`)
promptsight eval \
  --prompt prompts/auditor.yaml \
  --dataset tests/golden_set.json \
  --chain my_project.chains:build_auditor_chain \
  --save-json reports/baseline.json

# Fail CI on regressions against baseline OR insufficient edge-case coverage
promptsight eval \
  --prompt prompts/auditor.yaml \
  --dataset tests/golden_set.json \
  --chain my_project.chains:build_auditor_chain \
  --baseline reports/baseline.json \
  --min-coverage 0.8

# Scaffold a 5-category edge-case Golden Set skeleton (normal, missing_info, ambiguous, boundary, malformed)
promptsight eval-init prompts/auditor.yaml -o tests/golden_skeleton.yaml
```

---

## 5. AI Prompt Generation & Refactoring (`promptsight generate` / `refine`)

Generate an engineered PromptSpec directly from a natural-language task description (§20):

```bash
promptsight generate \
  "Extract invoice vendor, line items, taxes, and flag overdue balances" \
  --model openai:gpt-4o-mini \
  --output prompts/invoice_extractor.yaml
```

Or audit an existing draft YAML/JSON prompt and automatically refactor/fix detected anti-patterns (§16):

```bash
promptsight refine prompts/draft_prompt.yaml --model openai:gpt-4o-mini --output prompts/hardened_prompt.yaml
```

---

## 6. Project Configuration (`[tool.promptsight]` / `promptsight.toml`)

Configure repository-wide linter defaults in `pyproject.toml`:

```toml
[tool.promptsight]
strict = true
max_tokens = 2500
require_failure_mode = true
require_injection_guard = true
exclude = ["examples/**", "scratch/**"]
```

And export the `PromptSpec` JSON Schema for editor YAML autocomplete:

```bash
promptsight schema -o schemas/prompt-spec.v1.schema.json
```

