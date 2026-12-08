# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added
- **Multi-Provider Compilers (Phase 1)**: `OpenAICompiler`, `AnthropicCompiler` (with Prompt Caching `cache_control` breakpoints), and `RawTextCompiler`, exposed via `.to_messages()`, `.to_anthropic()`, `.to_raw()`, `.to_openai_tool()`, and `.to_anthropic_tool()`.
- **Prompt-as-Code Specs (Phase 2)**: Declarative `PromptSpec`, `ContextBlockSpec`, and `ExampleSpec` with `PromptBuilder.from_yaml()`, `.from_json()`, `.to_yaml()`, `.to_json()`, and strict load-time validation.
- **CLI & Pre-Commit Quality Gate (Phase 3)**: Standalone `promptsight` CLI (`lint` with safe Python AST scanning, `compile`, `eval`, `generate`) and `.pre-commit-hooks.yaml` definitions (`promptsight-lint`, `promptsight-lint-strict`).
- **Async Evaluation & Cost Ledger (Phase 4)**: `AsyncGoldenSetRunner` / `.arun()` with bounded semaphore concurrency, `ModelPricing` / `TokenUsage` tracking, and self-contained HTML (`to_html()`), Markdown (`to_markdown()`), and JSON (`to_json()`) reports.
- **Production Guardrails & Expanded Presets (Phase 5)**: `TokenBudgetMiddleware`, `PromptInjectionGuardMiddleware`, `ModelAdapterMiddleware` (`claude`, `openai`, `reasoning`), plus `create_rag_prompt()`, `create_agent_reasoner_prompt()`, and `create_data_cleansing_prompt()`.
- **Zero-LangChain Core, Mypy CI, Config & Prompt Refinement**:
  - Made `langchain-core` optional (`pip install "promptsight[langchain]"`) with lazy helpers in `src/promptsight/_compat.py`, verified without `langchain-core` in `tests/test_zero_langchain.py`.
  - Added `mypy` strict type checking (`0 issues`) and `pytest-cov` (`>=80%` gate) to CI and release workflows.
  - Added `[tool.promptsight]` / `promptsight.toml` project config loader (`PromptsightConfig`, `load_config`).
  - Added `PromptSpec.json_schema()`, canonical `schemas/prompt-spec.v1.schema.json`, and `promptsight schema` CLI for IDE YAML autocomplete.
  - Added `AIPromptGenerator.refine()`, `refine_prompt()`, and `promptsight refine` CLI command.
- **Engineering Contract & Edge-Case Reliability Pack (Phase 7)**:
  - Added `FewShotSchemaConsistencyRule`, `ArbitraryConfidenceRule`, `MissingFailureModeRule`, and `FailureModeMiddleware`.
  - Audited custom `.user_template()` variable delimiters inside `PromptInjectionGuardMiddleware`.
  - Added 5-category edge-case coverage auditing (`GoldenSet.coverage_report()`, `build_edge_case_skeleton()`, CLI `promptsight eval-init`), baseline regression diffing (`GoldenSetReport.diff()`, `GoldenSetReport.from_json()`, CLI `--baseline` / `--save-json` / `--min-coverage`), and `LLMJudgeEvaluator`.
- **Docs Site, Benchmarks & Release Automation (Phase 6)**: MkDocs Material site (`mkdocs.yml`), GitHub Pages deploy workflow, PyPI Trusted Publishing (OIDC) release workflow, and reproducible benchmark suite (`benchmarks/run_benchmark.py`).
- Determinism and snapshot test suite (`tests/test_snapshot.py`) ensuring bit-for-bit reproducible prompt generation.
- Explicit middleware pipeline methods: `use_transformer()` and `use_validator()` on `PromptBuilder`.
- Direct prompt rendering helper methods `render_system()` and `render_user()` on `PromptBuilder`.
- PEP 561 `py.typed` typing marker for static type checkers (mypy/pyright).
- GitHub Actions CI workflow supporting Python 3.11, 3.12, and 3.13.
- Development tooling configuration (`ruff`) in `pyproject.toml`.
- Open-source governance files: `CONTRIBUTING.md`, `SECURITY.md`, and GitHub issue/PR templates.

### Changed
- Relocated personal IoT dataset generation artifacts into `examples/iot/`.
- Moved core prompt specification to `docs/spec.md` and updated all internal references.
- Replaced non-deterministic `set()` tag ordering in `MarkdownSectionRenderer` with order-preserving deduplication (`dict.fromkeys`).
- Updated minimum supported Python version to `3.11` in `pyproject.toml`.

### Fixed
- Fixed role article grammar formatting ("You are a" vs "You are an" vs pre-existing prefixes).
- Replaced silent `except Exception: pass` in `AIPromptGenerator` with structured logging and selective exception handling.
- Removed dry-run execution of user callables during registration in `PromptBuilder.use()`.
- Removed stale `llm.txt` documentation dump from repository root.

---

## [0.1.0] - 2026-10-03

### Added
- Core `PromptBuilder` API supporting fluent, section-driven prompt composition.
- `PromptSections` Abstract Syntax Tree (AST).
- `MarkdownSectionRenderer` with XML context tags and brace escaping.
- Anti-pattern validation system (`AntiPatternValidator`) with checks for vague verbs, decorative roles, and missing tasks.
- Middleware pipeline supporting composable transformers and validators.
- Dynamic few-shot selector integration.
- Schema token optimization modes (`full`, `concise`, `tools_only`).
- Golden set regression testing framework (`GoldenSet`, `GoldenSetRunner`).
- AI Prompt Generator meta-prompting module (`AIPromptGenerator`).
- Presets for structured extraction and classification.
