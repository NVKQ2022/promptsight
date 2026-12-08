# 📚 PromptSight Documentation

Welcome to the **PromptSight** documentation. PromptSight is a production-grade, opinionated prompt engineering framework built on top of LangChain. It translates the rules of rigorous prompt engineering ([spec.md](spec.md)) into clean, reusable Python code.

---

## 🗺️ Documentation Directory Map

```text
docs/
├── how-to-use.md             # Complete end-to-end user guide (install -> build -> lint -> compile -> eval)
├── architecture/             # Architectural principles, SOLID design, and design decisions
│   └── overview.md           # System architecture, protocol layers, and SOLID compliance
├── core/                     # Core API and prompt data model
│   ├── builder.md            # Fluent PromptBuilder API reference
│   ├── sections.md           # PromptSections AST and prompt structure standard
│   └── spec.md               # Prompt-as-Code YAML/JSON specifications
├── compilers/                # Multi-provider export engine
│   └── multi-provider.md     # OpenAI, Anthropic prompt caching, and raw string export
├── cli/                      # Command-line tooling & pre-commit quality gate
│   └── overview.md           # promptsight lint, compile, eval, generate CLI reference
├── middleware/               # Middleware pipeline and Quality Gate
│   ├── overview.md           # Segregated protocols, AntiPatternValidator, and Grounding
│   └── production-guardrails.md # TokenBudgetMiddleware, PromptInjectionGuard, ModelAdapter
├── renderers/                # Prompt compilation and token optimization
│   └── overview.md           # PromptRenderer, MarkdownSectionRenderer, and escaping
├── chains/                   # LangChain LCEL bridge and execution strategies
│   └── strategies.md         # ChainStrategy protocol (structured, pydantic, json, raw)
├── presets/                  # Production-hardened use case presets
│   ├── extraction.md         # Use Case 1: Structured Data Extraction
│   ├── classification.md     # Use Case 2: Intent & Category Classification
│   └── rag-agent-cleansing.md # Grounded RAG, Agent Reasoner, and Data Cleansing presets
├── few-shot/                 # Static and dynamic few-shot example selection
│   └── dynamic-selectors.md  # Dynamic vectorstore-backed example selection
├── evaluation/               # Golden Set evaluation and regression testing
│   ├── regression-runner.md  # GoldenSetRunner, metrics, and CI/CD reporting
│   └── async-and-costs.md    # AsyncGoldenSetRunner, concurrency, token/cost ledger & HTML reports
└── meta/                     # AI Prompt Engineering agent
    └── ai-prompt-generator.md# LLM-driven prompt generation from task description
├── benchmarks/               # Reproducible offline performance & token benchmarks
│   └── results.md            # Schema compression, caching, async throughput metrics
```

---

## 🚀 Quick Navigation

| Topic | Document | Description |
|---|---|---|
| **How to Use (Start Here)** | [`how-to-use.md`](how-to-use.md) | Step-by-step tutorial from installation to CI regression testing |
| **Architecture** | [`architecture/overview.md`](architecture/overview.md) | How SOLID principles are implemented across PromptSight |
| **Builder Guide** | [`core/builder.md`](core/builder.md) | Step-by-step guide to constructing prompts with `PromptBuilder` |
| **Prompt-as-Code** | [`core/spec.md`](core/spec.md) | Declarative YAML/JSON prompt specifications and GitOps |
| **Multi-Provider** | [`compilers/multi-provider.md`](compilers/multi-provider.md) | Export to OpenAI, Claude (prompt caching), and raw text |
| **CLI & Pre-Commit** | [`cli/overview.md`](cli/overview.md) | Static AST/YAML linting, compilation, evaluation, and AI generation CLI |
| **AI Prompt Generator** | [`meta/ai-prompt-generator.md`](meta/ai-prompt-generator.md) | Using LLM to engineer prompts from user task descriptions |
| **Data Extraction** | [`presets/extraction.md`](presets/extraction.md) | Extracting structured entities without hallucination |
| **Classification** | [`presets/classification.md`](presets/classification.md) | Labeling and intent routing with strict taxonomy enforcement |
| **RAG, Agent & Cleansing** | [`presets/rag-agent-cleansing.md`](presets/rag-agent-cleansing.md) | Grounded citations, tool-calling planning, and data repair presets |
| **Quality Gate** | [`middleware/overview.md`](middleware/overview.md) | Compile-time anti-pattern detection (§15) and validation |
| **Production Guardrails** | [`middleware/production-guardrails.md`](middleware/production-guardrails.md) | Token budgeting, prompt injection isolation, and model adapters |
| **Token Optimization** | [`renderers/overview.md`](renderers/overview.md) | `tools_only` and `concise` modes saving ~60% prompt tokens |
| **Dynamic Few-Shot** | [`few-shot/dynamic-selectors.md`](few-shot/dynamic-selectors.md) | Using LangChain's `BaseExampleSelector` for semantic search |
| **Regression Testing** | [`evaluation/regression-runner.md`](evaluation/regression-runner.md) | Automated Golden Set benchmarking (§17) with Markdown reports |
| **Async & Cost Ledger** | [`evaluation/async-and-costs.md`](evaluation/async-and-costs.md) | Concurrent async evaluation, token/USD tracking, and HTML artifacts |
| **Empirical Benchmarks** | [`benchmarks/results.md`](benchmarks/results.md) | Measured token savings (58%-71%), caching ratio, and 9.18x async speedup |
