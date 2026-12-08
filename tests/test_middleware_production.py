"""Tests for production middlewares: TokenBudget, PromptInjectionGuard, and ModelAdapter."""

from __future__ import annotations

from pydantic import BaseModel, Field

from promptsight import (
    IssueSeverity,
    ModelAdapterMiddleware,
    PromptBuilder,
    PromptInjectionGuardMiddleware,
    TokenBudgetMiddleware,
)


class LargeSchema(BaseModel):
    field_a: str = Field(description="Very detailed description A" * 10)
    field_b: int = Field(description="Very detailed description B" * 10)
    field_c: list[str] = Field(description="Very detailed description C" * 10)


def test_token_budget_middleware_detects_warning_and_exceeded():
    """TokenBudgetMiddleware reports budget warning/error and identifies largest section."""
    builder = (
        PromptBuilder()
        .role("Senior Financial Analyst")
        .goal("audit multi-page financial transcripts")
        .context("Context paragraph " * 80, tag="financial_docs")
        .inputs(query="User question")
        .task("Step 1: Extract quarterly numbers.")
        .constraints("Use only provided documents.")
        .output_schema(LargeSchema, mode="full")
        .verify("All numbers match context.")
    )

    # Very tight max_tokens triggers ERROR and suggests reducing top token contributor
    tight_budget = TokenBudgetMiddleware(max_tokens=50, fail_on_exceed=True)
    issues = builder.use(tight_budget).validate(strict=False)

    exceeded = [i for i in issues if i.code == "TOKEN_BUDGET_EXCEEDED"]
    assert len(exceeded) == 1
    assert exceeded[0].severity == IssueSeverity.ERROR
    assert exceeded[0].suggestion is not None

    # Warning threshold triggers WARNING without ERROR
    builder_warn = (
        PromptBuilder()
        .role("Analyst")
        .task("Extract items")
        .output_format("JSON")
        .verify("Verified")
    )
    sys_tokens = tight_budget.estimate_builder_tokens(builder_warn.sections)
    warn_budget = TokenBudgetMiddleware(max_tokens=sys_tokens + 2, warn_at_ratio=0.5)
    warn_issues = builder_warn.use(warn_budget).validate(strict=False)
    assert any(i.code == "TOKEN_BUDGET_WARNING" for i in warn_issues)
    assert not any(i.code == "TOKEN_BUDGET_EXCEEDED" for i in warn_issues)


def test_token_budget_suggests_schema_compression_when_schema_dominates():
    """When output_schema is the biggest token consumer, suggest concise/tools_only mode."""
    builder = (
        PromptBuilder()
        .role("Extractor")
        .task("Extract structured fields")
        .output_schema(LargeSchema, mode="full")
        .verify("Schema matches")
    )
    mw = TokenBudgetMiddleware(max_tokens=20)
    issues = builder.use(mw).validate(strict=False)
    exceeded = [i for i in issues if i.code == "TOKEN_BUDGET_EXCEEDED"]
    assert len(exceeded) == 1
    assert exceeded[0].section == "output_schema"
    assert "tools_only" in (exceeded[0].suggestion or "")


def test_prompt_injection_guard_validates_and_hardens_prompt():
    """PromptInjectionGuardMiddleware flags un-delimited runtime inputs and injects boundary rules."""
    # Unsafe prompt: injects raw {user_bio} directly inside a context block with treat_as_data=False
    builder = (
        PromptBuilder()
        .role("Profile Summarizer")
        .inputs(user_bio="Untrusted user profile text")
        .context("Raw profile: {user_bio}", tag="system_notes", treat_as_data=False)
        .task("Summarize {user_bio} cleanly.")
        .output_format("Markdown summary")
        .verify("Summary is accurate.")
        .use(PromptInjectionGuardMiddleware())
    )

    issues = builder.validate(strict=False)
    codes = {i.code for i in issues}
    assert "UNSAFE_INPUT_PLACEMENT" in codes

    # Transform applies data-treatment and untrusted-input isolation constraint
    rendered = builder.render_system()
    assert "untrusted user data" in rendered.lower()
    transformed_sections = builder._apply_transforms()
    assert transformed_sections.context_blocks[0].treat_as_data is True


def test_model_adapter_middleware_reasoning_and_claude_modes():
    """ModelAdapterMiddleware strips CoT bloat for o1/o3/r1 and annotates Claude XML boundaries."""
    base_builder = (
        PromptBuilder()
        .role("Lead Mathematician")
        .goal("solve constraint optimization problems")
        .inputs(problem="Optimization problem text")
        .task(
            "Think step by step carefully before computing the objective.",
            "Compute optimal integer solution.",
        )
        .constraints(
            "Always show your chain of thought step by step.",
            "Return valid JSON only.",
        )
        .output_format("JSON")
        .verify("Solution satisfies constraints.")
    )

    # Reasoning adapter strips redundant CoT directives
    reasoning_builder = base_builder.use(ModelAdapterMiddleware("o3"))
    sys_reasoning = reasoning_builder.render_system()
    assert "think step by step" not in sys_reasoning.lower()
    assert "chain of thought" not in sys_reasoning.lower()
    assert "Compute optimal integer solution." in sys_reasoning
    assert reasoning_builder._apply_transforms().metadata["target_model_family"] == "reasoning"

    # Claude adapter reinforces XML output boundaries
    claude_builder = (
        PromptBuilder()
        .role("Security Auditor")
        .task("Audit code snippet")
        .output_format("JSON")
        .verify("No hallucinations.")
        .use(ModelAdapterMiddleware("claude"))
    )
    sys_claude = claude_builder.render_system()
    assert claude_builder._apply_transforms().metadata["target_model_family"] == "anthropic"
    assert "without conversational preamble" in sys_claude.lower()
