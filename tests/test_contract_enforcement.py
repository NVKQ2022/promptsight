"""Tests for Phase 7 engineering contract enforcement (Pillars A & B)."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, Field

from promptsight import (
    FailureModeMiddleware,
    IssueSeverity,
    MissingFailureModeRule,
    PromptBuilder,
    PromptInjectionGuardMiddleware,
)


class InvoiceRecord(BaseModel):
    vendor: str = Field(description="Vendor company name")
    total: float = Field(description="Total payable amount")


def test_few_shot_schema_consistency_rule_catches_invalid_examples():
    """Static JSON examples inconsistent with output_schema fail compile-time validation."""
    # Invalid example: missing required 'total' field and wrong type
    bad_builder = (
        PromptBuilder()
        .role("Invoice Extractor")
        .goal("extract invoice totals")
        .inputs(doc="Invoice text")
        .task("Extract vendor and total.")
        .constraints("Use only source text.")
        .output_schema(InvoiceRecord)
        .example(
            input_data="Acme Inv #10",
            output_data={"vendor": "Acme"},  # missing 'total'
        )
        .verify("All fields present.")
    )

    issues = bad_builder.validate(strict=False)
    schema_errs = [i for i in issues if i.code == "INVALID_EXAMPLE_SCHEMA"]
    assert len(schema_errs) == 1
    assert schema_errs[0].severity == IssueSeverity.ERROR

    with pytest.raises(ValueError, match="Prompt validation failed"):
        bad_builder.build(strict=True)

    # Valid example matching schema passes cleanly
    good_builder = (
        PromptBuilder()
        .role("Invoice Extractor")
        .goal("extract invoice totals")
        .inputs(doc="Invoice text")
        .task("Extract vendor and total.")
        .constraints("Use only source text.")
        .output_schema(InvoiceRecord)
        .example(
            input_data="Acme Inv #10 Total $42.50",
            output_data={"vendor": "Acme", "total": 42.5},
        )
        .verify("All fields present.")
    )
    assert [
        i for i in good_builder.validate(strict=False) if i.code == "INVALID_EXAMPLE_SCHEMA"
    ] == []


def test_arbitrary_confidence_rule_flags_uncalibrated_scores():
    """Asks like 'how confident 0-100' trigger ARBITRARY_CONFIDENCE_SCORE warning."""
    bad = (
        PromptBuilder()
        .role("Support Triager")
        .task("Classify ticket and report how confident you are from 0-100.")
        .output_format("JSON with category and confidence 0-100")
        .verify("Accurate category.")
    )
    issues = bad.validate(strict=False)
    assert any(i.code == "ARBITRARY_CONFIDENCE_SCORE" for i in issues)

    # Evidence / calibrated status passes cleanly
    good = (
        PromptBuilder()
        .role("Support Triager")
        .task("Classify ticket and cite supporting evidence; mark status as verified or uncertain.")
        .output_format("JSON with category, evidence, and verification_status")
        .verify("Evidence quote exists.")
    )
    assert not any(i.code == "ARBITRARY_CONFIDENCE_SCORE" for i in good.validate(strict=False))


def test_failure_mode_middleware_validates_and_injects_ambiguity_rules():
    """FailureModeMiddleware flags missing fallback specs and injects §14 ambiguity rules."""
    incomplete = (
        PromptBuilder()
        .role("Contract Reviewer")
        .goal("extract renewal dates")
        .inputs(contract_text="Legal contract text")
        .task("Extract renewal date and notice period.")
        .constraints("Use exact dates only.")
        .output_format("JSON")
        .verify("Dates match text.")
        .use(FailureModeMiddleware())
    )

    issues = incomplete.validate(strict=False)
    assert any(i.code == "MISSING_FAILURE_MODE" for i in issues)

    rendered = incomplete.render_system()
    assert "missing or ambiguous" in rendered.lower()
    assert "unresolved" in rendered.lower()

    # After transform (or when explicit rule provided), MissingFailureModeRule passes
    explicit = (
        PromptBuilder()
        .role("Contract Reviewer")
        .goal("extract renewal dates")
        .inputs(contract_text="Legal contract text")
        .task("Extract renewal date and notice period.")
        .constraints(
            "Use exact dates only.",
            "If a date is missing from the text, return null without guessing.",
        )
        .output_format("JSON")
        .verify("Dates match text.")
        .use_validator(MissingFailureModeRule())
    )
    assert explicit.validate(strict=False) == []


def test_injection_guard_audits_custom_user_template_boundaries():
    """PromptInjectionGuardMiddleware flags un-delimited runtime variables in custom user_template."""
    unsafe = (
        PromptBuilder()
        .role("Summarizer")
        .inputs(article="Article text")
        .task("Summarize the <article>.")
        .output_format("3 bullets")
        .verify("No outside claims.")
        .user_template("Here is the input: {article}")
        .use(PromptInjectionGuardMiddleware())
    )
    issues = unsafe.validate(strict=False)
    assert any(i.code == "UNSAFE_INPUT_PLACEMENT" and i.section == "user_template" for i in issues)

    safe = (
        PromptBuilder()
        .role("Summarizer")
        .inputs(article="Article text")
        .task("Summarize the <article>.")
        .output_format("3 bullets")
        .verify("No outside claims.")
        .user_template("<article>\n{article}\n</article>")
        .use(PromptInjectionGuardMiddleware())
    )
    assert not any(i.code == "UNSAFE_INPUT_PLACEMENT" for i in safe.validate(strict=False))
