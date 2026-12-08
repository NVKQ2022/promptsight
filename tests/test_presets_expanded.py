"""Tests for expanded presets: RAG, Agent Tool Reasoner, and Data Cleansing."""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from promptsight import (
    DefaultAgentPlan,
    DefaultRAGResult,
    create_agent_reasoner_prompt,
    create_data_cleansing_prompt,
    create_rag_prompt,
)


class CleanCustomerRecord(BaseModel):
    full_name: str = Field(description="Normalized Title Case full name")
    email: str = Field(description="Lowercase validated email")
    signup_date: str | None = Field(default=None, description="ISO-8601 date YYYY-MM-DD")


def test_rag_preset_enforces_grounding_and_citations():
    """create_rag_prompt compiles cleanly with grounding, citations, and fallback rules."""
    builder = create_rag_prompt(
        domain="enterprise HR policies",
        context_variable="retrieved_docs",
        question_variable="employee_question",
        require_citations=True,
    )

    # Zero anti-pattern issues in strict mode
    issues = builder.validate(strict=False)
    assert issues == []

    rendered_system = builder.render_system()
    assert "retrieved_docs" in rendered_system
    assert "employee_question" in rendered_system
    assert "citation" in rendered_system.lower() or "cite" in rendered_system.lower()
    assert builder.sections.output_schema is DefaultRAGResult

    prompt = builder.build(strict=True)
    msgs = prompt.format_messages(
        retrieved_docs="[doc_1] Vacation policy is 20 days/year.",
        employee_question="How many vacation days do I get?",
    )
    assert "<retrieved_docs>" in msgs[-1].content
    assert "<employee_question>" in msgs[-1].content


def test_agent_reasoner_preset_with_tool_catalog():
    """create_agent_reasoner_prompt includes catalog constraints and validates cleanly."""
    catalog = json.dumps(
        [
            {"name": "search_orders", "args": {"order_id": "string"}},
            {"name": "issue_refund", "args": {"order_id": "string", "amount": "float"}},
        ]
    )

    builder = create_agent_reasoner_prompt(
        tools_catalog=catalog,
        domain="ecommerce customer operations",
        max_steps=4,
    )

    assert builder.validate(strict=False) == []
    assert builder.sections.output_schema is DefaultAgentPlan

    system_text = builder.render_system()
    assert "<tool_catalog>" in system_text
    assert "search_orders" in system_text
    assert "4" in system_text
    # Ensure JSON curly braces in tool catalog are escaped properly for LangChain f-string build()
    prompt = builder.build(strict=True)
    msgs = prompt.format_messages(user_request="Refund order #123 for $25")
    assert "Refund order #123 for $25" in msgs[-1].content


def test_data_cleansing_preset_normalizes_messy_inputs():
    """create_data_cleansing_prompt binds Pydantic schema with normalization rules and grounding."""
    builder = create_data_cleansing_prompt(
        schema=CleanCustomerRecord,
        domain="legacy CRM exports",
        input_variable="raw_csv_row",
        normalization_rules=[
            "Trim whitespace and normalize names to Title Case.",
            "Lowercase all email addresses.",
            "Convert dates to YYYY-MM-DD ISO-8601 format.",
        ],
    )

    assert builder.validate(strict=False) == []
    assert builder.sections.output_schema is CleanCustomerRecord

    system_text = builder.render_system()
    assert "Title Case" in system_text
    assert "ISO-8601" in system_text
    assert "null" in system_text.lower()
    prompt = builder.build(strict=True)
    msgs = prompt.format_messages(raw_csv_row="  JANE DOE , JANE@EXAMPLE.COM , N/A ")
    assert "<raw_csv_row>" in msgs[-1].content
