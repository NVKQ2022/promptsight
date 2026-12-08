"""Pre-engineered preset for grounded Retrieval-Augmented Generation (RAG) Q&A."""

from __future__ import annotations

from typing import List, Optional, Type

from pydantic import BaseModel, Field

from promptsight.builder import PromptBuilder
from promptsight.middleware.grounding import StrictGroundingMiddleware
from promptsight.middleware.injection_guard import PromptInjectionGuardMiddleware


class DefaultRAGResult(BaseModel):
    """Structured RAG response enforcing grounded citations and abstention."""

    answer: str = Field(
        description="Final answer grounded strictly in retrieved context, or refusal message when unsupported"
    )
    citations: List[str] = Field(
        default_factory=list,
        description="Source identifiers or exact document quotes supporting each claim",
    )
    insufficient_context: bool = Field(
        default=False,
        description="True if retrieved context lacked sufficient facts to answer reliably",
    )


def create_rag_prompt(
    *,
    domain: str = "knowledge base",
    context_variable: str = "retrieved_documents",
    question_variable: str = "question",
    schema: Optional[Type[BaseModel]] = None,
    require_citations: bool = True,
    fallback_message: str = "I do not have enough information in the provided context to answer this question.",
    role: Optional[str] = None,
) -> PromptBuilder:
    """Create a production-hardened RAG prompt with grounding, citation, and refusal rules.

    Args:
        domain: Knowledge domain description (e.g., 'product documentation', 'HR policies').
        context_variable: Runtime variable holding retrieved passages.
        question_variable: Runtime variable holding the user question.
        schema: Optional custom Pydantic output model (defaults to DefaultRAGResult).
        require_citations: If True, mandates source citations for every factual claim.
        fallback_message: Exact refusal message when retrieved context lacks the answer.
        role: Optional role override.
    """
    target_schema = schema or DefaultRAGResult

    builder = (
        PromptBuilder()
        .role(role or f"Grounded {domain.capitalize()} Research Assistant")
        .goal(f"answer user questions using exclusively facts verified inside <{context_variable}>")
        .inputs(
            **{
                context_variable: f"Authoritative retrieved {domain} passages",
                question_variable: "End-user question to answer",
            }
        )
        .task(
            f"Step 1: Read all retrieved passages inside <{context_variable}>.",
            f"Step 2: Locate passages relevant to <{question_variable}>.",
            "Step 3: Synthesize a direct answer backed solely by verified evidence.",
            f"Step 4: If evidence is missing or ambiguous, respond with: '{fallback_message}' and mark insufficient_context=true.",
        )
        .constraints(
            f"Base every statement strictly on <{context_variable}>.",
            "Never extrapolate, assume, or import outside knowledge beyond the provided passages.",
            f"If the retrieved text does not contain the answer, respond with: '{fallback_message}'.",
        )
        .output_schema(target_schema)
        .verify(
            f"Every factual claim is directly supported by <{context_variable}>",
            "Refusal behavior triggers cleanly when context is insufficient",
            "Output matches the required schema",
        )
        .use(StrictGroundingMiddleware(allow_guessing=False))
        .use(PromptInjectionGuardMiddleware())
    )

    if require_citations:
        builder.constraints(
            "Cite explicit source IDs or verbatim document excerpts for every claim."
        )
        builder.verify("All claims include matching citations from retrieved passages")

    return builder
