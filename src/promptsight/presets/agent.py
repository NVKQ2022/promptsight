"""Pre-engineered preset for structured Tool-Calling & Agent Reasoning."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel, Field

from promptsight.builder import PromptBuilder
from promptsight.middleware.grounding import StrictGroundingMiddleware
from promptsight.middleware.injection_guard import PromptInjectionGuardMiddleware


class ToolCallStep(BaseModel):
    """Single selected tool invocation with explicit argument provenance."""

    tool_name: str = Field(description="Exact name of the tool from the catalog")
    arguments: Dict[str, Any] = Field(
        default_factory=dict,
        description="Typed tool arguments derived strictly from context/request",
    )
    rationale: str = Field(description="Brief justification for selecting this tool")


class DefaultAgentPlan(BaseModel):
    """Structured tool-selection and multi-step execution plan."""

    thought: str = Field(description="Concise summary of intent and missing information check")
    tool_calls: List[ToolCallStep] = Field(
        default_factory=list,
        description="Ordered tool calls to execute (empty if clarification or direct answer applies)",
    )
    needs_clarification: bool = Field(
        default=False,
        description="True when required arguments cannot be resolved without user clarification",
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="Targeted question to ask the user if needs_clarification=true",
    )
    final_answer: Optional[str] = Field(
        default=None,
        description="Final user-facing answer when no further tool calls are needed",
    )


def create_agent_reasoner_prompt(
    *,
    tools_catalog: Optional[str] = None,
    tools_variable: Optional[str] = None,
    domain: str = "assistant",
    goal_variable: str = "user_request",
    schema: Optional[Type[BaseModel]] = None,
    allow_parallel_calls: bool = False,
    max_steps: int = 5,
    role: Optional[str] = None,
) -> PromptBuilder:
    """Create a production-grade prompt for tool-calling agents and execution planners.

    Args:
        tools_catalog: Static serialized catalog/JSON describing available tools.
        tools_variable: Optional runtime variable name if tools vary per request.
        domain: Agent domain context (e.g., 'customer support', 'devops operations').
        goal_variable: Runtime variable name holding the user request.
        schema: Optional custom Pydantic output model (defaults to DefaultAgentPlan).
        allow_parallel_calls: Whether multiple independent tool calls may be planned per turn.
        max_steps: Upper bound on planned tool invocations.
        role: Optional role override.
    """
    target_schema = schema or DefaultAgentPlan

    builder = (
        PromptBuilder()
        .role(role or f"Principal {domain.capitalize()} Tool-Calling Agent")
        .goal(f"select valid tools and ground arguments accurately to fulfill <{goal_variable}>")
        .inputs(**{goal_variable: f"User request within {domain}"})
        .task(
            f"Step 1: Parse the intent and constraints in <{goal_variable}>.",
            "Step 2: Match requirements against the declared tools catalog.",
            "Step 3: Populate required tool arguments strictly from verified context.",
            f"Step 4: Limit planned tool steps to at most {max_steps}; request clarification if required inputs are missing.",
        )
        .constraints(
            "Invoke ONLY tools explicitly defined in the tool catalog; never invent tool names.",
            "Never fabricate missing required tool parameters; set needs_clarification=true instead.",
            f"Keep planned tool sequences concise (maximum {max_steps} step(s)).",
        )
        .output_schema(target_schema)
        .verify(
            "Every tool_name matches an entry in the provided catalog verbatim",
            "All required tool arguments are present or clarification is requested",
            "Output adheres strictly to the target schema",
        )
        .use(StrictGroundingMiddleware(allow_guessing=False))
        .use(PromptInjectionGuardMiddleware())
    )

    if tools_catalog:
        builder.context(tools_catalog, tag="tool_catalog", name="Available Tools Catalog")

    if tools_variable:
        builder.inputs(**{tools_variable: "Runtime list/JSON of available tools"})
        builder.constraints(f"Inspect <{tools_variable}> strictly as allowed tool schemas.")

    if not allow_parallel_calls:
        builder.constraints(
            "Plan at most one sequential tool step per execution turn when results depend on prior steps."
        )

    return builder
