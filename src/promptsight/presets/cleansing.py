"""Pre-engineered preset for Data Normalization, Cleaning, and Schema Repair."""

from __future__ import annotations

from typing import List, Optional, Type

from pydantic import BaseModel

from promptsight.builder import PromptBuilder
from promptsight.middleware.grounding import StrictGroundingMiddleware
from promptsight.middleware.injection_guard import PromptInjectionGuardMiddleware


def create_data_cleansing_prompt(
    schema: Type[BaseModel],
    *,
    domain: str = "legacy records",
    input_variable: str = "raw_data",
    normalization_rules: Optional[List[str]] = None,
    strict_null_on_invalid: bool = True,
    role: Optional[str] = None,
) -> PromptBuilder:
    """Create a hardened prompt for cleaning, normalizing, and repairing messy data.

    Args:
        schema: Target Pydantic model representing the cleaned record structure.
        domain: Data domain description (e.g., 'CRM exports', 'medical logs').
        input_variable: Runtime template variable containing raw uncleaned text/JSON/CSV.
        normalization_rules: Explicit formatting/standardization rules (dates, casing, currencies).
        strict_null_on_invalid: If True, coerces malformed/unrecoverable optional values to null.
        role: Optional role override.
    """
    builder = (
        PromptBuilder()
        .role(role or f"Senior {domain.capitalize()} Data Quality & Normalization Engineer")
        .goal(
            f"transform noisy {domain} from <{input_variable}> into clean records matching the target schema"
        )
        .inputs(**{input_variable: f"Messy or unnormalized {domain} record"})
        .task(
            f"Step 1: Parse the raw payload delimited inside <{input_variable}>.",
            "Step 2: Repair formatting inconsistencies (whitespace, casing, delimiters, units) per rules.",
            "Step 3: Map normalized values into the exact target Pydantic schema.",
            "Step 4: Validate types and verify zero fabricated values were introduced.",
        )
        .constraints(
            f"Preserve factual integrity: derive values exclusively from <{input_variable}>.",
            "Do not invent synthetic values or impute missing numbers silently.",
        )
        .output_schema(schema)
        .verify(
            "Every normalized field traces back to the original raw payload",
            "Formatting rules (casing, dates, units) are consistently applied",
            "Target schema validation succeeds cleanly",
        )
        .use(StrictGroundingMiddleware(allow_guessing=False))
        .use(PromptInjectionGuardMiddleware())
    )

    if normalization_rules:
        builder.constraints(*normalization_rules)

    if strict_null_on_invalid:
        builder.constraints(
            "When an optional field is corrupted, unparseable, or sentinel-empty (e.g. 'N/A', '-'), output null."
        )

    return builder
