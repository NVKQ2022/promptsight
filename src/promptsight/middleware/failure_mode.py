"""Failure-mode and ambiguity handling middleware (PromtEngineering.md §14)."""

from __future__ import annotations

from typing import List

from promptsight.middleware.base import BaseMiddleware, ValidationIssue
from promptsight.middleware.rules import MissingFailureModeRule
from promptsight.sections import PromptSections

_MISSING_AND_AMBIGUITY_RULE = (
    "If required information is missing or ambiguous, identify the gap, do not invent values, "
    "and mark the affected field or outcome as unresolved/null."
)

_VERIFICATION_STATUS_RULE = "When uncertainty exists, cite supporting evidence or mark the outcome as verified, uncertain, or unsupported."


class FailureModeMiddleware(BaseMiddleware):
    """Validates and enforces explicit missing-data and ambiguity fallback behavior (§14)."""

    def __init__(self, *, strict: bool = False, require_evidence_rule: bool = True) -> None:
        self.strict = strict
        self.require_evidence_rule = require_evidence_rule
        self._rule = MissingFailureModeRule(strict=strict)

    def validate(self, sections: PromptSections) -> List[ValidationIssue]:
        return self._rule.evaluate(sections)

    def transform(self, sections: PromptSections) -> PromptSections:
        new_constraints = list(sections.constraints)
        corpus = "\n".join(new_constraints).lower()

        if "missing or ambiguous" not in corpus and "unresolved" not in corpus:
            new_constraints.append(_MISSING_AND_AMBIGUITY_RULE)

        if self.require_evidence_rule and "uncertain" not in corpus and "unsupported" not in corpus:
            new_constraints.append(_VERIFICATION_STATUS_RULE)

        sections.constraints = new_constraints

        new_verifs = list(sections.verifications)
        if not any("missing" in v.lower() or "unresolved" in v.lower() for v in new_verifs):
            new_verifs.append(
                "Missing or ambiguous inputs are explicitly flagged without guessing."
            )
        sections.verifications = new_verifs
        return sections
