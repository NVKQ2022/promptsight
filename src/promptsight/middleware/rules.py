"""Individual validation rule components adhering to SRP and OCP (PromtEngineering.md §15, §22)."""

from __future__ import annotations

import json
import re
from typing import List, Protocol, runtime_checkable

from pydantic import ValidationError

from promptsight.middleware.base import IssueSeverity, ValidationIssue
from promptsight.sections import PromptSections

VAGUE_VERBS = {
    "handle",
    "deal with",
    "process",
    "work on",
    "take care of",
    "manage",
    "look at",
}

DECORATIVE_ROLES = {
    "an expert",
    "expert",
    "helpful assistant",
    "assistant",
    "ai assistant",
    "an ai",
    "ai",
}


@runtime_checkable
class ValidationRule(Protocol):
    """Protocol for single-responsibility validation rules (OCP)."""

    def evaluate(self, sections: PromptSections) -> List[ValidationIssue]: ...


class RoleAndGoalRule:
    """Evaluates role specificity and goal definition."""

    def evaluate(self, sections: PromptSections) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []
        if not sections.role and not sections.goal:
            issues.append(
                ValidationIssue(
                    code="MISSING_ROLE_AND_GOAL",
                    section="role_goal",
                    message="Neither role nor goal is specified.",
                    severity=IssueSeverity.WARNING,
                    suggestion="Specify who the model is (.role()) and the target outcome (.goal()).",
                )
            )
        elif sections.role:
            cleaned_role = sections.role.strip().lower()
            if cleaned_role in DECORATIVE_ROLES:
                issues.append(
                    ValidationIssue(
                        code="DECORATIVE_ROLE",
                        section="role",
                        message=f"Role '{sections.role}' appears decorative and adds little guidance.",
                        severity=IssueSeverity.WARNING,
                        suggestion="Use a specific domain role (e.g., 'Senior QA Engineer', 'Invoice Parser').",
                    )
                )
        return issues


class TaskClarityRule:
    """Evaluates presence of tasks and flags vague action verbs."""

    def evaluate(self, sections: PromptSections) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []
        if not sections.tasks:
            issues.append(
                ValidationIssue(
                    code="MISSING_TASK",
                    section="task",
                    message="No explicit task was specified.",
                    severity=IssueSeverity.ERROR,
                    suggestion="Add at least one clear primary task instruction via .task().",
                )
            )
        else:
            for task in sections.tasks:
                task_lower = task.lower()
                for vague in VAGUE_VERBS:
                    pattern = rf"\b{re.escape(vague)}\b"
                    if re.search(pattern, task_lower):
                        issues.append(
                            ValidationIssue(
                                code="VAGUE_VERB",
                                section="task",
                                message=f"Task uses vague verb '{vague}': \"{task}\"",
                                severity=IssueSeverity.WARNING,
                                suggestion="Replace with precise action verbs (extract, classify, compare, summarize, validate, generate).",
                            )
                        )
        return issues


class OutputFormatRule:
    """Evaluates presence of deterministic output schema or format text."""

    def evaluate(self, sections: PromptSections) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []
        if not sections.output_schema and not sections.output_format_text:
            issues.append(
                ValidationIssue(
                    code="MISSING_OUTPUT_FORMAT",
                    section="output_format",
                    message="No fixed output schema or format was defined.",
                    severity=IssueSeverity.WARNING,
                    suggestion="Provide a Pydantic model via .output_schema() or format description via .output_format().",
                )
            )
        return issues


class ConstraintsStyleRule:
    """Evaluates constraints for negative-only anti-patterns."""

    def evaluate(self, sections: PromptSections) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []
        if sections.constraints:
            negative_prefixes = ("do not", "don't", "never", "cannot")
            all_negative = all(
                c.strip().lower().startswith(negative_prefixes) for c in sections.constraints
            )
            if all_negative and len(sections.constraints) >= 2:
                issues.append(
                    ValidationIssue(
                        code="NEGATIVE_ONLY_CONSTRAINTS",
                        section="constraints",
                        message="All constraints are negative prohibitions ('do not', 'never').",
                        severity=IssueSeverity.WARNING,
                        suggestion="State desired positive behavior directly rather than relying solely on prohibitions.",
                    )
                )
        return issues


class VerificationChecklistRule:
    """Evaluates presence of self-check verification items."""

    def evaluate(self, sections: PromptSections) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []
        if not sections.verifications:
            issues.append(
                ValidationIssue(
                    code="MISSING_VERIFICATION",
                    section="verification",
                    message="No verification checklist items specified.",
                    severity=IssueSeverity.WARNING,
                    suggestion="Add a self-check checklist via .verify('item 1', 'item 2').",
                )
            )
        return issues


class FewShotSchemaConsistencyRule:
    """Validates that JSON few-shot example outputs strictly satisfy output_schema (§9, §11)."""

    def evaluate(self, sections: PromptSections) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []
        if sections.output_schema is None or not sections.examples:
            return issues

        for idx, ex in enumerate(sections.examples, start=1):
            raw = ex.output_text.strip()
            if not raw.startswith(("{", "[")):
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                issues.append(
                    ValidationIssue(
                        code="INVALID_EXAMPLE_SCHEMA",
                        section="examples",
                        message=f"Few-shot example {idx} output is malformed JSON: {exc.msg}",
                        severity=IssueSeverity.ERROR,
                        suggestion="Ensure static few-shot example output is valid JSON conforming to output_schema.",
                    )
                )
                continue

            try:
                sections.output_schema.model_validate(parsed)
            except ValidationError as exc:
                first_err = exc.errors()[0] if exc.errors() else {"loc": (), "msg": str(exc)}
                loc = ".".join(str(p) for p in first_err.get("loc", ())) or "<root>"
                issues.append(
                    ValidationIssue(
                        code="INVALID_EXAMPLE_SCHEMA",
                        section="examples",
                        message=(
                            f"Few-shot example {idx} violates output_schema '{sections.output_schema.__name__}' "
                            f"at '{loc}': {first_err.get('msg')}"
                        ),
                        severity=IssueSeverity.ERROR,
                        suggestion=(
                            f"Update example {idx} output so it validates cleanly against "
                            f"{sections.output_schema.__name__}."
                        ),
                    )
                )
        return issues


_CONFIDENCE_SCORE_PATTERN = re.compile(
    r"(?:how\s+confident|rate\s+(?:your\s+)?confidence|confidence\s*(?:score|level)?\s*(?:from\s*)?0\s*[-–to]+\s*(?:100|10|1))",
    flags=re.IGNORECASE,
)


class ArbitraryConfidenceRule:
    """Detects uncalibrated numeric confidence score asks per spec §14 & §15."""

    def evaluate(self, sections: PromptSections) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []
        corpus = "\n".join(
            [*sections.tasks, *sections.constraints, sections.output_format_text or ""]
        )
        if _CONFIDENCE_SCORE_PATTERN.search(corpus):
            if "evidence" not in corpus.lower() and "calibrat" not in corpus.lower():
                issues.append(
                    ValidationIssue(
                        code="ARBITRARY_CONFIDENCE_SCORE",
                        section="output_format",
                        message="Prompt requests an arbitrary numeric confidence score without calibration.",
                        severity=IssueSeverity.WARNING,
                        suggestion=(
                            "Ask for supporting evidence or categorical statuses "
                            "('verified', 'uncertain', 'unsupported') instead of 0-100 guesses (§14)."
                        ),
                    )
                )
        return issues


_FAILURE_MODE_KEYWORDS = (
    "missing",
    "unknown",
    "null",
    "unresolved",
    "insufficient",
    "not enough information",
    "cannot determine",
    "fallback",
    "ambiguous",
    "clarif",
    "abstain",
)


class MissingFailureModeRule:
    """Checks that prompts accepting runtime inputs define missing/ambiguous fallback rules (§14)."""

    def __init__(self, strict: bool = False) -> None:
        self.strict = strict

    def validate(self, sections: PromptSections) -> List[ValidationIssue]:
        """PromptValidator alias delegating to evaluate()."""
        return self.evaluate(sections)

    def evaluate(self, sections: PromptSections) -> List[ValidationIssue]:
        if not sections.inputs and not sections.context_blocks:
            return []

        corpus = "\n".join(
            [*sections.tasks, *sections.constraints, *sections.verifications]
        ).lower()

        if any(kw in corpus for kw in _FAILURE_MODE_KEYWORDS):
            return []

        return [
            ValidationIssue(
                code="MISSING_FAILURE_MODE",
                section="constraints",
                message=(
                    "Prompt defines inputs/context without specifying fallback behavior "
                    "for missing, incomplete, or ambiguous data."
                ),
                severity=IssueSeverity.ERROR if self.strict else IssueSeverity.WARNING,
                suggestion=(
                    "Explicitly state how missing or ambiguous inputs must be handled "
                    "(e.g. output null, mark unresolved, or request clarification)."
                ),
            )
        ]
