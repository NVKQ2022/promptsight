"""Token budget estimator and cost-guardrail validator middleware."""

from __future__ import annotations

from typing import Dict, List, Optional

from promptsight.middleware.base import IssueSeverity, PromptValidator, ValidationIssue
from promptsight.renderers.base import PromptRenderer
from promptsight.renderers.markdown import MarkdownSectionRenderer
from promptsight.sections import PromptSections
from promptsight.utils.tokens import estimate_tokens

_SECTION_REMEDIATIONS: Dict[str, str] = {
    "output_schema": "Switch `.output_schema(..., mode='concise')` or `mode='tools_only'` to save schema tokens.",
    "examples": "Trim static examples or switch to a dynamic `.example_selector(...)` to retrieve only top-k examples.",
    "context": "Chunk or filter retrieved context blocks before injection.",
    "tasks": "Consolidate verbose instructions into concise numbered action steps.",
    "constraints": "Merge overlapping constraints into tight bullet points.",
    "verifications": "Keep verification checklist items short and targeted.",
    "role_goal": "Tighten role and goal descriptions to one sentence each.",
}


class TokenBudgetMiddleware(PromptValidator):
    """Estimates prompt token usage and flags budgets at risk or exceeded."""

    def __init__(
        self,
        max_tokens: int,
        *,
        warn_at_ratio: float = 0.85,
        model: Optional[str] = None,
        fail_on_exceed: bool = True,
        renderer: Optional[PromptRenderer] = None,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer.")
        self.max_tokens = max_tokens
        self.warn_at_ratio = max(0.0, min(1.0, warn_at_ratio))
        self.model = model
        self.fail_on_exceed = fail_on_exceed
        self.renderer: PromptRenderer = renderer or MarkdownSectionRenderer()

    def breakdown(self, sections: PromptSections) -> Dict[str, int]:
        """Estimate token counts broken down by individual prompt sections."""
        counts: Dict[str, int] = {
            "role_goal": estimate_tokens(
                f"{sections.role or ''} {sections.goal or ''}".strip(), model=self.model
            ),
            "context": estimate_tokens(
                "\n".join(f"<{b.tag}>{b.content}</{b.tag}>" for b in sections.context_blocks),
                model=self.model,
            ),
            "tasks": estimate_tokens("\n".join(sections.tasks), model=self.model),
            "constraints": estimate_tokens("\n".join(sections.constraints), model=self.model),
            "examples": estimate_tokens(
                "\n".join(f"{e.input_text}\n{e.output_text}" for e in sections.examples),
                model=self.model,
            ),
            "verifications": estimate_tokens("\n".join(sections.verifications), model=self.model),
        }

        if sections.output_format_text:
            counts["output_schema"] = estimate_tokens(sections.output_format_text, model=self.model)
        elif sections.output_schema is not None and sections.schema_mode != "tools_only":
            from promptsight.schemas import render_schema_format_text

            schema_txt = render_schema_format_text(
                sections.output_schema,
                mode=sections.schema_mode,
                escape_braces_for_fstring=False,
            )
            counts["output_schema"] = estimate_tokens(schema_txt, model=self.model)
        else:
            counts["output_schema"] = 0

        return counts

    def estimate_builder_tokens(self, sections: PromptSections) -> int:
        """Estimate total rendered tokens across system prompt, few-shots, and user template."""
        sys_txt = self.renderer.render_system(sections)
        usr_txt = self.renderer.render_user(sections)
        ex_txt = "\n".join(f"{e.input_text}\n{e.output_text}" for e in sections.examples)
        return estimate_tokens(f"{sys_txt}\n{ex_txt}\n{usr_txt}", model=self.model)

    def validate(self, sections: PromptSections) -> List[ValidationIssue]:
        total_tokens = self.estimate_builder_tokens(sections)
        section_counts = self.breakdown(sections)
        top_section = max(section_counts, key=lambda k: section_counts[k], default="context")
        top_tokens = section_counts.get(top_section, 0)
        remediation = _SECTION_REMEDIATIONS.get(
            top_section, "Reduce verbosity in the largest prompt section."
        )
        hint = f"Largest section: '{top_section}' (~{top_tokens} tokens). {remediation}"

        if total_tokens > self.max_tokens:
            severity = IssueSeverity.ERROR if self.fail_on_exceed else IssueSeverity.WARNING
            return [
                ValidationIssue(
                    code="TOKEN_BUDGET_EXCEEDED",
                    section=top_section,
                    message=(
                        f"Estimated prompt size (~{total_tokens} tokens) exceeds budget "
                        f"of {self.max_tokens} tokens."
                    ),
                    severity=severity,
                    suggestion=hint,
                )
            ]

        warn_threshold = int(self.max_tokens * self.warn_at_ratio)
        if total_tokens >= warn_threshold:
            return [
                ValidationIssue(
                    code="TOKEN_BUDGET_WARNING",
                    section=top_section,
                    message=(
                        f"Estimated prompt size (~{total_tokens} tokens) is nearing budget "
                        f"limit of {self.max_tokens} tokens."
                    ),
                    severity=IssueSeverity.WARNING,
                    suggestion=hint,
                )
            ]

        return []
