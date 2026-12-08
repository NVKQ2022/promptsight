"""Model-family adapter middleware tailoring instructions per LLM architecture."""

from __future__ import annotations

import re
from typing import List, Literal

from promptsight.middleware.base import SectionTransformer
from promptsight.sections import PromptSections

ModelFamily = Literal["claude", "anthropic", "openai", "gpt", "reasoning", "o1", "o3", "r1"]

_COT_DIRECTIVE_PATTERN = re.compile(
    r"(?:think\s+step[- ]by[- ]step(?:\s+carefully)?|show\s+your\s+chain\s+of\s+thought(?:\s+step[- ]by[- ]step)?|reason\s+step[- ]by[- ]step\s+out\s+loud)",
    flags=re.IGNORECASE,
)

_ANTHROPIC_XML_BOUNDARY_CONSTRAINT = "Respond strictly within the defined XML/JSON output boundaries without conversational preamble."


class ModelAdapterMiddleware(SectionTransformer):
    """Adapts PromptSections formatting and directives for specific model families."""

    def __init__(self, target: ModelFamily) -> None:
        normalized = target.strip().lower()
        if normalized in ("claude", "anthropic"):
            self.family = "anthropic"
        elif normalized in ("openai", "gpt"):
            self.family = "openai"
        elif normalized in ("reasoning", "o1", "o3", "r1"):
            self.family = "reasoning"
        else:
            raise ValueError(
                f"Unsupported target model family '{target}'. "
                "Expected one of: claude, anthropic, openai, gpt, reasoning, o1, o3, r1."
            )

    def transform(self, sections: PromptSections) -> PromptSections:
        sections.metadata["target_model_family"] = self.family

        if self.family == "reasoning":
            # Reasoning models (o1/o3/r1) already reason internally; strip redundant CoT fluff.
            cleaned_tasks: List[str] = []
            for t in sections.tasks:
                if _COT_DIRECTIVE_PATTERN.search(t):
                    stripped = _COT_DIRECTIVE_PATTERN.sub("", t).strip(" .:-")
                    if stripped:
                        cleaned_tasks.append(stripped)
                else:
                    cleaned_tasks.append(t)
            sections.tasks = cleaned_tasks

            cleaned_constraints: List[str] = []
            for c in sections.constraints:
                if _COT_DIRECTIVE_PATTERN.search(c):
                    stripped = _COT_DIRECTIVE_PATTERN.sub("", c).strip(" .:-")
                    # Drop constraints that were exclusively "Always step by step"
                    if stripped and stripped.lower() not in {
                        "always",
                        "always show your",
                        "please",
                    }:
                        cleaned_constraints.append(stripped)
                else:
                    cleaned_constraints.append(c)
            sections.constraints = cleaned_constraints

        elif self.family == "anthropic":
            if not any(
                "without conversational preamble" in c.lower() for c in sections.constraints
            ):
                sections.constraints = [*sections.constraints, _ANTHROPIC_XML_BOUNDARY_CONSTRAINT]

        return sections
