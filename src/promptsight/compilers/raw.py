"""Raw text and markdown prompt compiler for completion models and local LLMs."""

from __future__ import annotations

from typing import Any, Dict, Optional

from promptsight.compilers.openai import _interpolate_variables
from promptsight.renderers.base import PromptRenderer
from promptsight.renderers.markdown import MarkdownSectionRenderer
from promptsight.sections import PromptSections


class RawTextCompiler:
    """Compiles PromptSections into a unified raw string prompt."""

    def __init__(self, renderer: Optional[PromptRenderer] = None) -> None:
        self.renderer: PromptRenderer = renderer or MarkdownSectionRenderer()

    def compile(
        self,
        sections: PromptSections,
        user_template: Optional[str] = None,
        variables: Optional[Dict[str, Any]] = None,
        with_few_shot: bool = True,
        delimiter: str = "\n\n",
    ) -> str:
        """Render complete prompt as a single formatted text block."""
        parts = []

        # 1. System section
        system_text = self.renderer.render_system(sections)
        if system_text.strip():
            parts.append(system_text)

        # 2. Few-shot examples
        if with_few_shot and sections.examples:
            examples_text = "### Examples\n"
            for idx, ex in enumerate(sections.examples, 1):
                examples_text += (
                    f"\n#### Example {idx}\n**Input:**\n{ex.input_text}\n"
                    f"**Output:**\n{ex.output_text}\n"
                )
            parts.append(examples_text.strip())

        # 3. User section
        raw_user_content = self.renderer.render_user(sections, user_template)
        user_content = _interpolate_variables(raw_user_content, variables)
        if user_content.strip():
            parts.append(f"### Current Task & Input\n{user_content}")

        return delimiter.join(parts)
