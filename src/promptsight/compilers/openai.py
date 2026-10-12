"""OpenAI and standard chat messages compiler (compatible with LiteLLM, Ollama, Groq, vLLM)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel

from promptsight.renderers.base import PromptRenderer
from promptsight.renderers.markdown import MarkdownSectionRenderer
from promptsight.sections import PromptSections

OpenAIMessage = Dict[str, str]


def _interpolate_variables(template: str, variables: Optional[Dict[str, Any]] = None) -> str:
    """Safely replace {variable} occurrences in template with runtime variable values."""
    if not variables:
        return template

    result = template
    for key, value in variables.items():
        # Replace unescaped {key} with value
        pattern = r"(?<!\{)\{" + re.escape(key) + r"\}(?!\})"
        result = re.sub(pattern, str(value), result)
    return result


class OpenAICompiler:
    """Compiles PromptSections into OpenAI-compatible message list:

    [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."},
        {"role": "user", "content": "..."}
    ]
    """

    def __init__(self, renderer: Optional[PromptRenderer] = None) -> None:
        self.renderer: PromptRenderer = renderer or MarkdownSectionRenderer()

    def compile(
        self,
        sections: PromptSections,
        user_template: Optional[str] = None,
        variables: Optional[Dict[str, Any]] = None,
        with_few_shot: bool = True,
    ) -> List[OpenAIMessage]:
        """Compile sections into OpenAI-compatible message dictionaries."""
        messages: List[OpenAIMessage] = []

        # 1. System message
        system_content = self.renderer.render_system(sections)
        if system_content.strip():
            messages.append({"role": "system", "content": system_content})

        # 2. Few-shot example messages
        if with_few_shot and sections.examples:
            for ex in sections.examples:
                messages.append({"role": "user", "content": ex.input_text})
                messages.append({"role": "assistant", "content": ex.output_text})

        # 3. User message
        raw_user_content = self.renderer.render_user(sections, user_template)
        user_content = _interpolate_variables(raw_user_content, variables)
        messages.append({"role": "user", "content": user_content})

        return messages

    @staticmethod
    def build_tool_definition(
        schema: Type[BaseModel],
        name: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Convert a Pydantic model into an OpenAI function tool definition."""
        tool_name = name or schema.__name__
        tool_desc = (
            description
            or (schema.__doc__.strip() if schema.__doc__ else None)
            or f"Extract and validate {tool_name} data."
        )
        return {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": tool_desc,
                "parameters": schema.model_json_schema(),
            },
        }
