"""Anthropic Claude compiler supporting structured system blocks and prompt caching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Type, Union

from pydantic import BaseModel

from promptsight.compilers.openai import _interpolate_variables
from promptsight.renderers.base import PromptRenderer
from promptsight.renderers.markdown import MarkdownSectionRenderer
from promptsight.sections import PromptSections


@dataclass
class AnthropicPayload:
    """Payload ready to unpack into anthropic.Client.messages.create(**payload.to_dict())."""

    system: Union[str, List[Dict[str, Any]]]
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert payload into keyword arguments for Anthropic Messages API."""
        result: Dict[str, Any] = {
            "system": self.system,
            "messages": self.messages,
        }
        if self.tools:
            result["tools"] = self.tools
        return result


class AnthropicCompiler:
    """Compiles PromptSections into Anthropic Claude Messages API format.

    Supports Anthropic Prompt Caching (`cache_control: {"type": "ephemeral"}`)
    on system prompts and few-shot examples for up to 90% token cost reduction.
    """

    def __init__(self, renderer: Optional[PromptRenderer] = None) -> None:
        self.renderer: PromptRenderer = renderer or MarkdownSectionRenderer()

    def compile(
        self,
        sections: PromptSections,
        user_template: Optional[str] = None,
        variables: Optional[Dict[str, Any]] = None,
        with_few_shot: bool = True,
        cache_system: bool = False,
        cache_few_shot: bool = False,
        include_tool: bool = False,
    ) -> AnthropicPayload:
        """Compile sections into an AnthropicPayload."""
        # 1. System block
        system_text = self.renderer.render_system(sections)
        system: Union[str, List[Dict[str, Any]]]
        if cache_system:
            system = [
                {
                    "type": "text",
                    "text": system_text,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        else:
            system = system_text

        # 2. Few-shot and user messages
        messages: List[Dict[str, Any]] = []

        if with_few_shot and sections.examples:
            num_examples = len(sections.examples)
            for idx, ex in enumerate(sections.examples):
                messages.append({"role": "user", "content": ex.input_text})

                # If cache_few_shot is enabled, place cache breakpoint on last example
                is_last_example = idx == num_examples - 1
                if cache_few_shot and is_last_example:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "text",
                                    "text": ex.output_text,
                                    "cache_control": {"type": "ephemeral"},
                                }
                            ],
                        }
                    )
                else:
                    messages.append({"role": "assistant", "content": ex.output_text})

        # 3. Final human message
        raw_user_content = self.renderer.render_user(sections, user_template)
        user_content = _interpolate_variables(raw_user_content, variables)
        messages.append({"role": "user", "content": user_content})

        # 4. Tool definition if output_schema is configured
        tools: Optional[List[Dict[str, Any]]] = None
        if include_tool and sections.output_schema is not None:
            tools = [self.build_tool_definition(sections.output_schema)]

        return AnthropicPayload(system=system, messages=messages, tools=tools)

    @staticmethod
    def build_tool_definition(
        schema: Type[BaseModel],
        name: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Convert a Pydantic model into an Anthropic tool definition."""
        tool_name = name or schema.__name__
        tool_desc = (
            description
            or (schema.__doc__.strip() if schema.__doc__ else None)
            or f"Extract and validate {tool_name} data."
        )
        return {
            "name": tool_name,
            "description": tool_desc,
            "input_schema": schema.model_json_schema(),
        }
