"""Tests for multi-provider prompt compilers (OpenAI, Anthropic, Raw text)."""

import pytest
from pydantic import BaseModel, Field

from promptsight import (
    AnthropicCompiler,
    AnthropicPayload,
    OpenAICompiler,
    PromptBuilder,
    RawTextCompiler,
)


class UserProfile(BaseModel):
    """User profile model extracted from bio text."""

    name: str = Field(description="Full name of user")
    age: int = Field(description="Age in years")
    interests: list[str] = Field(default_factory=list, description="Hobbies")


def test_openai_compiler_messages_and_interpolation():
    """Verify OpenAICompiler produces standard chat messages with variable interpolation."""
    builder = (
        PromptBuilder()
        .role("Data Analyst")
        .goal("parse bio text into structured profile")
        .inputs("bio_text")
        .task("Extract user attributes strictly according to the schema.")
        .constraints("Do not hallucinate missing fields.")
        .example(
            input_data={"bio_text": "Alice is a 28 year old painter."},
            output_data={"name": "Alice", "age": 28, "interests": ["painter"]},
        )
    )

    messages = builder.to_messages(variables={"bio_text": "Bob is 32 and loves hiking."})

    # Expected: system message, 1 human example, 1 ai example, 1 final human message
    assert len(messages) == 4
    assert messages[0]["role"] == "system"
    assert "Data Analyst" in messages[0]["content"]

    assert messages[1]["role"] == "user"
    assert "Alice" in messages[1]["content"]

    assert messages[2]["role"] == "assistant"
    assert "Alice" in messages[2]["content"]

    assert messages[3]["role"] == "user"
    assert "Bob is 32 and loves hiking." in messages[3]["content"]


def test_openai_tool_definition():
    """Verify tool definition generation for OpenAI function calling."""
    builder = PromptBuilder().role("Parser").task("Parse user data").output_schema(UserProfile)

    tool = builder.to_openai_tool(name="extract_user_profile")
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "extract_user_profile"
    assert "User profile model" in tool["function"]["description"]
    assert "properties" in tool["function"]["parameters"]
    assert "name" in tool["function"]["parameters"]["properties"]

    # Calling tool generation without schema must raise ValueError
    no_schema_builder = PromptBuilder().role("Parser").task("Parse")
    with pytest.raises(ValueError, match="output_schema is not set"):
        no_schema_builder.to_openai_tool()


def test_anthropic_compiler_with_prompt_caching():
    """Verify AnthropicCompiler generates valid payload and prompt caching breakpoints."""
    builder = (
        PromptBuilder()
        .role("Financial Auditor")
        .goal("audit corporate tax records")
        .task("Check expenses against compliance thresholds.")
        .example("Input 1", "Output 1")
        .example("Input 2", "Output 2")
        .output_schema(UserProfile)
    )

    # 1. Standard compilation without caching
    payload = builder.to_anthropic(include_tool=True)
    assert isinstance(payload, AnthropicPayload)
    assert isinstance(payload.system, str)
    assert "Financial Auditor" in payload.system
    assert len(payload.messages) == 5  # 2 pairs of few shots + 1 final human
    assert payload.tools is not None
    assert payload.tools[0]["name"] == "UserProfile"
    assert "input_schema" in payload.tools[0]

    # Verify to_dict() unpacks cleanly
    d = payload.to_dict()
    assert "system" in d and "messages" in d and "tools" in d

    # 2. Compilation with Anthropic Prompt Caching enabled
    cached_payload = builder.to_anthropic(
        cache_system=True,
        cache_few_shot=True,
    )

    # System must be structured list of blocks with cache_control
    assert isinstance(cached_payload.system, list)
    assert cached_payload.system[0]["type"] == "text"
    assert cached_payload.system[0]["cache_control"] == {"type": "ephemeral"}

    # Last few-shot assistant message (index 3) must have cache_control block
    # messages[0]=user1, messages[1]=assistant1, messages[2]=user2, messages[3]=assistant2, messages[4]=final user
    assistant_2 = cached_payload.messages[3]
    assert assistant_2["role"] == "assistant"
    assert isinstance(assistant_2["content"], list)
    assert assistant_2["content"][0]["cache_control"] == {"type": "ephemeral"}

    # First assistant message should NOT have cache_control
    assistant_1 = cached_payload.messages[1]
    assert assistant_1["role"] == "assistant"
    assert isinstance(assistant_1["content"], str)


def test_anthropic_tool_definition():
    """Verify tool definition generation for Anthropic Claude."""
    builder = PromptBuilder().role("Parser").task("Parse data").output_schema(UserProfile)

    tool = builder.to_anthropic_tool(name="parse_profile")
    assert tool["name"] == "parse_profile"
    assert "input_schema" in tool
    assert "name" in tool["input_schema"]["properties"]

    no_schema_builder = PromptBuilder().role("Parser").task("Parse")
    with pytest.raises(ValueError, match="output_schema is not set"):
        no_schema_builder.to_anthropic_tool()


def test_raw_text_compiler():
    """Verify RawTextCompiler renders unified single prompt string."""
    builder = (
        PromptBuilder()
        .role("Senior Translator")
        .goal("translate technical documentation")
        .inputs("source_text")
        .task("Translate source text into Vietnamese preserving markdown tags.")
        .example("Hello world", "Xin chào thế giới")
    )

    raw_output = builder.to_raw(variables={"source_text": "Deploy to production."})
    assert "Senior Translator" in raw_output
    assert "### Examples" in raw_output
    assert "Xin chào thế giới" in raw_output
    assert "### Current Task & Input" in raw_output
    assert "Deploy to production." in raw_output


def test_compilers_backward_compatibility_promptwright_shim():
    """Verify backward compatibility shim allows importing compilers via promptwright."""
    from promptwright import (
        AnthropicCompiler as PWAnthropicCompiler,
    )
    from promptwright import (
        OpenAICompiler as PWOpenAICompiler,
    )
    from promptwright import (
        RawTextCompiler as PWRawTextCompiler,
    )

    assert PWAnthropicCompiler is AnthropicCompiler
    assert PWOpenAICompiler is OpenAICompiler
    assert PWRawTextCompiler is RawTextCompiler
