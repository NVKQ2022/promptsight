"""AI Prompt Generator using an LLM to engineer prompts adhering to PromtEngineering.md (§20)."""

from __future__ import annotations

import logging
from typing import Any, Optional, cast

from promptsight._compat import require_langchain_parsers, require_langchain_prompts
from promptsight.meta.models import GeneratedPromptSpec
from promptsight.meta.prompts import META_PROMPT_SYSTEM, META_PROMPT_USER_TEMPLATE

logger = logging.getLogger(__name__)


class AIPromptGenerator:
    """Uses a LangChain LLM to design production-quality prompts from raw user tasks."""

    def __init__(self, llm: Any) -> None:
        _, PydanticOutputParser, _ = require_langchain_parsers()
        ChatPromptTemplate, _ = require_langchain_prompts()

        self.llm = llm
        self.parser = PydanticOutputParser(pydantic_object=GeneratedPromptSpec)

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", META_PROMPT_SYSTEM + "\n\n{format_instructions}"),
                ("human", META_PROMPT_USER_TEMPLATE),
            ]
        ).partial(format_instructions=self.parser.get_format_instructions())

    def generate(
        self,
        user_task: str,
        *,
        additional_context: Optional[str] = None,
    ) -> GeneratedPromptSpec:
        """Engineer a production-grade prompt from a task description.

        Args:
            user_task: Natural language description of what the user wants the prompt to do.
            additional_context: Optional domain context, rules, or schemas to embed.

        Returns:
            GeneratedPromptSpec with structured role, task, constraints, examples, and to_builder() conversion.
        """
        ctx_block = ""
        if additional_context:
            ctx_block = f"<additional_context>\n{additional_context}\n</additional_context>"

        # Strategy 1: Use native structured output if supported
        if hasattr(self.llm, "with_structured_output"):
            try:
                ChatPromptTemplate, _ = require_langchain_prompts()
                # Omit parser format_instructions when using structured output
                clean_prompt = ChatPromptTemplate.from_messages(
                    [
                        ("system", META_PROMPT_SYSTEM),
                        ("human", META_PROMPT_USER_TEMPLATE),
                    ]
                )
                chain = clean_prompt | self.llm.with_structured_output(GeneratedPromptSpec)
                result = chain.invoke(
                    {"user_task": user_task, "additional_context_block": ctx_block}
                )
                if isinstance(result, GeneratedPromptSpec):
                    return result
            except (NotImplementedError, AttributeError, ValueError) as exc:
                logger.info(
                    "Native structured output not supported or failed (%s); falling back to PydanticOutputParser.",
                    exc,
                )
            except Exception as exc:
                logger.warning(
                    "Unexpected error during structured output (%s); attempting fallback parser.",
                    exc,
                )

        # Strategy 2: Prompt + PydanticOutputParser
        chain = self.prompt_template | self.llm | self.parser
        return cast(
            GeneratedPromptSpec,
            chain.invoke({"user_task": user_task, "additional_context_block": ctx_block}),
        )

    def refine(
        self,
        prompt_source: Any,
        *,
        additional_context: Optional[str] = None,
    ) -> GeneratedPromptSpec:
        """Refactor and harden an existing PromptBuilder or PromptSpec based on lint findings (§16)."""
        from promptsight.builder import PromptBuilder
        from promptsight.middleware.rules import MissingFailureModeRule
        from promptsight.spec import PromptSpec

        if isinstance(prompt_source, PromptSpec):
            builder = prompt_source.to_builder()
            spec_yaml = prompt_source.to_yaml()
        elif isinstance(prompt_source, PromptBuilder):
            builder = prompt_source
            spec_yaml = builder.to_yaml()
        else:
            raise TypeError(f"Expected PromptBuilder or PromptSpec, got {type(prompt_source)}")

        issues = list(builder.validate(strict=False))
        issues.extend(MissingFailureModeRule().evaluate(builder.sections))
        issues_summary = (
            "\n".join(f"- [{i.code}] {i}" for i in issues)
            if issues
            else "- No critical lint issues detected; harden clarity, grounding, and edge-case rules."
        )

        context_parts = [
            "Refactor and upgrade this draft prompt specification so every detected issue is fixed.",
            f"Original Draft YAML:\n{spec_yaml}",
            f"Detected Quality Gate Issues:\n{issues_summary}",
        ]
        if additional_context:
            context_parts.append(f"Extra User Requirements:\n{additional_context}")

        task_goal = (
            builder.sections.goal or "; ".join(builder.sections.tasks) or "Refine draft prompt"
        )
        return self.generate(
            user_task=f"Refactor and harden this prompt while preserving its core objective: {task_goal}",
            additional_context="\n\n".join(context_parts),
        )


def generate_prompt_from_task(
    user_task: str,
    llm: Any,
    *,
    additional_context: Optional[str] = None,
) -> GeneratedPromptSpec:
    """Convenience function: use an LLM to engineer a prompt from a task description.

    Args:
        user_task: Natural language description of the prompt requirements.
        llm: Any LangChain chat model.
        additional_context: Optional background data or requirements.

    Returns:
        GeneratedPromptSpec with .to_builder() and .to_markdown() helpers.
    """
    generator = AIPromptGenerator(llm=llm)
    return generator.generate(user_task=user_task, additional_context=additional_context)


def refine_prompt(
    prompt_source: Any,
    llm: Any,
    *,
    additional_context: Optional[str] = None,
) -> GeneratedPromptSpec:
    """Convenience function: upgrade a PromptBuilder or PromptSpec using an LLM (§16)."""
    generator = AIPromptGenerator(llm=llm)
    return generator.refine(prompt_source=prompt_source, additional_context=additional_context)
