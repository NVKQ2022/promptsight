"""Lazy optional-dependency helpers so non-LangChain workflows have zero LangChain overhead."""

from __future__ import annotations

from typing import Any, Tuple

_INSTALL_MSG = (
    "langchain-core is required for LangChain templates, chains, and LLM-based generation/judging. "
    'Install it with: pip install "promptsight[langchain]"'
)


def require_langchain_prompts() -> Tuple[Any, Any]:
    """Lazily import ChatPromptTemplate and FewShotChatMessagePromptTemplate."""
    try:
        from langchain_core.prompts import (
            ChatPromptTemplate,
            FewShotChatMessagePromptTemplate,
        )
    except ImportError as exc:
        raise ImportError(_INSTALL_MSG) from exc
    return ChatPromptTemplate, FewShotChatMessagePromptTemplate


def require_langchain_parsers() -> Tuple[Any, Any, Any]:
    """Lazily import JsonOutputParser, PydanticOutputParser, StrOutputParser."""
    try:
        from langchain_core.output_parsers import (
            JsonOutputParser,
            PydanticOutputParser,
            StrOutputParser,
        )
    except ImportError as exc:
        raise ImportError(_INSTALL_MSG) from exc
    return JsonOutputParser, PydanticOutputParser, StrOutputParser
