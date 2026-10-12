"""Compiler protocol and interfaces for multi-provider prompt export."""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, runtime_checkable

from promptsight.sections import PromptSections


@runtime_checkable
class PromptCompiler(Protocol):
    """Protocol for compiling PromptSections into provider-specific payloads."""

    def compile(
        self,
        sections: PromptSections,
        user_template: Optional[str] = None,
        variables: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Compile prompt sections into provider-specific data structure."""
        ...
