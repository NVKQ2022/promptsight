"""Project configuration loader for [tool.promptsight] in pyproject.toml or promptsight.toml."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import List, Optional, Union

from pydantic import BaseModel, Field


class PromptsightConfig(BaseModel):
    """Repository-level linter and guardrail defaults."""

    strict: bool = False
    max_tokens: Optional[int] = None
    require_failure_mode: bool = False
    require_injection_guard: bool = False
    exclude: List[str] = Field(default_factory=list)


def load_config(start_path: Optional[Union[str, Path]] = None) -> PromptsightConfig:
    """Locate and load [tool.promptsight] from pyproject.toml or promptsight.toml."""
    base = Path(start_path).resolve() if start_path else Path.cwd().resolve()
    if base.is_file():
        base = base.parent

    for directory in (base, *base.parents):
        promptsight_toml = directory / "promptsight.toml"
        if promptsight_toml.is_file():
            data = tomllib.loads(promptsight_toml.read_text(encoding="utf-8"))
            section = data.get("promptsight", data)
            if isinstance(section, dict):
                return PromptsightConfig.model_validate(section)

        pyproject_toml = directory / "pyproject.toml"
        if pyproject_toml.is_file():
            data = tomllib.loads(pyproject_toml.read_text(encoding="utf-8"))
            tool_section = data.get("tool", {})
            if isinstance(tool_section, dict) and "promptsight" in tool_section:
                ps_section = tool_section["promptsight"]
                if isinstance(ps_section, dict):
                    return PromptsightConfig.model_validate(ps_section)

    return PromptsightConfig()
