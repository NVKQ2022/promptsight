"""Command-line interface for PromptSight (`promptsight lint`, `compile`, `eval`, `generate`)."""

from promptsight.cli.app import build_parser, main

__all__ = ["main", "build_parser"]
