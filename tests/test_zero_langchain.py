"""Tests verifying core PromptSight workflows execute cleanly without langchain-core."""

from __future__ import annotations

import subprocess
import sys


def test_core_and_compilers_work_without_langchain_core():
    """Verify import promptsight, YAML PromptSpec, presets, and multi-provider compile need no langchain-core."""
    script = """
import builtins
import importlib
import sys

real_import = builtins.__import__

def block_langchain(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "langchain_core" or name.startswith("langchain_core."):
        raise ImportError(f"Blocked optional dependency: {name}")
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = block_langchain
for mod in list(sys.modules):
    if mod.startswith(("promptsight", "langchain_core")):
        sys.modules.pop(mod, None)

from pydantic import BaseModel
import promptsight
from promptsight import (
    PromptBuilder,
    FailureModeMiddleware,
    create_rag_prompt,
)
from promptsight.cli import main as cli_main

class Item(BaseModel):
    name: str

# 1. Core builder + middleware + YAML roundtrip + multi-provider exports
builder = (
    PromptBuilder()
    .role("Senior Engineer")
    .goal("extract items")
    .inputs(raw="Raw input")
    .task("Step 1: Extract <raw>.")
    .constraints("If missing, return null.")
    .output_schema(Item, mode="concise")
    .verify("Fields match source.")
    .use(FailureModeMiddleware())
)

builder.validate(strict=True)
yaml_text = builder.to_yaml(name="NoLangChainDemo")
restored = PromptBuilder.from_yaml(yaml_text, schema=Item, strict=True)
msgs = restored.to_messages(variables={"raw": "hello"})
anth = restored.to_anthropic(variables={"raw": "hello"}, cache_system=True)
raw_str = restored.to_raw(variables={"raw": "hello"})

assert len(msgs) >= 2
assert isinstance(anth.system, list)
assert "Senior Engineer" in raw_str

# 2. Presets work without langchain-core
rag = create_rag_prompt()
assert rag.validate(strict=False) == []
assert len(rag.to_messages(variables={"retrieved_documents": "doc", "question": "q?"})) == 2

# 3. Calling .build() raises helpful ImportError referencing promptsight[langchain]
try:
    builder.build()
    raise AssertionError("Expected ImportError when calling .build() without langchain-core")
except ImportError as exc:
    assert "promptsight[langchain]" in str(exc) or "langchain-core" in str(exc)

# 4. CLI --version works without langchain-core
try:
    cli_main(["--version"])
except SystemExit as exit_exc:
    assert exit_exc.code == 0
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
