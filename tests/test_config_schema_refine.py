"""Tests for [tool.promptsight] config discovery, JSON Schema generation, and CLI refine."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from promptsight.cli import main
from promptsight.spec import PromptSpec


def test_promptsight_schema_cli_and_model_json_schema(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """promptsight schema outputs valid JSON Schema matching PromptSpec."""
    schema_out = tmp_path / "prompt.schema.json"
    rc = main(["schema", "--output", str(schema_out)])
    _ = capsys.readouterr()

    assert rc == 0
    assert schema_out.is_file()
    parsed = json.loads(schema_out.read_text(encoding="utf-8"))
    assert parsed["title"] == "PromptSpec"
    assert "role" in parsed["properties"]
    assert "tasks" in parsed["properties"]
    assert parsed == PromptSpec.json_schema()


def test_pyproject_tool_promptsight_config_applies_to_lint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """[tool.promptsight] in pyproject.toml enforces strict/token_budget/failure_mode/exclude rules."""
    (tmp_path / "pyproject.toml").write_text(
        """
[tool.promptsight]
strict = true
max_tokens = 25
require_failure_mode = true
exclude = ["ignored/**"]
""",
        encoding="utf-8",
    )

    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    prompt_file = prompts_dir / "sample.yaml"
    prompt_file.write_text(
        """
version: "1.0"
role: "Support Classifier"
goal: "classify messages into tags"
inputs:
  text: "Input text"
tasks:
  - "Step 1: Classify <text> cleanly."
constraints:
  - "Pick from allowed tags only."
output_format: "JSON"
verifications:
  - "Tag is valid."
""",
        encoding="utf-8",
    )

    # Bad prompt inside excluded dir must be ignored
    ignored_dir = prompts_dir / "ignored"
    ignored_dir.mkdir()
    (ignored_dir / "bad.yaml").write_text("version: '1.0'\nrole: 'Tester'\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    code = main(["lint", "prompts", "--format", "json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 1
    assert payload["prompts_found"] == 1
    codes = {i["code"] for i in payload["issues"]}
    assert "TOKEN_BUDGET_EXCEEDED" in codes
    assert "MISSING_FAILURE_MODE" in codes


def test_cli_refine_upgrades_weak_prompt_using_detected_issues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """promptsight refine analyzes weak prompt issues and writes a hardened YAML PromptSpec."""
    helper = tmp_path / "mock_refine_llm.py"
    helper.write_text(
        """
import json
from langchain_core.language_models.fake_chat_models import FakeListChatModel

def get_llm():
    improved = {
        "role": "Senior Incident Log Analyst",
        "goal": "extract error codes and root causes strictly from supplied logs",
        "inputs": {"log": "Raw application log"},
        "tasks": [
            "Step 1: Inspect <log> for exception codes.",
            "Step 2: Extract root cause or return null when absent.",
        ],
        "constraints": [
            "Use only error lines directly present in <log>.",
            "If root cause is missing, return null instead of guessing.",
        ],
        "output_format": "JSON object with error_code and root_cause",
        "examples": [],
        "verifications": ["Every field traces directly to <log>."],
    }
    return FakeListChatModel(responses=[json.dumps(improved)])
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    weak_prompt = tmp_path / "weak.yaml"
    weak_prompt.write_text(
        """
version: "1.0"
role: "an expert"
inputs:
  log: "Raw log"
tasks:
  - "Handle the error log"
""",
        encoding="utf-8",
    )

    refined_out = tmp_path / "refined.yaml"
    rc = main(
        [
            "refine",
            str(weak_prompt),
            "--chain",
            "mock_refine_llm:get_llm",
            "--output",
            str(refined_out),
        ]
    )
    _ = capsys.readouterr()

    assert rc == 0
    assert refined_out.is_file()
    restored = PromptSpec.load(refined_out)
    assert restored.role == "Senior Incident Log Analyst"
    assert "Handle" not in " ".join(restored.tasks)
    sys.modules.pop("mock_refine_llm", None)
