"""Tests for the PromptSight CLI (lint, compile, eval, generate) and AST scanner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from promptsight.cli import main


def test_cli_lint_valid_yaml_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Valid PromptSpec YAML file exits 0 with zero errors/warnings."""
    prompt_file = tmp_path / "good_prompt.yaml"
    prompt_file.write_text(
        """
version: "1.0"
name: "InvoiceExtractor"
role: "Senior Financial Auditor"
goal: "extract invoice line items accurately"
inputs:
  invoice_text: "Raw invoice document"
tasks:
  - "Step 1: Parse header vendor and date."
  - "Step 2: Extract line items and grand total."
constraints:
  - "Extract only facts explicitly stated in invoice_text."
  - "Set missing optional fields to null."
output_format: "JSON object with vendor, total, line_items"
verifications:
  - "All extracted figures match the source text."
""",
        encoding="utf-8",
    )

    code = main(["lint", str(prompt_file), "--no-color"])
    captured = capsys.readouterr()

    assert code == 0
    assert "0 error(s), 0 warning(s)" in captured.out


def test_cli_lint_error_and_strict_warnings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Lint exits 1 on ERROR, 0 on warning-only unless --strict is passed."""
    error_file = tmp_path / "missing_task.yaml"
    error_file.write_text(
        """
version: "1.0"
role: "Tester"
output_format: "JSON"
""",
        encoding="utf-8",
    )

    assert main(["lint", str(error_file), "--no-color"]) == 1
    out = capsys.readouterr().out
    assert "MISSING_TASK" in out

    warn_file = tmp_path / "vague_task.yaml"
    warn_file.write_text(
        """
version: "1.0"
role: "Senior QA Engineer"
goal: "verify api behavior"
tasks:
  - "Handle and process the incoming API payloads"
constraints:
  - "Return valid JSON only."
output_format: "JSON"
verifications:
  - "Output schema is satisfied."
""",
        encoding="utf-8",
    )

    # Non-strict mode: warnings do not fail
    assert main(["lint", str(warn_file), "--no-color"]) == 0
    out_warn = capsys.readouterr().out
    assert "VAGUE_VERB" in out_warn

    # Strict mode: warnings fail with exit code 1
    assert main(["lint", str(warn_file), "--strict", "--no-color"]) == 1


def test_cli_lint_python_ast_never_executes_user_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """AST scanner extracts fluent PromptBuilder calls without executing Python module."""
    py_file = tmp_path / "prompts.py"
    py_file.write_text(
        """
raise RuntimeError("AST scanner must NOT execute this module!")

from promptsight import PromptBuilder

my_prompt = (
    PromptBuilder()
    .role("an expert")
    .task("Handle the incoming data")
)
""",
        encoding="utf-8",
    )

    code = main(["lint", str(py_file), "--strict", "--format", "json"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert code == 1
    issue_codes = {item["code"] for item in payload["issues"]}
    assert "DECORATIVE_ROLE" in issue_codes
    assert "VAGUE_VERB" in issue_codes
    assert "MISSING_OUTPUT_FORMAT" in issue_codes


def test_cli_lint_skips_bare_imperative_builder_constructor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Imperative `builder = PromptBuilder()` without fluent chain is skipped cleanly."""
    py_file = tmp_path / "factory.py"
    py_file.write_text(
        """
from promptsight import PromptBuilder

def make_prompt(role: str, task: str) -> PromptBuilder:
    builder = PromptBuilder()
    builder.role(role)
    builder.task(task)
    return builder
""",
        encoding="utf-8",
    )

    code = main(["lint", str(py_file), "--format", "json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["prompts_found"] == 0
    assert payload["issues"] == []


def test_cli_lint_skips_unrelated_yaml_in_directory_scan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Directory scan ignores non-PromptSpec files like GitHub workflows or golden sets."""
    workflow = tmp_path / "ci.yml"
    workflow.write_text(
        "name: CI\non: [push]\njobs:\n  test:\n    runs-on: ubuntu-latest\n",
        encoding="utf-8",
    )
    golden = tmp_path / "golden_set.json"
    golden.write_text(
        json.dumps([{"id": "1", "input": {"x": 1}, "expected": {"y": 2}}]),
        encoding="utf-8",
    )

    code = main(["lint", str(tmp_path), "--format", "json"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["prompts_found"] == 0
    assert payload["issues"] == []


def test_cli_compile_targets(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Compile command exports spec to openai, anthropic (cached), and raw formats."""
    spec_file = tmp_path / "prompt.yaml"
    spec_file.write_text(
        """
version: "1.0"
role: "Security Auditor"
goal: "review python snippets"
inputs:
  code: "Python source snippet"
tasks:
  - "Step 1: Inspect AST for dangerous sinks."
constraints:
  - "Report only verifiable flaws."
output_format: "JSON"
examples:
  - input: "eval(x)"
    output: '{"issue": "CWE-95"}'
verifications:
  - "Line references are verified."
""",
        encoding="utf-8",
    )

    # OpenAI target
    rc = main(
        [
            "compile",
            str(spec_file),
            "--target",
            "openai",
            "--vars",
            '{"code": "exec(data)"}',
        ]
    )
    assert rc == 0
    messages = json.loads(capsys.readouterr().out)
    assert messages[0]["role"] == "system"
    assert "Security Auditor" in messages[0]["content"]
    assert messages[-1]["role"] == "user"
    assert "exec(data)" in messages[-1]["content"]

    # Anthropic cached target
    rc = main(
        [
            "compile",
            str(spec_file),
            "--target",
            "anthropic",
            "--cache-system",
            "--cache-few-shot",
        ]
    )
    assert rc == 0
    anth = json.loads(capsys.readouterr().out)
    assert isinstance(anth["system"], list)
    assert anth["system"][0]["cache_control"] == {"type": "ephemeral"}

    # Raw text output to file
    out_txt = tmp_path / "compiled.txt"
    rc = main(["compile", str(spec_file), "--target", "raw", "--output", str(out_txt)])
    assert rc == 0
    assert out_txt.exists()
    assert "Security Auditor" in out_txt.read_text(encoding="utf-8")


def test_cli_eval_and_generate_with_local_dotted_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI eval and generate work end-to-end with a custom dotted Python runnable."""
    helper_mod = tmp_path / "mock_cli_targets.py"
    helper_mod.write_text(
        """
import json
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

def build_eval_chain(builder):
    def _respond(inputs):
        text = str(inputs)
        if "hello" in text.lower():
            return {"label": "greeting"}
        return {"label": "wrong"}
    return RunnableLambda(_respond)

def get_meta_llm():
    payload = {
        "role": "Senior Support Triage Specialist",
        "goal": "categorize customer requests accurately",
        "inputs": {"ticket": "Support ticket text"},
        "tasks": ["Step 1: Read ticket.", "Step 2: Output JSON label."],
        "constraints": ["Choose only from valid labels."],
        "output_format": "JSON object with key label",
        "examples": [{"input_text": "hello", "output_text": '{"label": "greeting"}'}],
        "verifications": ["Label matches taxonomy."],
    }
    return FakeListChatModel(responses=[json.dumps(payload)])
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    prompt_file = tmp_path / "classifier.yaml"
    prompt_file.write_text(
        """
version: "1.0"
role: "Support Classifier"
goal: "classify messages"
inputs:
  text: "Input text"
tasks:
  - "Step 1: Assign label."
constraints:
  - "Use allowed labels only."
output_format: "JSON"
verifications:
  - "Label is valid."
""",
        encoding="utf-8",
    )

    dataset_file = tmp_path / "golden.json"
    dataset_file.write_text(
        json.dumps(
            [
                {"id": "c1", "input": {"text": "Hello team"}, "expected": {"label": "greeting"}},
                {"id": "c2", "input": {"text": "Server down"}, "expected": {"label": "outage"}},
            ]
        ),
        encoding="utf-8",
    )
    report_md = tmp_path / "report.md"
    report_html = tmp_path / "report.html"

    # Evaluate with concurrency=2, min-pass-rate 0.5 -> passes (1/2 = 0.5)
    rc_pass = main(
        [
            "eval",
            "--prompt",
            str(prompt_file),
            "--dataset",
            str(dataset_file),
            "--chain",
            "mock_cli_targets:build_eval_chain",
            "--concurrency",
            "2",
            "--min-pass-rate",
            "0.5",
            "--report-md",
            str(report_md),
            "--report-html",
            str(report_html),
        ]
    )
    _ = capsys.readouterr()
    assert rc_pass == 0
    assert report_md.exists()
    assert report_html.exists()
    assert "Golden Set Evaluation Report" in report_md.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in report_html.read_text(encoding="utf-8")

    # Evaluate with min-pass-rate 1.0 -> fails (exit 1)
    rc_fail = main(
        [
            "eval",
            "--prompt",
            str(prompt_file),
            "--dataset",
            str(dataset_file),
            "--chain",
            "mock_cli_targets:build_eval_chain",
            "--min-pass-rate",
            "1.0",
        ]
    )
    assert rc_fail == 1

    # Generate YAML prompt via CLI
    gen_out = tmp_path / "generated.yaml"
    rc_gen = main(
        [
            "generate",
            "Classify support tickets",
            "--chain",
            "mock_cli_targets:get_meta_llm",
            "--output",
            str(gen_out),
        ]
    )
    assert rc_gen == 0
    assert gen_out.exists()
    assert "Senior Support Triage Specialist" in gen_out.read_text(encoding="utf-8")
    sys.modules.pop("mock_cli_targets", None)
