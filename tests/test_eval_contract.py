"""Tests for Phase 7 Pillar C: edge-case coverage, regression diffing, and LLM-as-Judge."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from promptsight import (
    DEFAULT_EDGE_CASE_CATEGORIES,
    GoldenSet,
    GoldenSetReport,
    GoldenTestCase,
    LLMJudgeEvaluator,
    PromptBuilder,
    build_edge_case_skeleton,
)
from promptsight.cli import main


def test_edge_case_coverage_report_and_skeleton_generator(tmp_path: Path):
    """GoldenSet.coverage_report audits 5 edge-case dimensions and skeleton covers all 5."""
    # Happy-path-only golden set has low coverage (20%)
    happy_only = GoldenSet.from_list(
        [{"id": "c1", "input": {"doc": "hi"}, "expected": {"ok": True}, "tags": ["normal"]}],
        name="happy_only",
    )
    cov_low = happy_only.coverage_report()
    assert cov_low.covered_categories == ["normal"]
    assert len(cov_low.missing_categories) == 4
    assert cov_low.coverage_ratio == 0.2
    assert "missing_info" in cov_low.missing_categories

    # Skeleton built from PromptBuilder pre-populates runtime inputs and 5 edge categories
    builder = (
        PromptBuilder()
        .role("Invoice Extractor")
        .inputs(invoice_text="Raw invoice text", currency_hint="Default currency")
        .task("Extract invoice totals.")
        .constraints("If missing, set to null.")
        .output_format("JSON")
        .verify("Totals grounded.")
    )
    skeleton = build_edge_case_skeleton(builder, name="invoice_edge_suite")
    cov_full = skeleton.coverage_report()
    assert cov_full.coverage_ratio == 1.0
    assert cov_full.missing_categories == []
    assert set(cov_full.covered_categories) == set(DEFAULT_EDGE_CASE_CATEGORIES)
    assert all("invoice_text" in c.input_variables for c in skeleton.cases)

    # Save & reload GoldenSet roundtrip
    out_yaml = tmp_path / "golden.yaml"
    skeleton.to_file(out_yaml)
    reloaded = GoldenSet.from_file(out_yaml)
    assert len(reloaded.cases) == 5
    assert reloaded.coverage_report().coverage_ratio == 1.0


def test_baseline_regression_diff_and_json_reload(tmp_path: Path):
    """GoldenSetReport.diff detects regressions, fixes, and score/cost deltas accurately."""
    baseline = GoldenSetReport.from_json(
        json.dumps(
            {
                "name": "v1_prompt",
                "total_cases": 3,
                "passed_cases": 2,
                "failed_cases": 1,
                "pass_rate": 2 / 3,
                "avg_latency_ms": 100.0,
                "total_cost_usd": 0.002,
                "results": [
                    {"case_id": "c1", "passed": True, "score": 1.0, "latency_ms": 90.0},
                    {"case_id": "c2", "passed": True, "score": 1.0, "latency_ms": 100.0},
                    {"case_id": "c3", "passed": False, "score": 0.0, "latency_ms": 110.0},
                ],
            }
        )
    )

    current_file = tmp_path / "current.json"
    current_file.write_text(
        json.dumps(
            {
                "name": "v2_prompt",
                "total_cases": 3,
                "passed_cases": 2,
                "failed_cases": 1,
                "pass_rate": 2 / 3,
                "avg_latency_ms": 80.0,
                "total_cost_usd": 0.001,
                "results": [
                    {"case_id": "c1", "passed": True, "score": 1.0, "latency_ms": 70.0},
                    {
                        "case_id": "c2",
                        "passed": False,
                        "score": 0.0,
                        "latency_ms": 80.0,
                    },  # regression!
                    {"case_id": "c3", "passed": True, "score": 1.0, "latency_ms": 90.0},  # fixed!
                ],
            }
        ),
        encoding="utf-8",
    )
    current = GoldenSetReport.from_json(current_file)

    diff = current.diff(baseline)
    assert diff.has_regressions is True
    assert diff.new_failures == ["c2"]
    assert diff.fixed_cases == ["c3"]
    assert diff.avg_latency_delta_ms == -20.0
    md = diff.to_markdown()
    assert "c2" in md and "Regressions" in md


def test_llm_judge_evaluator_parses_structured_verdict():
    """LLMJudgeEvaluator grades output against criteria & expected reference via PromptSight."""
    verdict_json = json.dumps(
        {
            "correctness": "pass",
            "completeness": "pass",
            "score": 0.95,
            "passed": True,
            "reasoning": "Output accurately states missing field as null without hallucination.",
            "evidence": "null field present",
        }
    )
    fake_llm = FakeListChatModel(responses=[verdict_json])
    judge = LLMJudgeEvaluator(llm=fake_llm, min_score=0.8)

    case = GoldenTestCase(
        id="judge_1",
        input_variables={"doc": "Invoice without due date"},
        expected_output={"due_date": None},
        criteria=["Must not invent missing due_date"],
    )
    passed, score, details = judge.evaluate(case, {"due_date": None})
    assert passed is True
    assert score == 0.95
    assert details["correctness"] == "pass"


def test_cli_eval_init_and_baseline_regression_gate(tmp_path: Path, monkeypatch, capsys):
    """CLI supports eval-init skeleton creation, --baseline regression gating, and --min-coverage."""
    prompt_file = tmp_path / "extractor.yaml"
    prompt_file.write_text(
        """
version: "1.0"
role: "Data Extractor"
goal: "extract fields reliably"
inputs:
  raw_text: "Raw text payload"
tasks:
  - "Step 1: Extract fields strictly."
constraints:
  - "If missing, return null."
output_format: "JSON"
verifications:
  - "All fields grounded."
""",
        encoding="utf-8",
    )

    golden_out = tmp_path / "golden_skeleton.yaml"
    assert main(["eval-init", str(prompt_file), "-o", str(golden_out)]) == 0
    _ = capsys.readouterr()
    assert golden_out.exists()
    gs = GoldenSet.from_file(golden_out)
    assert gs.coverage_report().coverage_ratio == 1.0

    # Baseline regression gate via CLI --baseline
    helper_mod = tmp_path / "mock_reg_chain.py"
    helper_mod.write_text(
        """
from langchain_core.runnables import RunnableLambda

def run_v1(builder):
    return RunnableLambda(lambda inputs: {"v": 1})

def run_v2(builder):
    return RunnableLambda(lambda inputs: {"v": 999})
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    dataset = tmp_path / "ds.json"
    dataset.write_text(
        json.dumps(
            [{"id": "k1", "input": {"raw_text": "abc"}, "expected": {"v": 1}, "tags": ["normal"]}]
        ),
        encoding="utf-8",
    )
    baseline_json = tmp_path / "baseline.json"

    # Run v1 and save baseline
    assert (
        main(
            [
                "eval",
                "--prompt",
                str(prompt_file),
                "--dataset",
                str(dataset),
                "--chain",
                "mock_reg_chain:run_v1",
                "--save-json",
                str(baseline_json),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    # Run v2 against v1 baseline with --min-pass-rate 0.0 -> STILL fails due to regression in k1!
    rc_reg = main(
        [
            "eval",
            "--prompt",
            str(prompt_file),
            "--dataset",
            str(dataset),
            "--chain",
            "mock_reg_chain:run_v2",
            "--baseline",
            str(baseline_json),
            "--min-pass-rate",
            "0.0",
        ]
    )
    out = capsys.readouterr().out
    assert rc_reg == 1
    assert "Regressions" in out
    assert "k1" in out
