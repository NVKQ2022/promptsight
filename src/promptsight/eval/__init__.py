"""Evaluation and Golden Set regression testing framework (PromtEngineering.md §17)."""

from promptsight.eval.coverage import (
    DEFAULT_EDGE_CASE_CATEGORIES,
    CoverageReport,
    build_edge_case_skeleton,
    compute_coverage_report,
)
from promptsight.eval.evaluators import (
    CustomFunctionEvaluator,
    Evaluator,
    FieldMatchEvaluator,
    SchemaComplianceEvaluator,
)
from promptsight.eval.judge import LLMJudgeEvaluator, LLMJudgeVerdict
from promptsight.eval.models import (
    EvaluationResult,
    GoldenSet,
    GoldenSetReport,
    GoldenTestCase,
    RegressionDiff,
)
from promptsight.eval.pricing import (
    MODEL_PRICING,
    ModelPricing,
    TokenUsage,
    calculate_cost,
    resolve_model_pricing,
)
from promptsight.eval.runner import AsyncGoldenSetRunner, GoldenSetRunner

__all__ = [
    "GoldenTestCase",
    "GoldenSet",
    "EvaluationResult",
    "GoldenSetReport",
    "RegressionDiff",
    "CoverageReport",
    "DEFAULT_EDGE_CASE_CATEGORIES",
    "compute_coverage_report",
    "build_edge_case_skeleton",
    "Evaluator",
    "SchemaComplianceEvaluator",
    "FieldMatchEvaluator",
    "CustomFunctionEvaluator",
    "LLMJudgeEvaluator",
    "LLMJudgeVerdict",
    "GoldenSetRunner",
    "AsyncGoldenSetRunner",
    "ModelPricing",
    "TokenUsage",
    "MODEL_PRICING",
    "calculate_cost",
    "resolve_model_pricing",
]
