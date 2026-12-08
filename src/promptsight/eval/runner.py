"""Test runner executing Golden Sets synchronously or asynchronously against runnables (§17)."""

from __future__ import annotations

import asyncio
import time
from typing import Any, List, Optional

from promptsight.eval.evaluators import Evaluator, FieldMatchEvaluator, SchemaComplianceEvaluator
from promptsight.eval.models import EvaluationResult, GoldenSet, GoldenSetReport, GoldenTestCase
from promptsight.eval.pricing import ModelPricing, measure_token_usage


class GoldenSetRunner:
    """Automates prompt regression testing and performance/cost benchmarking."""

    def __init__(
        self,
        chain: Any,
        golden_set: GoldenSet,
        evaluators: Optional[List[Evaluator]] = None,
        *,
        model: Optional[str] = None,
        pricing: Optional[ModelPricing] = None,
        max_concurrency: int = 10,
    ) -> None:
        self.chain = chain
        self.golden_set = golden_set
        self.evaluators: List[Evaluator] = evaluators or [
            SchemaComplianceEvaluator(),
            FieldMatchEvaluator(),
        ]
        self.model = model
        self.pricing = pricing
        self.max_concurrency = max(1, max_concurrency)

    def _build_result(
        self,
        case: GoldenTestCase,
        actual_output: Any,
        error_msg: Optional[str],
        latency_ms: float,
    ) -> EvaluationResult:
        """Score a single case output and compute token/cost usage."""
        passed = error_msg is None
        scores: List[float] = [] if error_msg is None else [0.0]
        details: dict[str, Any] = {}

        if actual_output is not None and error_msg is None:
            for idx, ev in enumerate(self.evaluators):
                ev_pass, ev_score, ev_details = ev.evaluate(case, actual_output)
                scores.append(ev_score)
                details[f"evaluator_{idx}"] = ev_details
                if not ev_pass:
                    passed = False

        avg_score = sum(scores) / len(scores) if scores else (1.0 if passed else 0.0)
        usage = measure_token_usage(
            case.input_variables,
            actual_output,
            model=self.model,
            pricing=self.pricing,
        )

        return EvaluationResult(
            case_id=case.id,
            passed=passed,
            score=avg_score,
            latency_ms=latency_ms,
            actual_output=actual_output,
            error=error_msg,
            details=details,
            token_usage=usage,
        )

    def _aggregate_report(
        self,
        results: List[EvaluationResult],
        wall_time_ms: float,
    ) -> GoldenSetReport:
        """Aggregate case evaluations into a GoldenSetReport with latency & cost totals."""
        total = len(self.golden_set.cases)
        passed_count = sum(1 for r in results if r.passed)
        total_latency = sum(r.latency_ms for r in results)
        total_in = sum(r.token_usage.input_tokens for r in results if r.token_usage)
        total_out = sum(r.token_usage.output_tokens for r in results if r.token_usage)
        total_tok = sum(r.token_usage.total_tokens for r in results if r.token_usage)
        total_cost = round(
            sum(r.token_usage.estimated_cost_usd for r in results if r.token_usage), 8
        )

        return GoldenSetReport(
            name=self.golden_set.name,
            total_cases=total,
            passed_cases=passed_count,
            failed_cases=total - passed_count,
            pass_rate=passed_count / total if total > 0 else 1.0,
            avg_latency_ms=total_latency / total if total > 0 else 0.0,
            results=results,
            model=self.model,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_tokens=total_tok,
            total_cost_usd=total_cost,
            total_wall_time_ms=wall_time_ms,
        )

    def run_case(self, case: GoldenTestCase) -> EvaluationResult:
        """Run a single test case synchronously through the chain and evaluate results."""
        start_time = time.perf_counter()
        actual_output: Any = None
        error_msg: Optional[str] = None

        try:
            actual_output = self.chain.invoke(case.input_variables)
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"

        latency_ms = (time.perf_counter() - start_time) * 1000
        return self._build_result(case, actual_output, error_msg, latency_ms)

    def run(self) -> GoldenSetReport:
        """Execute all test cases synchronously and generate a full report."""
        wall_start = time.perf_counter()
        results = [self.run_case(case) for case in self.golden_set.cases]
        wall_ms = (time.perf_counter() - wall_start) * 1000
        return self._aggregate_report(results, wall_ms)

    async def arun_case(self, case: GoldenTestCase) -> EvaluationResult:
        """Run a single test case asynchronously (uses ainvoke or threadpool fallback)."""
        start_time = time.perf_counter()
        actual_output: Any = None
        error_msg: Optional[str] = None

        try:
            if hasattr(self.chain, "ainvoke"):
                actual_output = await self.chain.ainvoke(case.input_variables)
            else:
                actual_output = await asyncio.to_thread(self.chain.invoke, case.input_variables)
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"

        latency_ms = (time.perf_counter() - start_time) * 1000
        return self._build_result(case, actual_output, error_msg, latency_ms)

    async def arun(self, max_concurrency: Optional[int] = None) -> GoldenSetReport:
        """Execute all test cases concurrently bounded by an asyncio.Semaphore."""
        concurrency = max(1, max_concurrency or self.max_concurrency)
        semaphore = asyncio.Semaphore(concurrency)
        wall_start = time.perf_counter()

        async def _guarded(case: GoldenTestCase) -> EvaluationResult:
            async with semaphore:
                return await self.arun_case(case)

        results = list(await asyncio.gather(*(_guarded(case) for case in self.golden_set.cases)))
        wall_ms = (time.perf_counter() - wall_start) * 1000
        return self._aggregate_report(results, wall_ms)


class AsyncGoldenSetRunner(GoldenSetRunner):
    """High-throughput async evaluation runner with bounded concurrency and cost tracking."""
