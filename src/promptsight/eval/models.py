"""Data models for Golden Set evaluation and regression reporting (PromtEngineering.md §17)."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

from promptsight.eval.pricing import TokenUsage

if TYPE_CHECKING:
    from promptsight.eval.coverage import CoverageReport


@dataclass
class GoldenTestCase:
    """A single representative test case for prompt evaluation."""

    id: str
    input_variables: Dict[str, Any]
    expected_output: Optional[Any] = None
    description: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    criteria: List[str] = field(default_factory=list)


@dataclass
class GoldenSet:
    """Collection of versioned golden test cases."""

    name: str = "default_golden_set"
    cases: List[GoldenTestCase] = field(default_factory=list)

    @classmethod
    def from_list(cls, data: List[Dict[str, Any]], name: str = "golden_set") -> "GoldenSet":
        cases: List[GoldenTestCase] = []
        for idx, item in enumerate(data, start=1):
            case_id = item.get("id") or f"case_{idx:03d}"
            # Support inputs inside "input" or "input_variables" or "inputs"
            input_vars = (
                item.get("input_variables") or item.get("inputs") or item.get("input") or {}
            )
            if not isinstance(input_vars, dict):
                input_vars = {"input": input_vars}

            expected = item.get("expected_output") or item.get("expected")
            desc = item.get("description") or item.get("_comment")
            tags = item.get("tags") or []
            criteria = item.get("criteria") or []

            cases.append(
                GoldenTestCase(
                    id=str(case_id),
                    input_variables=input_vars,
                    expected_output=expected,
                    description=desc,
                    tags=tags,
                    criteria=criteria,
                )
            )
        return cls(name=name, cases=cases)

    @classmethod
    def from_file(cls, path_or_str: Union[str, Path]) -> "GoldenSet":
        path = Path(path_or_str)
        content = path.read_text(encoding="utf-8")
        if path.suffix in (".yaml", ".yml"):
            import yaml  # type: ignore[import-untyped]

            data = yaml.safe_load(content)
        else:
            data = json.loads(content)

        if isinstance(data, list):
            return cls.from_list(data, name=path.stem)
        if isinstance(data, dict) and "cases" in data:
            return cls.from_list(data["cases"], name=data.get("name", path.stem))
        raise ValueError(f"Invalid golden set format in {path}")

    def to_file(self, path: Union[str, Path]) -> None:
        """Save GoldenSet to YAML or JSON format based on file extension."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "cases": [
                {
                    "id": c.id,
                    "input_variables": c.input_variables,
                    "expected_output": c.expected_output,
                    "description": c.description,
                    "tags": c.tags,
                    "criteria": c.criteria,
                }
                for c in self.cases
            ],
        }
        if out.suffix.lower() in (".yaml", ".yml"):
            import yaml

            out.write_text(
                yaml.dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
            )
        else:
            out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    def coverage_report(
        self, required_categories: Optional[Sequence[str]] = None
    ) -> "CoverageReport":
        """Audit edge-case coverage across test-case tags."""
        from promptsight.eval.coverage import DEFAULT_EDGE_CASE_CATEGORIES, compute_coverage_report

        cats = required_categories or DEFAULT_EDGE_CASE_CATEGORIES
        return compute_coverage_report(self.cases, required_categories=cats)


@dataclass
class EvaluationResult:
    """Result of running a single GoldenTestCase against a chain."""

    case_id: str
    passed: bool
    score: float  # 0.0 to 1.0
    latency_ms: float
    actual_output: Any
    error: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    token_usage: Optional[TokenUsage] = None


@dataclass
class GoldenSetReport:
    """Aggregated evaluation and regression report."""

    name: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate: float
    avg_latency_ms: float
    results: List[EvaluationResult] = field(default_factory=list)
    model: Optional[str] = None
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_wall_time_ms: float = 0.0

    def summary(self) -> str:
        """Render a clean Markdown evaluation summary table."""
        pct = f"{self.pass_rate * 100:.1f}%"
        status_icon = "✅" if self.passed_cases == self.total_cases else "⚠️"

        lines = [
            f"## {status_icon} Golden Set Evaluation Report: `{self.name}`",
            "",
            f"- **Pass Rate**: {pct} ({self.passed_cases}/{self.total_cases} passed)",
            f"- **Average Latency**: {self.avg_latency_ms:.1f} ms",
        ]
        if self.total_wall_time_ms > 0:
            lines.append(f"- **Total Wall Time**: {self.total_wall_time_ms:.1f} ms")
        if self.model:
            lines.append(f"- **Model**: `{self.model}`")
        if self.total_tokens > 0:
            lines.append(
                f"- **Total Tokens**: {self.total_tokens:,} "
                f"(in: {self.total_input_tokens:,} / out: {self.total_output_tokens:,})"
            )
            lines.append(f"- **Estimated Cost**: ${self.total_cost_usd:.6f}")

        lines.extend(
            [
                "",
                "| Case ID | Status | Score | Latency | Tokens | Error / Notes |",
                "|---|---|---|---|---|---|",
            ]
        )

        for r in self.results:
            st = "PASS" if r.passed else "FAIL"
            tok = str(r.token_usage.total_tokens) if r.token_usage else "-"
            err = r.error or "-"
            if len(err) > 50:
                err = err[:47] + "..."
            lines.append(
                f"| `{r.case_id}` | {st} | {r.score:.2f} | {r.latency_ms:.0f} ms | {tok} | {err} |"
            )

        return "\n".join(lines)

    def to_markdown(self) -> str:
        """Alias returning the Markdown summary report (PR comment ready)."""
        return self.summary()

    def to_json(self, indent: int = 2) -> str:
        """Export structured evaluation metrics and per-case results to JSON."""
        payload: Dict[str, Any] = {
            "name": self.name,
            "model": self.model,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "failed_cases": self.failed_cases,
            "pass_rate": self.pass_rate,
            "avg_latency_ms": self.avg_latency_ms,
            "total_wall_time_ms": self.total_wall_time_ms,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "results": [
                {
                    "case_id": r.case_id,
                    "passed": r.passed,
                    "score": r.score,
                    "latency_ms": r.latency_ms,
                    "error": r.error,
                    "details": r.details,
                    "token_usage": {
                        "input_tokens": r.token_usage.input_tokens,
                        "output_tokens": r.token_usage.output_tokens,
                        "total_tokens": r.token_usage.total_tokens,
                        "estimated_cost_usd": r.token_usage.estimated_cost_usd,
                        "source": r.token_usage.source,
                    }
                    if r.token_usage
                    else None,
                }
                for r in self.results
            ],
        }
        return json.dumps(payload, indent=indent, default=str)

    def to_html(self) -> str:
        """Export a self-contained HTML artifact report for CI/CD archives."""
        pct = f"{self.pass_rate * 100:.1f}%"
        safe_name = html.escape(self.name)
        safe_model = html.escape(self.model or "unspecified")

        rows_html: List[str] = []
        for r in self.results:
            badge_cls = "badge-pass" if r.passed else "badge-fail"
            badge_txt = "PASS" if r.passed else "FAIL"
            tok = str(r.token_usage.total_tokens) if r.token_usage else "-"
            cost = f"${r.token_usage.estimated_cost_usd:.6f}" if r.token_usage else "-"
            note = r.error
            if not note and not r.passed:
                note = f"actual={getattr(r.actual_output, 'content', r.actual_output)}"
            if note and len(note) > 120:
                note = note[:117] + "..."
            err_or_out = html.escape(note or "-")
            rows_html.append(
                f"<tr>"
                f"<td><code>{html.escape(r.case_id)}</code></td>"
                f"<td><span class='{badge_cls}'>{badge_txt}</span></td>"
                f"<td>{r.score:.2f}</td>"
                f"<td>{r.latency_ms:.1f} ms</td>"
                f"<td>{tok}</td>"
                f"<td>{cost}</td>"
                f"<td>{err_or_out}</td>"
                f"</tr>"
            )

        rows_joined = "\n".join(rows_html)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>PromptSight Evaluation Report - {safe_name}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 960px; color: #1e293b; background: #f8fafc; }}
  h1 {{ margin-bottom: 0.25rem; }}
  .subtitle {{ color: #64748b; margin-bottom: 1.5rem; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 1rem; margin-bottom: 1.5rem; }}
  .card {{ background: #fff; padding: 1rem; border-radius: 8px; border: 1px solid #e2e8f0; }}
  .card-label {{ font-size: 0.8rem; color: #64748b; text-transform: uppercase; }}
  .card-val {{ font-size: 1.4rem; font-weight: 700; margin-top: 0.25rem; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; overflow: hidden; border: 1px solid #e2e8f0; }}
  th, td {{ padding: 0.65rem 0.85rem; text-align: left; border-bottom: 1px solid #e2e8f0; font-size: 0.9rem; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .badge-pass {{ background: #dcfce7; color: #166534; padding: 2px 8px; border-radius: 999px; font-weight: 600; font-size: 0.8rem; }}
  .badge-fail {{ background: #fee2e2; color: #991b1b; padding: 2px 8px; border-radius: 999px; font-weight: 600; font-size: 0.8rem; }}
</style>
</head>
<body>
  <h1>PromptSight Golden Set Report: <code>{safe_name}</code></h1>
  <div class="subtitle">Model: <code>{safe_model}</code></div>
  <div class="cards">
    <div class="card"><div class="card-label">Pass Rate</div><div class="card-val">{pct} ({self.passed_cases}/{self.total_cases})</div></div>
    <div class="card"><div class="card-label">Avg Latency</div><div class="card-val">{self.avg_latency_ms:.1f} ms</div></div>
    <div class="card"><div class="card-label">Total Tokens</div><div class="card-val">{self.total_tokens:,}</div></div>
    <div class="card"><div class="card-label">Estimated Cost</div><div class="card-val">${self.total_cost_usd:.6f}</div></div>
  </div>
  <table>
    <thead>
      <tr><th>Case ID</th><th>Status</th><th>Score</th><th>Latency</th><th>Tokens</th><th>Cost</th><th>Error / Notes</th></tr>
    </thead>
    <tbody>
      {rows_joined}
    </tbody>
  </table>
</body>
</html>"""

    def save_json(self, path: Union[str, Path], indent: int = 2) -> None:
        """Persist report JSON artifact cleanly to disk."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(indent=indent), encoding="utf-8")

    @classmethod
    def from_json(cls, raw_or_path: Union[str, Path]) -> "GoldenSetReport":
        """Reconstruct a GoldenSetReport from a saved JSON file path or JSON string."""
        text: str
        if isinstance(raw_or_path, Path):
            text = raw_or_path.read_text(encoding="utf-8")
        elif (
            isinstance(raw_or_path, str)
            and "\n" not in raw_or_path
            and len(raw_or_path) < 255
            and Path(raw_or_path).is_file()
        ):
            text = Path(raw_or_path).read_text(encoding="utf-8")
        else:
            text = str(raw_or_path)

        data = json.loads(text)
        results: List[EvaluationResult] = []
        for item in data.get("results", []):
            tok_raw = item.get("token_usage")
            usage = (
                TokenUsage(
                    input_tokens=int(tok_raw.get("input_tokens", 0)),
                    output_tokens=int(tok_raw.get("output_tokens", 0)),
                    total_tokens=int(tok_raw.get("total_tokens", 0)),
                    estimated_cost_usd=float(tok_raw.get("estimated_cost_usd", 0.0)),
                    source=str(tok_raw.get("source", "estimated")),
                )
                if isinstance(tok_raw, dict)
                else None
            )
            results.append(
                EvaluationResult(
                    case_id=str(item["case_id"]),
                    passed=bool(item["passed"]),
                    score=float(item.get("score", 1.0 if item["passed"] else 0.0)),
                    latency_ms=float(item.get("latency_ms", 0.0)),
                    actual_output=item.get("actual_output"),
                    error=item.get("error"),
                    details=item.get("details") or {},
                    token_usage=usage,
                )
            )

        return cls(
            name=str(data.get("name", "golden_set")),
            total_cases=int(data.get("total_cases", len(results))),
            passed_cases=int(data.get("passed_cases", sum(1 for r in results if r.passed))),
            failed_cases=int(data.get("failed_cases", sum(1 for r in results if not r.passed))),
            pass_rate=float(data.get("pass_rate", 1.0)),
            avg_latency_ms=float(data.get("avg_latency_ms", 0.0)),
            results=results,
            model=data.get("model"),
            total_input_tokens=int(data.get("total_input_tokens", 0)),
            total_output_tokens=int(data.get("total_output_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            total_cost_usd=float(data.get("total_cost_usd", 0.0)),
            total_wall_time_ms=float(data.get("total_wall_time_ms", 0.0)),
        )

    def diff(self, baseline: Union["GoldenSetReport", str, Path]) -> "RegressionDiff":
        """Compare this report against a previous baseline report to detect regressions."""
        base = (
            baseline
            if isinstance(baseline, GoldenSetReport)
            else GoldenSetReport.from_json(baseline)
        )
        base_map = {r.case_id: r for r in base.results}
        curr_map = {r.case_id: r for r in self.results}

        new_failures: List[str] = []
        fixed_cases: List[str] = []
        still_failing: List[str] = []
        added_cases: List[str] = []
        removed_cases: List[str] = []

        for cid, curr_res in curr_map.items():
            if cid not in base_map:
                added_cases.append(cid)
                continue
            prev_res = base_map[cid]
            if prev_res.passed and not curr_res.passed:
                new_failures.append(cid)
            elif not prev_res.passed and curr_res.passed:
                fixed_cases.append(cid)
            elif not prev_res.passed and not curr_res.passed:
                still_failing.append(cid)

        for cid in base_map:
            if cid not in curr_map:
                removed_cases.append(cid)

        return RegressionDiff(
            baseline_name=base.name,
            current_name=self.name,
            baseline_pass_rate=base.pass_rate,
            current_pass_rate=self.pass_rate,
            pass_rate_delta=round(self.pass_rate - base.pass_rate, 6),
            new_failures=new_failures,
            fixed_cases=fixed_cases,
            still_failing=still_failing,
            added_cases=added_cases,
            removed_cases=removed_cases,
            avg_latency_delta_ms=round(self.avg_latency_ms - base.avg_latency_ms, 3),
            total_cost_delta_usd=round(self.total_cost_usd - base.total_cost_usd, 8),
        )


@dataclass
class RegressionDiff:
    """Comparison diff between a baseline evaluation report and current run."""

    baseline_name: str
    current_name: str
    baseline_pass_rate: float
    current_pass_rate: float
    pass_rate_delta: float
    new_failures: List[str] = field(default_factory=list)
    fixed_cases: List[str] = field(default_factory=list)
    still_failing: List[str] = field(default_factory=list)
    added_cases: List[str] = field(default_factory=list)
    removed_cases: List[str] = field(default_factory=list)
    avg_latency_delta_ms: float = 0.0
    total_cost_delta_usd: float = 0.0

    @property
    def has_regressions(self) -> bool:
        """True if any previously passing test case failed in the current run."""
        return len(self.new_failures) > 0

    def to_markdown(self) -> str:
        """Render clean Markdown regression diff report for PR review."""
        icon = "❌" if self.has_regressions else "✅"
        delta_pct = f"{self.pass_rate_delta * 100:+.1f}%"
        lines = [
            f"### {icon} Regression Diff (`{self.baseline_name}` -> `{self.current_name}`)",
            "",
            f"- **Pass Rate**: {self.baseline_pass_rate * 100:.1f}% -> {self.current_pass_rate * 100:.1f}% ({delta_pct})",
            f"- **Latency Delta**: {self.avg_latency_delta_ms:+.1f} ms",
            f"- **Cost Delta**: ${self.total_cost_delta_usd:+.6f}",
            f"- **Regressions ({len(self.new_failures)})**: {', '.join(self.new_failures) if self.new_failures else 'None'}",
            f"- **Fixed ({len(self.fixed_cases)})**: {', '.join(self.fixed_cases) if self.fixed_cases else 'None'}",
        ]
        return "\n".join(lines)
