"""Main CLI application entrypoint (`promptsight lint`, `compile`, `eval`, `generate`)."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from promptsight import __version__
from promptsight.builder import PromptBuilder
from promptsight.cli.scanner import scan_paths
from promptsight.config import load_config
from promptsight.eval import GoldenSet, GoldenSetRunner, build_edge_case_skeleton
from promptsight.meta import generate_prompt_from_task, refine_prompt
from promptsight.middleware.base import IssueSeverity
from promptsight.middleware.injection_guard import PromptInjectionGuardMiddleware
from promptsight.middleware.rules import MissingFailureModeRule
from promptsight.middleware.token_budget import TokenBudgetMiddleware
from promptsight.spec import PromptSpec


def _use_color(no_color_flag: bool) -> bool:
    if no_color_flag or os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


def _c(text: str, code: str, enabled: bool) -> str:
    if not enabled:
        return text
    return f"\033[{code}m{text}\033[0m"


def _load_dotted_object(spec: str) -> Any:
    """Import a Python object given 'module.path:attr' or 'module.path.attr'."""
    if "" not in sys.path:
        sys.path.insert(0, "")

    if ":" in spec:
        module_path, attr_path = spec.split(":", 1)
    elif "." in spec:
        module_path, attr_path = spec.rsplit(".", 1)
    else:
        raise ValueError(f"Invalid target reference '{spec}'. Expected 'module:attribute'.")

    mod = importlib.import_module(module_path)
    obj: Any = mod
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


def _init_model_from_string(model_spec: str) -> Any:
    """Initialize a LangChain chat model via init_chat_model when --model is supplied."""
    try:
        from langchain.chat_models import init_chat_model  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Using --model requires the 'langchain' package (e.g. `pip install langchain langchain-openai`). "
            "Alternatively pass `--chain module:function`."
        ) from exc
    return init_chat_model(model_spec)


def _resolve_chain_target(
    builder: Optional[PromptBuilder],
    *,
    chain_spec: Optional[str],
    model_spec: Optional[str],
    strategy: str = "structured",
) -> Any:
    """Resolve an executable chain or LLM from --chain or --model."""
    if chain_spec:
        target = _load_dotted_object(chain_spec)
        if callable(target) and not hasattr(target, "invoke"):
            sig = inspect.signature(target)
            required_params = [
                p
                for p in sig.parameters.values()
                if p.default is inspect.Parameter.empty
                and p.kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if builder is not None and len(required_params) >= 1:
                target = target(builder)
            else:
                target = target()

        # If target looks like an unbound ChatModel/LLM and builder is given, compile chain
        if (
            builder is not None
            and hasattr(target, "with_structured_output")
            and hasattr(target, "bind_tools")
        ):
            return builder.to_chain(target, mode=strategy)
        return target

    if model_spec:
        llm = _init_model_from_string(model_spec)
        if builder is not None:
            return builder.to_chain(llm, mode=strategy)
        return llm

    raise ValueError("Either --chain <module:attr> or --model <provider:model> must be provided.")


def _parse_vars_arg(raw_vars: Optional[str]) -> Dict[str, Any]:
    """Parse JSON string or '@file.json' into variable mapping."""
    if not raw_vars:
        return {}
    if raw_vars.startswith("@"):
        var_path = Path(raw_vars[1:])
        data = json.loads(var_path.read_text(encoding="utf-8"))
    else:
        p = Path(raw_vars)
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
        else:
            data = json.loads(raw_vars)
    if not isinstance(data, dict):
        raise ValueError("--vars must decode to a JSON object.")
    return data


def _cmd_lint(args: argparse.Namespace) -> int:
    start_hint = Path(args.paths[0]) if args.paths else Path.cwd()
    cfg = load_config(start_hint if start_hint.exists() else Path.cwd())
    effective_strict = bool(args.strict or cfg.strict)

    scan_result = scan_paths(args.paths, exclude_patterns=cfg.exclude)
    color = _use_color(args.no_color)

    issues_payload: List[Dict[str, Any]] = []
    error_count = len(scan_result.load_errors)
    warning_count = 0

    for err_path, err_msg in scan_result.load_errors:
        issues_payload.append(
            {
                "file": str(err_path),
                "line": None,
                "prompt": err_path.name,
                "code": "LOAD_ERROR",
                "severity": "error",
                "section": "file",
                "message": err_msg,
                "suggestion": None,
            }
        )

    for target in scan_result.targets:
        if cfg.max_tokens is not None:
            target.builder.use_validator(TokenBudgetMiddleware(max_tokens=cfg.max_tokens))
        if cfg.require_failure_mode:
            target.builder.use_validator(MissingFailureModeRule(strict=effective_strict))
        if cfg.require_injection_guard:
            target.builder.use_validator(PromptInjectionGuardMiddleware(strict=effective_strict))

        found = target.builder.validate(strict=False)
        for issue in found:
            if issue.severity == IssueSeverity.ERROR:
                error_count += 1
            else:
                warning_count += 1
            issues_payload.append(
                {
                    "file": str(target.path),
                    "line": target.line,
                    "prompt": target.name,
                    "code": issue.code,
                    "severity": issue.severity.value,
                    "section": issue.section,
                    "message": issue.message,
                    "suggestion": issue.suggestion,
                }
            )

    failed = error_count > 0 or (effective_strict and warning_count > 0)

    if args.format == "json":
        print(
            json.dumps(
                {
                    "files_scanned": scan_result.files_scanned,
                    "prompts_found": len(scan_result.targets),
                    "errors": error_count,
                    "warnings": warning_count,
                    "strict": effective_strict,
                    "passed": not failed,
                    "issues": issues_payload,
                },
                indent=2,
            )
        )
    else:
        for item in issues_payload:
            loc = f"{item['file']}:{item['line']}" if item["line"] else item["file"]
            sev = item["severity"].upper()
            sev_badge = (
                _c(f"[{sev}]", "31;1", color)
                if item["severity"] == "error"
                else _c(f"[{sev}]", "33;1", color)
            )
            print(f"{sev_badge} {loc} ({item['code']} / {item['section']}): {item['message']}")
            if item["suggestion"]:
                print(f"    -> Suggestion: {item['suggestion']}")

        status = _c("FAILED", "31;1", color) if failed else _c("OK", "32;1", color)
        print(
            f"\nPromptSight lint {status}: scanned {scan_result.files_scanned} file(s), "
            f"checked {len(scan_result.targets)} prompt(s) -> "
            f"{error_count} error(s), {warning_count} warning(s)."
        )

    return 1 if failed else 0


def _load_builder(prompt_path: str) -> PromptBuilder:
    """Load PromptBuilder from YAML or JSON prompt specification file."""
    if prompt_path.lower().endswith(".json"):
        return PromptBuilder.from_json(prompt_path)
    return PromptBuilder.from_yaml(prompt_path)


def _cmd_compile(args: argparse.Namespace) -> int:
    builder = _load_builder(args.prompt)
    variables = _parse_vars_arg(args.vars)
    with_few_shot = not args.no_few_shot

    if args.target == "openai":
        rendered = json.dumps(
            builder.to_messages(variables=variables or None, with_few_shot=with_few_shot),
            indent=2,
        )
    elif args.target == "anthropic":
        payload = builder.to_anthropic(
            variables=variables or None,
            with_few_shot=with_few_shot,
            cache_system=args.cache_system,
            cache_few_shot=args.cache_few_shot,
            include_tool=args.include_tool,
        )
        rendered = json.dumps(payload.to_dict(), indent=2)
    elif args.target == "raw":
        rendered = builder.to_raw(variables=variables or None, with_few_shot=with_few_shot)
    else:
        rendered = builder.render_system()

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"Compiled {args.target} output written to {out_path}")
    else:
        print(rendered)

    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    builder = _load_builder(args.prompt)
    golden_set = GoldenSet.from_file(args.dataset)
    chain = _resolve_chain_target(
        builder,
        chain_spec=args.chain,
        model_spec=args.model,
        strategy=args.strategy,
    )

    runner = GoldenSetRunner(
        chain=chain,
        golden_set=golden_set,
        model=args.model,
        max_concurrency=args.concurrency,
    )
    if args.concurrency > 1:
        report = asyncio.run(runner.arun(max_concurrency=args.concurrency))
    else:
        report = runner.run()

    if args.report_md:
        md_path = Path(args.report_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(report.to_markdown(), encoding="utf-8")

    if args.report_html:
        html_path = Path(args.report_html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(report.to_html(), encoding="utf-8")

    if args.save_json:
        report.save_json(args.save_json)

    diff = report.diff(args.baseline) if args.baseline else None
    cov = golden_set.coverage_report() if args.min_coverage is not None else None

    if args.format == "json":
        payload = json.loads(report.to_json())
        if diff is not None:
            payload["regression_diff"] = {
                "has_regressions": diff.has_regressions,
                "new_failures": diff.new_failures,
                "fixed_cases": diff.fixed_cases,
                "pass_rate_delta": diff.pass_rate_delta,
            }
        if cov is not None:
            payload["edge_case_coverage"] = {
                "coverage_ratio": cov.coverage_ratio,
                "missing_categories": cov.missing_categories,
            }
        print(json.dumps(payload, indent=2))
    else:
        print(report.summary())
        if diff is not None:
            print("\n" + diff.to_markdown())
        if cov is not None:
            print("\n" + cov.summary())

    passed_rate = report.pass_rate >= args.min_pass_rate
    passed_reg = not (diff is not None and diff.has_regressions)
    passed_cov = cov is None or cov.coverage_ratio >= args.min_coverage
    return 0 if (passed_rate and passed_reg and passed_cov) else 1


def _cmd_eval_init(args: argparse.Namespace) -> int:
    builder = _load_builder(args.prompt)
    skeleton = build_edge_case_skeleton(builder, name=args.name)
    out_path = Path(args.output)
    skeleton.to_file(out_path)
    print(f"Generated 5-category Golden Set skeleton at {out_path}")
    return 0


def _emit_generated_spec(
    generated: Any,
    *,
    fmt: str,
    name: Optional[str],
    output: Optional[str],
    label: str,
) -> None:
    if fmt == "markdown":
        output_text = generated.to_markdown()
    else:
        spec: PromptSpec = generated.to_builder().to_spec(name=name)
        output_text = spec.to_json() if fmt == "json" else spec.to_yaml()

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text, encoding="utf-8")
        print(f"{label} saved to {out_path}")
    else:
        print(output_text)


def _cmd_generate(args: argparse.Namespace) -> int:
    llm = _resolve_chain_target(
        None,
        chain_spec=args.chain,
        model_spec=args.model,
    )
    generated = generate_prompt_from_task(
        user_task=args.task,
        llm=llm,
        additional_context=args.context,
    )
    _emit_generated_spec(
        generated,
        fmt=args.format,
        name=args.name,
        output=args.output,
        label="Generated prompt",
    )
    return 0


def _cmd_refine(args: argparse.Namespace) -> int:
    builder = _load_builder(args.prompt)
    llm = _resolve_chain_target(
        None,
        chain_spec=args.chain,
        model_spec=args.model,
    )
    refined = refine_prompt(builder, llm=llm, additional_context=args.context)
    out_target = args.prompt if args.in_place else args.output
    _emit_generated_spec(
        refined,
        fmt=args.format,
        name=args.name or Path(args.prompt).stem,
        output=out_target,
        label="Refined prompt",
    )
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    rendered = json.dumps(PromptSpec.json_schema(), indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
        print(f"PromptSpec JSON Schema written to {out_path}")
    else:
        print(rendered)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the root ArgumentParser for the PromptSight CLI."""
    parser = argparse.ArgumentParser(
        prog="promptsight",
        description="PromptSight: Type-safe prompt linter, compiler, and test harness.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. lint
    lint_parser = subparsers.add_parser(
        "lint",
        help="Scan YAML/JSON prompt specs and Python PromptBuilder chains for anti-patterns.",
    )
    lint_parser.add_argument(
        "paths",
        nargs="*",
        default=["."],
        help="Files or directories to lint (default: current directory).",
    )
    lint_parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failures (exit code 1).",
    )
    lint_parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format.",
    )
    lint_parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI terminal colors.",
    )
    lint_parser.set_defaults(func=_cmd_lint)

    # 2. compile
    compile_parser = subparsers.add_parser(
        "compile",
        help="Compile a YAML/JSON prompt specification into provider payloads.",
    )
    compile_parser.add_argument("prompt", help="Path to PromptSpec (.yaml/.yml/.json).")
    compile_parser.add_argument(
        "--target",
        choices=["openai", "anthropic", "raw", "markdown"],
        default="markdown",
        help="Target output format.",
    )
    compile_parser.add_argument(
        "--vars",
        help="Runtime variables as JSON string or path to a JSON file.",
    )
    compile_parser.add_argument(
        "--cache-system", action="store_true", help="Anthropic cache breakpoint on system prompt."
    )
    compile_parser.add_argument(
        "--cache-few-shot",
        action="store_true",
        help="Anthropic cache breakpoint on last few-shot turn.",
    )
    compile_parser.add_argument(
        "--include-tool", action="store_true", help="Include tool definitions where supported."
    )
    compile_parser.add_argument(
        "--no-few-shot", action="store_true", help="Omit few-shot examples."
    )
    compile_parser.add_argument("-o", "--output", help="Write compiled output to file.")
    compile_parser.set_defaults(func=_cmd_compile)

    # 3. eval
    eval_parser = subparsers.add_parser(
        "eval",
        help="Execute Golden Set regression tests against a prompt and chain.",
    )
    eval_parser.add_argument("--prompt", required=True, help="Path to PromptSpec (.yaml/.json).")
    eval_parser.add_argument(
        "--dataset", required=True, help="Path to GoldenSet JSON/YAML dataset."
    )
    eval_parser.add_argument("--chain", help="Dotted Python target ('module:func_or_runnable').")
    eval_parser.add_argument(
        "--model", help="LangChain model identifier (e.g. 'openai:gpt-4o-mini')."
    )
    eval_parser.add_argument(
        "--strategy",
        default="structured",
        choices=["structured", "pydantic", "json", "raw"],
        help="Chain strategy when wrapping an unbound LLM.",
    )
    eval_parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=1.0,
        help="Minimum required pass rate in [0.0, 1.0] (default: 1.0).",
    )
    eval_parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Concurrent async worker limit (>1 uses AsyncGoldenSetRunner).",
    )
    eval_parser.add_argument("--report-md", help="Save Markdown evaluation summary to file.")
    eval_parser.add_argument("--report-html", help="Save self-contained HTML report to file.")
    eval_parser.add_argument(
        "--save-json", help="Save evaluation JSON artifact for future baseline diffs."
    )
    eval_parser.add_argument(
        "--baseline", help="Previous evaluation JSON report to fail on regressions."
    )
    eval_parser.add_argument(
        "--min-coverage",
        type=float,
        default=None,
        help="Minimum edge-case category coverage ratio in [0.0, 1.0].",
    )
    eval_parser.add_argument(
        "--format", choices=["text", "json"], default="text", help="Output format."
    )
    eval_parser.set_defaults(func=_cmd_eval)

    # 3b. eval-init
    eval_init_parser = subparsers.add_parser(
        "eval-init",
        help="Generate a 5-category edge-case Golden Set skeleton from a prompt spec.",
    )
    eval_init_parser.add_argument("prompt", help="Path to PromptSpec (.yaml/.json).")
    eval_init_parser.add_argument(
        "-o", "--output", required=True, help="Output .yaml or .json dataset path."
    )
    eval_init_parser.add_argument("--name", help="Optional golden set name.")
    eval_init_parser.set_defaults(func=_cmd_eval_init)

    # 4. generate
    gen_parser = subparsers.add_parser(
        "generate",
        help="Generate an engineered PromptSight YAML/JSON spec from a task description (§20).",
    )
    gen_parser.add_argument(
        "task", help="Natural language description of what the prompt should accomplish."
    )
    gen_parser.add_argument(
        "--chain", help="Dotted Python LLM or zero-arg factory ('module:get_llm')."
    )
    gen_parser.add_argument("--model", help="LangChain model identifier (e.g. 'openai:gpt-4o').")
    gen_parser.add_argument("--context", help="Optional additional domain rules or context.")
    gen_parser.add_argument("--name", help="Optional PromptSpec name.")
    gen_parser.add_argument(
        "--format",
        choices=["yaml", "json", "markdown"],
        default="yaml",
        help="Output format (default: yaml).",
    )
    gen_parser.add_argument("-o", "--output", help="Write generated prompt to file.")
    gen_parser.set_defaults(func=_cmd_generate)

    # 5. refine
    refine_parser = subparsers.add_parser(
        "refine",
        help="Analyze an existing prompt spec and refactor/harden it with an LLM (§16).",
    )
    refine_parser.add_argument("prompt", help="Path to existing PromptSpec (.yaml/.json).")
    refine_parser.add_argument(
        "--chain", help="Dotted Python LLM or zero-arg factory ('module:get_llm')."
    )
    refine_parser.add_argument("--model", help="LangChain model identifier (e.g. 'openai:gpt-4o').")
    refine_parser.add_argument("--context", help="Extra guidance or domain rules.")
    refine_parser.add_argument("--name", help="Optional PromptSpec name.")
    refine_parser.add_argument(
        "--format",
        choices=["yaml", "json", "markdown"],
        default="yaml",
        help="Output format (default: yaml).",
    )
    refine_parser.add_argument("-o", "--output", help="Write refined prompt to file.")
    refine_parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the input prompt file with the refined specification.",
    )
    refine_parser.set_defaults(func=_cmd_refine)

    # 6. schema
    schema_parser = subparsers.add_parser(
        "schema",
        help="Export JSON Schema for PromptSpec files (enables IDE YAML autocomplete).",
    )
    schema_parser.add_argument("-o", "--output", help="Write JSON Schema to file.")
    schema_parser.set_defaults(func=_cmd_schema)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
