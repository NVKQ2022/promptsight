"""Prompt discovery and safe AST/Spec scanning for the PromptSight CLI."""

from __future__ import annotations

import ast
import fnmatch
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from promptsight.builder import PromptBuilder
from promptsight.spec import PromptSpec

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
    ".tox",
}

_PROMPT_SPEC_KEYS = {
    "role",
    "goal",
    "tasks",
    "constraints",
    "verifications",
    "output_format",
    "output_schema",
    "context",
    "inputs",
    "user_template",
}


@dataclass
class LintTarget:
    """Represents a discovered prompt unit ready for validation."""

    path: Path
    name: str
    builder: PromptBuilder
    line: Optional[int] = None


@dataclass
class ScanResult:
    """Result of scanning files/directories for PromptSight targets."""

    targets: List[LintTarget] = field(default_factory=list)
    load_errors: List[Tuple[Path, str]] = field(default_factory=list)
    files_scanned: int = 0


def _looks_like_prompt_spec(data: Any) -> bool:
    """Heuristic check for directory scanning to skip non-PromptSpec YAML/JSON files."""
    if not isinstance(data, dict):
        return False
    keys = set(data.keys())
    # Skip CI workflows, golden sets, pre-commit configs, mkdocs configs cleanly
    if "jobs" in keys and ("on" in keys or True in keys):
        return False
    if "cases" in keys and not (keys & {"role", "goal", "tasks", "constraints"}):
        return False
    return bool(keys & _PROMPT_SPEC_KEYS)


def _eval_ast_str(node: ast.AST) -> Optional[str]:
    """Safely extract string literal or return dynamic placeholder without executing code."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    try:
        evaluated = ast.literal_eval(node)
        if isinstance(evaluated, str):
            return evaluated
    except (ValueError, TypeError):
        pass
    return None


class _BuilderChainCollector(ast.NodeVisitor):
    """Collect outermost fluent PromptBuilder() call chains from Python AST."""

    def __init__(self) -> None:
        self.chains: List[Tuple[int, List[ast.Call]]] = []
        self._consumed_calls: set[int] = set()

    def _unwind_builder_chain(self, call_node: ast.Call) -> Optional[List[ast.Call]]:
        """If call_node is rooted in PromptBuilder(...), return ordered list of calls."""
        chain: List[ast.Call] = []
        curr: ast.expr = call_node
        while isinstance(curr, ast.Call):
            chain.append(curr)
            func = curr.func
            if isinstance(func, ast.Name) and func.id == "PromptBuilder":
                chain.reverse()
                return chain
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Call):
                curr = func.value
                continue
            return None
        return None

    def visit_Call(self, node: ast.Call) -> None:
        if id(node) not in self._consumed_calls:
            chain = self._unwind_builder_chain(node)
            if chain is not None and len(chain) > 1:
                for member in chain:
                    self._consumed_calls.add(id(member))
                self.chains.append((node.lineno, chain))
                return
        self.generic_visit(node)


def _get_arg(call: ast.Call, pos: int, kw_name: str) -> Optional[ast.expr]:
    """Retrieve positional or keyword AST argument expression."""
    if len(call.args) > pos:
        return call.args[pos]
    for kw in call.keywords:
        if kw.arg == kw_name:
            return kw.value
    return None


def _builder_from_ast_chain(chain: List[ast.Call]) -> PromptBuilder:
    """Reconstruct a PromptBuilder from a static AST call chain."""
    builder = PromptBuilder()
    for idx, call in enumerate(chain):
        if idx == 0:
            continue
        if not isinstance(call.func, ast.Attribute):
            continue
        method = call.func.attr

        if method == "role":
            arg = _get_arg(call, 0, "role")
            if arg is not None:
                val = _eval_ast_str(arg)
                builder.role(val if val is not None else f"<dynamic:{ast.unparse(arg)}>")
        elif method == "goal":
            arg = _get_arg(call, 0, "goal")
            if arg is not None:
                val = _eval_ast_str(arg)
                builder.goal(val if val is not None else f"<dynamic:{ast.unparse(arg)}>")
        elif method == "task":
            steps = [_eval_ast_str(a) or f"<dynamic:{ast.unparse(a)}>" for a in call.args]
            if steps:
                builder.task(*steps)
        elif method == "constraints":
            rules = [_eval_ast_str(a) or f"<dynamic:{ast.unparse(a)}>" for a in call.args]
            if rules:
                builder.constraints(*rules)
        elif method == "verify":
            items = [_eval_ast_str(a) or f"<dynamic:{ast.unparse(a)}>" for a in call.args]
            if items:
                builder.verify(*items)
        elif method == "output_format":
            arg = _get_arg(call, 0, "text")
            if arg is not None:
                val = _eval_ast_str(arg)
                builder.output_format(val if val is not None else f"<dynamic:{ast.unparse(arg)}>")
        elif method == "output_schema":
            arg = _get_arg(call, 0, "schema")
            if arg is not None and not builder.sections.output_format_text:
                builder.output_format(f"Schema:{ast.unparse(arg)}")
        elif method == "inputs":
            names = [_eval_ast_str(a) for a in call.args if _eval_ast_str(a) is not None]
            kw = {
                k.arg: (_eval_ast_str(k.value) or "Runtime input") for k in call.keywords if k.arg
            }
            if names or kw:
                builder.inputs(*[n for n in names if n is not None], **kw)
        elif method == "context":
            arg = _get_arg(call, 0, "content")
            if arg is not None:
                content = _eval_ast_str(arg) or f"<dynamic:{ast.unparse(arg)}>"
                tag_arg = _get_arg(call, 1, "tag")
                tag = (_eval_ast_str(tag_arg) if tag_arg is not None else None) or "context"
                builder.context(content=content, tag=tag)
        elif method == "user_template":
            arg = _get_arg(call, 0, "template")
            if arg is not None:
                val = _eval_ast_str(arg)
                if val is not None:
                    builder.user_template(val)

    return builder


def _scan_python_file(path: Path) -> Tuple[List[LintTarget], Optional[str]]:
    """Parse Python file safely via AST and extract static PromptBuilder chains."""
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [], f"Python syntax error at line {exc.lineno}: {exc.msg}"

    collector = _BuilderChainCollector()
    collector.visit(tree)

    targets: List[LintTarget] = []
    for idx, (lineno, chain) in enumerate(collector.chains, start=1):
        builder = _builder_from_ast_chain(chain)
        targets.append(
            LintTarget(
                path=path,
                line=lineno,
                name=f"PromptBuilder#{idx}",
                builder=builder,
            )
        )
    return targets, None


def _scan_spec_file(path: Path, *, explicit: bool) -> Tuple[Optional[LintTarget], Optional[str]]:
    """Inspect a YAML or JSON file and load as PromptSpec if applicable."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return None, str(exc)

    try:
        if path.suffix.lower() == ".json":
            raw = json.loads(text)
        else:
            import yaml

            raw = yaml.safe_load(text)
    except Exception as exc:
        if explicit:
            return None, f"Failed to parse {path.suffix}: {exc}"
        return None, None

    if not explicit and not _looks_like_prompt_spec(raw):
        return None, None

    try:
        spec = PromptSpec.model_validate(raw)
        builder = spec.to_builder()
    except Exception as exc:
        return None, f"Invalid PromptSpec schema: {exc}"

    return LintTarget(path=path, name=spec.name or path.stem, builder=builder), None


def _iter_files(root: Path) -> List[Path]:
    """Recursively collect supported files while skipping ignored directories."""
    collected: List[Path] = []
    for item in sorted(root.iterdir()):
        if item.name in _SKIP_DIRS:
            continue
        if item.is_dir():
            collected.extend(_iter_files(item))
        elif item.is_file() and item.suffix.lower() in {".yaml", ".yml", ".json", ".py"}:
            collected.append(item)
    return collected


def _is_excluded(file_path: Path, root: Path, patterns: Sequence[str]) -> bool:
    if not patterns:
        return False

    candidates = [file_path.name, file_path.as_posix()]
    for base in (root, Path.cwd()):
        try:
            candidates.append(file_path.resolve().relative_to(base.resolve()).as_posix())
        except ValueError:
            pass

    for pat in patterns:
        norm = pat.rstrip("/")
        for cand in candidates:
            if fnmatch.fnmatch(cand, pat):
                return True
            if norm.endswith("/**"):
                prefix = norm[:-3]
                if cand == prefix or cand.startswith(f"{prefix}/") or f"/{prefix}/" in cand:
                    return True
    return False


def scan_paths(
    paths: Sequence[str | Path],
    exclude_patterns: Sequence[str] = (),
) -> ScanResult:
    """Discover and parse PromptSight prompt specs and Python builders from paths."""
    result = ScanResult()
    seen: set[Path] = set()

    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
            result.load_errors.append((p, "Path does not exist"))
            continue

        if p.is_file():
            file_entries = [(p, True)]
            scan_root = p.parent
        else:
            file_entries = [(f, False) for f in _iter_files(p)]
            scan_root = p

        for file_path, explicit in file_entries:
            if not explicit and _is_excluded(file_path, scan_root, exclude_patterns):
                continue

            resolved = file_path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            result.files_scanned += 1

            suffix = file_path.suffix.lower()
            if suffix == ".py":
                targets, err = _scan_python_file(file_path)
                result.targets.extend(targets)
                if err:
                    result.load_errors.append((file_path, err))
            elif suffix in {".yaml", ".yml", ".json"}:
                target, err = _scan_spec_file(file_path, explicit=explicit)
                if target is not None:
                    result.targets.append(target)
                if err:
                    result.load_errors.append((file_path, err))

    return result
