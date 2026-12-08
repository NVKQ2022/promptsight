"""Validation tests for MkDocs navigation, CI/release YAML files, and offline benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_nav_paths(node: Any) -> List[str]:
    paths: List[str] = []
    if isinstance(node, str):
        paths.append(node)
    elif isinstance(node, list):
        for item in node:
            paths.extend(_extract_nav_paths(item))
    elif isinstance(node, dict):
        for val in node.values():
            paths.extend(_extract_nav_paths(val))
    return paths


def test_mkdocs_navigation_targets_exist():
    """Every page listed in mkdocs.yml nav must exist inside docs/."""
    mkdocs_file = REPO_ROOT / "mkdocs.yml"
    assert mkdocs_file.is_file()

    # Load ignoring !!python/name tags safely
    class _IgnoreUnknownTagsLoader(yaml.SafeLoader):
        pass

    _IgnoreUnknownTagsLoader.add_multi_constructor(
        "tag:yaml.org,2002:python/",
        lambda loader, suffix, node: None,
    )

    cfg = yaml.load(mkdocs_file.read_text(encoding="utf-8"), Loader=_IgnoreUnknownTagsLoader)
    docs_dir = REPO_ROOT / cfg.get("docs_dir", "docs")
    nav_files = _extract_nav_paths(cfg["nav"])
    assert len(nav_files) >= 15

    missing = [rel for rel in nav_files if not (docs_dir / rel).is_file()]
    assert missing == [], f"Missing MkDocs pages: {missing}"


def test_ci_release_and_precommit_yamls_valid():
    """CI, release, docs workflows and pre-commit config must parse as valid YAML."""
    yaml_files = [
        REPO_ROOT / ".pre-commit-hooks.yaml",
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
        REPO_ROOT / ".github" / "workflows" / "release.yml",
        REPO_ROOT / ".github" / "workflows" / "docs.yml",
    ]
    for path in yaml_files:
        assert path.is_file(), f"Expected config file missing: {path}"
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert parsed is not None


def test_offline_benchmark_invariants():
    """Offline benchmark script executes cleanly and preserves core performance invariants."""
    import importlib.util
    import sys

    bench_path = REPO_ROOT / "benchmarks" / "run_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_benchmark", bench_path)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench
    try:
        spec.loader.exec_module(bench)

        modes = bench.benchmark_schema_modes()
        assert modes["tools_only_tokens"] < modes["concise_tokens"] < modes["full_tokens"]

        caching = bench.benchmark_anthropic_cache_ratio()
        assert caching["cacheable_prefix_pct"] > 50.0

        quality = bench.benchmark_quality_gate_and_escaping()
        assert quality["naive_issues_detected"] >= 3
        assert all(count == 0 for count in quality["promptsight_preset_issues"].values())
        assert quality["promptsight_fstring_safe"] is True

        det = bench.benchmark_determinism(runs=5)
        assert det["deterministic"] is True
        assert det["unique_sha256_hashes"] == 1
    finally:
        sys.modules.pop(spec.name, None)
