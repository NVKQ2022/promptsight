"""Tests for Prompt-as-Code declarative specifications (YAML/JSON roundtrip)."""

from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from promptsight import (
    ContextBlockSpec,
    ExampleSpec,
    PromptBuilder,
    PromptSpec,
)


class IncidentReport(BaseModel):
    """Incident report model."""

    service: str = Field(description="Impacted service name")
    severity: str = Field(description="P1, P2, P3, or P4")
    summary: str = Field(description="Summary of outage")


def test_yaml_roundtrip_and_render_parity():
    """Verify builder -> YAML -> builder roundtrip produces identical rendered prompts."""
    original = (
        PromptBuilder()
        .role("Site Reliability Engineer")
        .goal("triage incoming production alerts")
        .context("Environment: Kubernetes cluster in us-east-1", tag="infra_context")
        .inputs(alert_payload="Raw alert JSON or syslog entry")
        .task(
            "Step 1: Parse alert timestamps and severity indicators.",
            "Step 2: Classify impact radius and assign incident tier.",
        )
        .constraints(
            "Do not escalate false positives.",
            "Always include mitigation runbook links.",
        )
        .example(
            input_data={"alert_payload": "CPU > 95% on pod payment-prod-0"},
            output_data={"service": "payment", "severity": "P2", "summary": "High CPU alert"},
            description="High CPU example",
        )
        .verify(
            "Target service is correctly identified.",
            "Severity aligns with SRE playbook.",
        )
    )

    yaml_str = original.to_yaml(name="SREIncidentClassifier")
    assert "name: SREIncidentClassifier" in yaml_str
    assert "Site Reliability Engineer" in yaml_str
    assert "infra_context" in yaml_str

    # Restore from YAML string
    restored = PromptBuilder.from_yaml(yaml_str)

    # Both must render identical system prompts
    assert original.render_system() == restored.render_system()
    assert original.render_user() == restored.render_user()


def test_json_roundtrip_and_file_io(tmp_path: Path):
    """Verify file-based saving and loading for both YAML and JSON formats."""
    builder = (
        PromptBuilder()
        .role("Security Analyst")
        .goal("analyze authentication logs")
        .inputs("log_entry")
        .task("Detect brute-force attempts across IP addresses.")
        .constraints("Ground findings solely in the provided log lines.")
        .output_format("JSON object with keys 'ip', 'threat_level', 'reason'")
    )

    yaml_file = tmp_path / "security_prompt.yaml"
    json_file = tmp_path / "security_prompt.json"

    # Save via builder methods
    builder.to_yaml(path=yaml_file, name="SecurityAuditor")
    builder.to_json(path=json_file, name="SecurityAuditor")

    assert yaml_file.exists()
    assert json_file.exists()

    # Load back from file paths
    from_yaml_builder = PromptBuilder.from_yaml(yaml_file)
    from_json_builder = PromptBuilder.from_json(json_file)

    assert from_yaml_builder.render_system() == builder.render_system()
    assert from_json_builder.render_system() == builder.render_system()


def test_spec_with_pydantic_schema_binding():
    """Verify output_schema JSON representation in spec and re-binding on load."""
    builder = (
        PromptBuilder()
        .role("Incident Responder")
        .task("Parse incident")
        .output_schema(IncidentReport, mode="concise")
    )

    spec = builder.to_spec(name="IncidentParser")
    assert spec.schema_mode == "concise"
    assert spec.output_schema is not None
    assert "IncidentReport" in spec.metadata.get("schema_class_name", "")

    # Restoring without schema keeps concise text or format
    restored_without_model = spec.to_builder()
    assert restored_without_model.sections.schema_mode == "concise"

    # Restoring with explicit schema re-binds Pydantic model
    restored_with_model = PromptBuilder.from_spec(spec, schema=IncidentReport)
    assert restored_with_model.sections.output_schema is IncidentReport
    assert restored_with_model.sections.schema_mode == "concise"


def test_spec_anti_pattern_strict_validation():
    """Verify loading invalid YAML with strict=True raises validation errors."""
    # Anti-pattern: missing task causes ERROR severity in strict mode
    invalid_yaml = """
version: "1.0"
role: "Tester"
output_format: "JSON"
"""
    # Non-strict loading should succeed without error
    builder = PromptBuilder.from_yaml(invalid_yaml, strict=False)
    assert builder.sections.role == "Tester"

    # Strict loading must raise ValueError
    with pytest.raises(ValueError, match="Prompt validation failed"):
        PromptBuilder.from_yaml(invalid_yaml, strict=True)


def test_spec_backward_compatibility_promptwright_shim():
    """Verify PromptSpec and related classes are exported through promptwright shim."""
    from promptwright import (
        ContextBlockSpec as PWContextBlockSpec,
    )
    from promptwright import (
        ExampleSpec as PWExampleSpec,
    )
    from promptwright import (
        PromptSpec as PWPromptSpec,
    )

    assert PWPromptSpec is PromptSpec
    assert PWContextBlockSpec is ContextBlockSpec
    assert PWExampleSpec is ExampleSpec
