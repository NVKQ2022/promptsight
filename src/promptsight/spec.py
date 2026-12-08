"""Declarative Prompt-as-Code specification (YAML and JSON serialization).

Enables versioning prompts in Git, storing prompt templates as declarative files,
and loading them cleanly into production pipelines without hardcoding text strings.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Type, Union

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from promptsight.builder import PromptBuilder


class ContextBlockSpec(BaseModel):
    """Declarative specification for an authoritative context block."""

    name: str = ""
    content: str
    tag: str = "context"
    treat_as_data: bool = True


class ExampleSpec(BaseModel):
    """Declarative specification for a few-shot demonstration example."""

    input: Any
    output: Any
    description: Optional[str] = None


class PromptSpec(BaseModel):
    """Declarative specification for a complete production prompt.

    Adheres to the canonical 8-section prompt engineering architecture.
    """

    version: str = "1.0"
    name: Optional[str] = None
    description: Optional[str] = None
    role: Optional[str] = None
    goal: Optional[str] = None
    context: List[ContextBlockSpec] = Field(default_factory=list)
    inputs: Dict[str, str] = Field(default_factory=dict)
    tasks: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    output_format: Optional[str] = None
    output_schema: Optional[Union[str, Dict[str, Any]]] = None
    schema_mode: Literal["full", "concise", "tools_only"] = "full"
    examples: List[ExampleSpec] = Field(default_factory=list)
    verifications: List[str] = Field(default_factory=list)
    user_template: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def to_builder(self, schema: Optional[Type[BaseModel]] = None) -> "PromptBuilder":
        """Convert declarative specification into a live PromptBuilder instance."""
        from promptsight.builder import PromptBuilder

        builder = PromptBuilder()
        builder.sections.schema_mode = self.schema_mode
        if self.role:
            builder.role(self.role)
        if self.goal:
            builder.goal(self.goal)
        for ctx in self.context:
            builder.context(
                content=ctx.content,
                tag=ctx.tag,
                name=ctx.name,
                treat_as_data=ctx.treat_as_data,
            )
        if self.inputs:
            builder.inputs(**self.inputs)
        if self.tasks:
            builder.task(*self.tasks)
        if self.constraints:
            builder.constraints(*self.constraints)
        if schema is not None:
            builder.output_schema(schema, mode=self.schema_mode)
        elif self.output_format:
            builder.output_format(self.output_format)
        for ex in self.examples:
            builder.example(ex.input, ex.output, description=ex.description)
        if self.verifications:
            builder.verify(*self.verifications)
        if self.user_template:
            builder.user_template(self.user_template)
        return builder

    @classmethod
    def from_builder(
        cls,
        builder: "PromptBuilder",
        name: Optional[str] = None,
        description: Optional[str] = None,
        version: str = "1.0",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PromptSpec:
        """Create a declarative PromptSpec from an existing PromptBuilder instance."""
        context_specs = [
            ContextBlockSpec(
                name=c.name,
                content=c.content,
                tag=c.tag,
                treat_as_data=c.treat_as_data,
            )
            for c in builder.sections.context_blocks
        ]

        example_specs = [
            ExampleSpec(
                input=ex.input_text,
                output=ex.output_text,
                description=ex.description,
            )
            for ex in builder.sections.examples
        ]

        schema_json: Optional[Union[str, Dict[str, Any]]] = None
        schema_mode: Literal["full", "concise", "tools_only"] = (
            builder.sections.schema_mode or "full"
        )
        if builder.sections.output_schema is not None:
            try:
                schema_json = builder.sections.output_schema.model_json_schema()
            except Exception:
                schema_json = str(builder.sections.output_schema)

        meta = dict(metadata or {})
        if builder.sections.output_schema is not None:
            meta.setdefault("schema_class_name", builder.sections.output_schema.__name__)

        return cls(
            version=version,
            name=name,
            description=description,
            role=builder.sections.role or None,
            goal=builder.sections.goal or None,
            context=context_specs,
            inputs=dict(builder.sections.inputs),
            tasks=list(builder.sections.tasks),
            constraints=list(builder.sections.constraints),
            output_format=builder.sections.output_format_text or None,
            output_schema=schema_json,
            schema_mode=schema_mode,
            examples=example_specs,
            verifications=list(builder.sections.verifications),
            user_template=builder._user_template,
            metadata=meta,
        )

    def to_yaml(self) -> str:
        """Serialize specification into clean YAML string."""
        import yaml

        data = self.model_dump(exclude_none=True)
        return yaml.dump(data, sort_keys=False, allow_unicode=True)

    def to_json(self, indent: int = 2) -> str:
        """Serialize specification into JSON string."""
        return self.model_dump_json(indent=indent, exclude_none=True)

    def save(self, path: Union[str, Path]) -> None:
        """Save specification to a YAML or JSON file based on extension."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".json":
            p.write_text(self.to_json(), encoding="utf-8")
        else:
            p.write_text(self.to_yaml(), encoding="utf-8")

    @classmethod
    def from_yaml(cls, content: str) -> PromptSpec:
        """Parse PromptSpec from a YAML string."""
        import yaml

        data = yaml.safe_load(content)
        if not isinstance(data, dict):
            raise ValueError("YAML content must parse into a mapping object.")
        return cls.model_validate(data)

    @classmethod
    def from_json(cls, content: str) -> PromptSpec:
        """Parse PromptSpec from a JSON string."""
        return cls.model_validate_json(content)

    @classmethod
    def json_schema(cls) -> Dict[str, Any]:
        """Return JSON Schema for declarative PromptSpec files (IDE autocomplete & validation)."""
        return cls.model_json_schema()

    @classmethod
    def load(cls, path: Union[str, Path]) -> PromptSpec:
        """Load and parse PromptSpec from a file path (.yaml, .yml, or .json)."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Prompt spec file not found: {p}")

        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".json":
            return cls.from_json(text)
        return cls.from_yaml(text)
