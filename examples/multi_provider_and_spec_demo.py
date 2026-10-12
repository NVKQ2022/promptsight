"""Demo: Multi-Provider Compilers and Declarative YAML Prompt-as-Code.

This demo demonstrates how PromptSight decouples prompt engineering from
any single LLM framework, compiling declarative prompts into:
1. Declarative PromptSpec (Prompt-as-Code)
2. OpenAI / LiteLLM message list format
3. Anthropic Claude with Prompt Caching breakpoints
4. Raw string format for local LLMs
5. Tool definitions for structured extraction
"""

import json

from pydantic import BaseModel, Field

from promptsight import PromptBuilder


class SecurityFinding(BaseModel):
    """Structured security vulnerability finding."""

    cwe_id: str = Field(description="Common Weakness Enumeration ID (e.g., CWE-89)")
    severity: str = Field(description="Severity rating: Critical, High, Medium, Low")
    description: str = Field(description="Summary of the vulnerability")
    remediation: str = Field(description="Recommended fix")


def main() -> None:
    print("=" * 70)
    print(" ✍️ PromptSight: Multi-Provider & Prompt-as-Code Showcase")
    print("=" * 70)

    # 1. Define prompt using the fluent Builder pattern
    builder = (
        PromptBuilder()
        .role("Senior Application Security Engineer")
        .goal("perform static analysis on Python code snippets")
        .context(
            content="Target environment: Python 3.12, FastAPI backend, PostgreSQL 16.",
            tag="env_context",
        )
        .inputs(code_snippet="Source code snippet to audit")
        .task(
            "Step 1: Parse AST and locate data flow from untrusted user inputs.",
            "Step 2: Check for SQL injection, command execution, and deserialization flaws.",
            "Step 3: Extract structured findings strictly adhering to the schema.",
        )
        .constraints(
            "Only report vulnerabilities directly verifiable in the snippet.",
            "Do not invent speculative issues or hallucinations.",
        )
        .example(
            input_data={"code_snippet": "cursor.execute(f'SELECT * FROM users WHERE id = {uid}')"},
            output_data={
                "cwe_id": "CWE-89",
                "severity": "Critical",
                "description": "Direct string interpolation in SQL query leads to SQL Injection.",
                "remediation": "Use parameterized queries: cursor.execute('SELECT * FROM users WHERE id = %s', (uid,))",
            },
            description="SQL Injection example",
        )
        .output_schema(SecurityFinding, mode="concise")
        .verify(
            "Every finding cites exact lines and variables.",
            "Remediation follows secure coding best practices.",
        )
    )

    # 2. Prompt-as-Code: Export to Declarative YAML
    print("\n--- 1. Declarative Prompt-as-Code (YAML) ---")
    yaml_spec = builder.to_yaml(name="AppSecCodeAuditor")
    print(yaml_spec)

    # 3. Restore builder from YAML
    restored_builder = PromptBuilder.from_yaml(yaml_spec, schema=SecurityFinding)
    print("✅ Successfully restored PromptBuilder from YAML!")

    # 4. Multi-Provider Export: OpenAI / LiteLLM / Ollama
    print("\n--- 2. OpenAI / LiteLLM Messages API ---")
    openai_messages = restored_builder.to_messages(
        variables={"code_snippet": "os.system('rm -rf ' + user_input_dir)"}
    )
    for idx, msg in enumerate(openai_messages, 1):
        preview = msg["content"][:80].replace("\n", " ") + "..."
        print(f"Message {idx} [{msg['role']}]: {preview}")

    # OpenAI Tool definition
    openai_tool = restored_builder.to_openai_tool()
    print("\nOpenAI Function Tool Definition:")
    print(json.dumps(openai_tool, indent=2)[:300] + "\n... (truncated)")

    # 5. Multi-Provider Export: Anthropic Claude with Prompt Caching
    print("\n--- 3. Anthropic Claude API (with Prompt Caching) ---")
    anthropic_payload = restored_builder.to_anthropic(
        variables={"code_snippet": "eval(user_expression)"},
        cache_system=True,
        cache_few_shot=True,
        include_tool=True,
    )

    print("System Cache Breakpoint:")
    print(f"  Type: {anthropic_payload.system[0]['type']}")
    print(f"  Cache Control: {anthropic_payload.system[0]['cache_control']}")

    print("\nAnthropic Tool Definition:")
    print(json.dumps(anthropic_payload.tools[0], indent=2)[:300] + "\n... (truncated)")

    # 6. Multi-Provider Export: Raw text for local LLMs
    print("\n--- 4. Raw Text Export (for local LLMs / Ollama) ---")
    raw_prompt = restored_builder.to_raw(
        variables={"code_snippet": "pickle.loads(untrusted_bytes)"}
    )
    print(f"Total prompt length: {len(raw_prompt)} characters.")
    print("Preview:\n" + raw_prompt[:350] + "\n...")


if __name__ == "__main__":
    main()
