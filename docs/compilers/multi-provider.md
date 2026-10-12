# 🌐 Multi-Provider Compilers (Zero Lock-In)

PromptSight is designed to be **provider-agnostic**. While it provides seamless integration with LangChain LCEL, it can directly compile prompts into native payloads for OpenAI, Anthropic, LiteLLM, Ollama, and raw string completion engines without requiring LangChain runtime dependencies.

---

## 1. OpenAI, LiteLLM & Ollama (`to_messages()`)

Compile prompts into standard chat message dictionaries (`[{"role": "system"|"user"|"assistant", "content": "..."}]`):

```python
from promptsight import PromptBuilder

builder = (
    PromptBuilder()
    .role("Financial Analyst")
    .goal("extract company ticker symbols")
    .inputs("news_article")
    .task("Identify all NASDAQ ticker symbols in the article.")
    .example("Apple reported Q3 earnings.", '{"tickers": ["AAPL"]}')
)

# Compile to OpenAI chat format with runtime variable interpolation
messages = builder.to_messages(
    variables={"news_article": "Microsoft announced Copilot updates today."}
)

# Pass directly to openai.OpenAI() client:
# response = client.chat.completions.create(
#     model="gpt-4o",
#     messages=messages,
# )
```

### Function & Tool Calling Schemas

If you configure an `output_schema(MyModel)`, you can export it directly as an OpenAI tool:

```python
tool_def = builder.to_openai_tool(name="extract_tickers")
# response = client.chat.completions.create(
#     model="gpt-4o",
#     messages=messages,
#     tools=[tool_def],
# )
```

---

## 2. Anthropic Claude with Prompt Caching (`to_anthropic()`)

Anthropic offers **Prompt Caching**, which cuts token input costs by up to **90%** and reduces latency by up to **80%** when reusing static prompts.

PromptSight automatically structures Anthropic payloads with the necessary `cache_control` breakpoints:

```python
builder = (
    PromptBuilder()
    .role("Lead Code Reviewer")
    .goal("audit pull request diffs")
    .task("Detect potential race conditions and memory leaks.")
    .example("diff snippet 1", "review output 1")
    .example("diff snippet 2", "review output 2")
    .output_schema(ReviewReport)
)

# Export with prompt caching on system prompt and few-shot examples
payload = builder.to_anthropic(
    variables={"diff": "..."},
    cache_system=True,      # Breakpoint 1: Static system instructions
    cache_few_shot=True,    # Breakpoint 2: Static few-shot demonstration
    include_tool=True,      # Generates Anthropic input_schema
)

# Unpack directly into Anthropic SDK:
# response = anthropic_client.messages.create(
#     model="claude-3-5-sonnet-20241022",
#     max_tokens=1024,
#     **payload.to_dict(),
# )
```

---

## 3. Raw Text & Completion Models (`to_raw()`)

For completion APIs, local models (Llama 3, Mistral via vLLM or Ollama), or plain string workflows:

```python
prompt_text = builder.to_raw(
    variables={"user_input": "Run diagnostics on cluster-b"},
    delimiter="\n\n",
)
```
