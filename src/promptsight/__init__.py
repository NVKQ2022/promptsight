"""PromptSight — Production-grade prompt engineering built on LangChain."""

from promptsight.builder import PromptBuilder
from promptsight.chain import (
    ChainStrategy,
    ChainStrategyRegistry,
    JsonChainStrategy,
    PydanticChainStrategy,
    RawChainStrategy,
    StructuredChainStrategy,
    build_chain,
    register_chain_strategy,
)
from promptsight.compilers import (
    AnthropicCompiler,
    AnthropicPayload,
    OpenAICompiler,
    OpenAIMessage,
    PromptCompiler,
    RawTextCompiler,
)
from promptsight.config import PromptsightConfig, load_config
from promptsight.eval import (
    DEFAULT_EDGE_CASE_CATEGORIES,
    AsyncGoldenSetRunner,
    CoverageReport,
    GoldenSet,
    GoldenSetReport,
    GoldenSetRunner,
    GoldenTestCase,
    LLMJudgeEvaluator,
    LLMJudgeVerdict,
    ModelPricing,
    RegressionDiff,
    TokenUsage,
    build_edge_case_skeleton,
)
from promptsight.few_shot import ExampleSelector, StaticExampleSelector
from promptsight.meta import (
    AIPromptGenerator,
    GeneratedPromptSpec,
    generate_prompt_from_task,
    refine_prompt,
)
from promptsight.middleware import (
    AntiPatternValidator,
    ArbitraryConfidenceRule,
    AutoDelimiterMiddleware,
    BaseMiddleware,
    ConstraintsStyleRule,
    FailureModeMiddleware,
    FewShotSchemaConsistencyRule,
    IssueSeverity,
    Middleware,
    MissingFailureModeRule,
    ModelAdapterMiddleware,
    OutputFormatRule,
    PipelineComponent,
    PromptInjectionGuardMiddleware,
    PromptValidator,
    RoleAndGoalRule,
    SectionTransformer,
    StrictGroundingMiddleware,
    TaskClarityRule,
    TokenBudgetMiddleware,
    ValidationIssue,
    ValidationRule,
    VerificationChecklistRule,
)
from promptsight.presets import (
    DefaultAgentPlan,
    DefaultClassificationResult,
    DefaultRAGResult,
    ToolCallStep,
    create_agent_reasoner_prompt,
    create_classification_prompt,
    create_data_cleansing_prompt,
    create_extraction_prompt,
    create_rag_prompt,
)
from promptsight.renderers import MarkdownSectionRenderer, PromptRenderer
from promptsight.sections import ContextBlock, Example, PromptSections
from promptsight.spec import ContextBlockSpec, ExampleSpec, PromptSpec

__version__ = "0.1.0"

__all__ = [
    # Core Builder & Sections
    "PromptBuilder",
    "PromptSections",
    "ContextBlock",
    "Example",
    "ExampleSelector",
    "StaticExampleSelector",
    # Prompt-as-Code Specifications (Phase 2)
    "PromptSpec",
    "ContextBlockSpec",
    "ExampleSpec",
    # Renderers (SRP & DIP)
    "PromptRenderer",
    "MarkdownSectionRenderer",
    # Middleware & Segregated Protocols (ISP & LSP)
    "Middleware",
    "SectionTransformer",
    "PromptValidator",
    "PipelineComponent",
    "BaseMiddleware",
    "ValidationIssue",
    "IssueSeverity",
    # Validation Rules (SRP & OCP)
    "ValidationRule",
    "RoleAndGoalRule",
    "TaskClarityRule",
    "OutputFormatRule",
    "ConstraintsStyleRule",
    "VerificationChecklistRule",
    "FewShotSchemaConsistencyRule",
    "ArbitraryConfidenceRule",
    "MissingFailureModeRule",
    "AntiPatternValidator",
    "AutoDelimiterMiddleware",
    "StrictGroundingMiddleware",
    "FailureModeMiddleware",
    "TokenBudgetMiddleware",
    "PromptInjectionGuardMiddleware",
    "ModelAdapterMiddleware",
    # Chain Strategies (OCP & DIP)
    "build_chain",
    "ChainStrategy",
    "ChainStrategyRegistry",
    "StructuredChainStrategy",
    "PydanticChainStrategy",
    "JsonChainStrategy",
    "RawChainStrategy",
    "register_chain_strategy",
    # Presets
    "create_extraction_prompt",
    "create_classification_prompt",
    "DefaultClassificationResult",
    "create_rag_prompt",
    "DefaultRAGResult",
    "create_agent_reasoner_prompt",
    "DefaultAgentPlan",
    "ToolCallStep",
    "create_data_cleansing_prompt",
    # Multi-Provider Compilers (Phase 1)
    "PromptCompiler",
    "OpenAICompiler",
    "OpenAIMessage",
    "AnthropicCompiler",
    "AnthropicPayload",
    "RawTextCompiler",
    # Evaluation (Challenge 4, Phase 4 Async/Cost, Phase 7 Coverage/Diff/Judge)
    "GoldenSetRunner",
    "AsyncGoldenSetRunner",
    "GoldenSet",
    "GoldenTestCase",
    "GoldenSetReport",
    "RegressionDiff",
    "CoverageReport",
    "DEFAULT_EDGE_CASE_CATEGORIES",
    "build_edge_case_skeleton",
    "LLMJudgeEvaluator",
    "LLMJudgeVerdict",
    "ModelPricing",
    "TokenUsage",
    # Meta-Prompting & AI Prompt Generation (§20)
    "AIPromptGenerator",
    "generate_prompt_from_task",
    "refine_prompt",
    "GeneratedPromptSpec",
    # Project Config
    "PromptsightConfig",
    "load_config",
]
