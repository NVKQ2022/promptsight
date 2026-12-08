"""LLM-as-Judge evaluator built natively on PromptBuilder and structured schemas."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple, cast

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from langchain_core.prompts import ChatPromptTemplate

from promptsight._compat import require_langchain_parsers, require_langchain_prompts
from promptsight.builder import PromptBuilder
from promptsight.eval.evaluators import Evaluator
from promptsight.eval.models import GoldenTestCase
from promptsight.middleware.grounding import StrictGroundingMiddleware

logger = logging.getLogger(__name__)


class LLMJudgeVerdict(BaseModel):
    """Structured grading decision from an impartial LLM-as-Judge evaluator."""

    correctness: Literal["pass", "fail", "partial"] = Field(
        description="Factual accuracy relative to expected output and source input"
    )
    completeness: Literal["pass", "fail", "partial"] = Field(
        description="Coverage of all specified grading criteria"
    )
    score: float = Field(ge=0.0, le=1.0, description="Normalized quality score in [0.0, 1.0]")
    passed: bool = Field(
        description="Whether candidate satisfies requirements without hallucination"
    )
    reasoning: str = Field(description="Concise 1-3 sentence justification grounded in evidence")
    evidence: Optional[str] = Field(
        default=None, description="Specific quoted excerpt or field supporting the verdict"
    )


def _stringify(val: Any) -> str:
    if val is None:
        return "(none)"
    if isinstance(val, BaseModel):
        return val.model_dump_json(indent=2)
    if isinstance(val, (dict, list)):
        return json.dumps(val, indent=2, default=str)
    return str(getattr(val, "content", val))


class LLMJudgeEvaluator(Evaluator):
    """Grades model outputs semantically against reference expectations and grading criteria."""

    def __init__(
        self,
        llm: Any,
        *,
        min_score: float = 0.7,
        extra_criteria: Optional[List[str]] = None,
    ) -> None:
        _, PydanticOutputParser, _ = require_langchain_parsers()
        self.llm = llm
        self.min_score = min_score
        self.extra_criteria = extra_criteria or []
        self.parser = PydanticOutputParser(pydantic_object=LLMJudgeVerdict)

        self.builder = (
            PromptBuilder()
            .role("Impartial Automated Prompt Evaluation Judge")
            .goal(
                "grade a candidate LLM response strictly on factual accuracy, grounding, and criteria adherence"
            )
            .inputs(
                test_input="Original test case input variables",
                expected_output="Reference expected output (if provided)",
                criteria="Explicit grading criteria",
                candidate_output="Candidate model response under evaluation",
            )
            .task(
                "Step 1: Compare <candidate_output> against <expected_output> and <test_input>.",
                "Step 2: Check every item in <criteria> strictly without bias toward verbosity.",
                "Step 3: Flag any ungrounded fabrication or refusal failure as fail.",
                "Step 4: Return a calibrated verdict adhering to LLMJudgeVerdict.",
            )
            .constraints(
                "Evaluate strictly based on factual correctness, grounding, and schema adherence rather than writing style.",
                "If <expected_output> is '(none)', rely on <criteria> and <test_input> solely.",
            )
            .output_schema(LLMJudgeVerdict, mode="concise")
            .verify(
                "Reasoning cites concrete evidence from candidate_output or test_input",
                "Score reflects actual criteria compliance",
            )
            .use(StrictGroundingMiddleware(allow_guessing=False))
        )

    def _invoke_judge(self, vars_payload: Dict[str, str]) -> LLMJudgeVerdict:
        prompt: ChatPromptTemplate = self.builder.build(strict=False, with_few_shot=False)
        if hasattr(self.llm, "with_structured_output"):
            try:
                chain = prompt | self.llm.with_structured_output(LLMJudgeVerdict)
                res = chain.invoke(vars_payload)
                if isinstance(res, LLMJudgeVerdict):
                    return res
            except (NotImplementedError, AttributeError, ValueError) as exc:
                logger.info("Structured output unavailable on judge LLM (%s); using parser.", exc)

        # Fallback: parser chain (escape format instructions strictly with allowed_variables=set())
        ChatPromptTemplate, _ = require_langchain_prompts()
        from promptsight.utils.escaping import escape_fstring_braces

        escaped_instructions = escape_fstring_braces(
            self.parser.get_format_instructions(), allowed_variables=set()
        )
        sys_msg = self.builder.render_system() + "\n\n" + escaped_instructions
        fallback_prompt = ChatPromptTemplate.from_messages(
            [("system", sys_msg), ("human", self.builder.render_user())]
        )
        chain = fallback_prompt | self.llm | self.parser
        return cast(LLMJudgeVerdict, chain.invoke(vars_payload))

    def evaluate(
        self, case: GoldenTestCase, actual_output: Any
    ) -> Tuple[bool, float, Dict[str, Any]]:
        merged_criteria = [*self.extra_criteria, *case.criteria]
        criteria_text = (
            "\n".join(f"- {c}" for c in merged_criteria)
            if merged_criteria
            else "- Accurate and grounded output"
        )

        vars_payload = {
            "test_input": _stringify(case.input_variables),
            "expected_output": _stringify(case.expected_output),
            "criteria": criteria_text,
            "candidate_output": _stringify(actual_output),
        }
        verdict = self._invoke_judge(vars_payload)
        passed = bool(verdict.passed and verdict.score >= self.min_score)
        return (
            passed,
            verdict.score,
            {
                "correctness": verdict.correctness,
                "completeness": verdict.completeness,
                "reasoning": verdict.reasoning,
                "evidence": verdict.evidence,
            },
        )
