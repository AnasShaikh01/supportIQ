import logging
import re
import time
from typing import Dict, List, Optional, Tuple
from app.generation.exceptions import LLMGenerationError
from app.generation.pipeline import resolve_structured_citations
from app.generation.schemas import (
    AnswerabilityStatus,
    CitedSource,
    ResponseValidationResult,
    SourceMappingEntry,
    StructuredGenerationOutput,
)

logger = logging.getLogger(__name__)

# Matches factual claims containing numbers, currency, percentages, or time units
_FACTUAL_QUANTIFIER_PATTERN = re.compile(
    r"(?:\$\s*\d+|\b\d+(?:\.\d+)?\s*(?:%|percent|days?|business\s+days?|hours?|weeks?|months?|years?)\b)",
    re.IGNORECASE,
)


def validate_structured_response(
    structured_output: StructuredGenerationOutput,
    citation_map: Dict[str, SourceMappingEntry],
    finish_reason: Optional[str] = None,
    timings_out: Optional[Dict[str, float]] = None,
) -> Tuple[ResponseValidationResult, Optional[str], List[str], List[CitedSource]]:
    """
    Validate logical consistency across answerability_status, citations,
    unanswered_aspects, clarification_question, and escalation_recommended.
    Accumulates 'response_validation_ms' in timings_out when provided.
    """
    start_time = time.perf_counter()
    errors: List[str] = []

    cleaned_answer: Optional[str] = None
    resolved_ids: List[str] = []
    cited_sources: List[CitedSource] = []

    try:
        if finish_reason in {"length", "max_tokens"}:
            errors.append("Generated response was truncated before completion.")

        if not structured_output.answer or not structured_output.answer.strip():
            errors.append("Generated answer cannot be empty.")

        # 1. Structural citation normalization & consistency check
        try:
            cleaned_answer, resolved_ids, cited_sources = resolve_structured_citations(
                structured_output=structured_output,
                citation_map=citation_map,
            )
        except LLMGenerationError as exc:
            errors.append(str(exc))

        # 2. Validate unanswered_aspects hygiene (no blank or duplicate entries)
        seen_aspects: set[str] = set()
        for raw_aspect in structured_output.unanswered_aspects:
            if not isinstance(raw_aspect, str) or not raw_aspect.strip():
                errors.append("unanswered_aspects must not contain blank entries.")
                break
            normalized_aspect = raw_aspect.strip().lower()
            if normalized_aspect in seen_aspects:
                errors.append(
                    f"unanswered_aspects contains duplicate entry: '{raw_aspect.strip()}'."
                )
                break
            seen_aspects.add(normalized_aspect)

        # 3. Validate clarification_question hygiene & consistency with answer text
        raw_clarification = structured_output.clarification_question
        has_clarification = isinstance(raw_clarification, str) and bool(raw_clarification.strip())
        if isinstance(raw_clarification, str) and not raw_clarification.strip():
            errors.append("clarification_question cannot be blank whitespace; use null when absent.")

        answer_for_checks = cleaned_answer if cleaned_answer is not None else structured_output.answer
        if has_clarification and "?" not in answer_for_checks:
            errors.append(
                "clarification_question is populated, but customer-facing answer does not ask a clarifying question."
            )

        # 4. Validate status-specific logical invariants
        status = structured_output.answerability_status
        has_citations = len(resolved_ids) > 0
        has_unanswered = len(structured_output.unanswered_aspects) > 0

        if status == AnswerabilityStatus.ANSWERABLE:
            if not has_citations:
                errors.append("answerable responses must cite at least one supporting source.")
            if has_unanswered:
                errors.append("answerable responses must have an empty unanswered_aspects list.")
            if has_clarification:
                errors.append("answerable responses must not include a clarification_question.")

        elif status == AnswerabilityStatus.PARTIALLY_ANSWERABLE:
            if not has_citations:
                errors.append("partially_answerable responses must cite at least one supporting source.")
            if not has_unanswered:
                errors.append("partially_answerable responses must list at least one item in unanswered_aspects.")
            if has_clarification:
                errors.append("partially_answerable responses must not include a clarification_question.")

        elif status == AnswerabilityStatus.INSUFFICIENT_CONTEXT:
          if has_clarification:
              errors.append(
                  "insufficient_context responses must not include a clarification_question."
              )
          if not has_citations and _FACTUAL_QUANTIFIER_PATTERN.search(answer_for_checks):
              errors.append(
                  "insufficient_context responses making specific factual claims must include citations."
              )

        elif status == AnswerabilityStatus.OUT_OF_DOMAIN:
            if has_citations:
                errors.append("out_of_domain responses must not include citations.")
            if has_unanswered:
                errors.append("out_of_domain responses must have an empty unanswered_aspects list.")
            if has_clarification:
                errors.append("out_of_domain responses must not include a clarification_question.")

        elif status == AnswerabilityStatus.CONFLICTING_INFORMATION:
            if not has_citations:
                errors.append("conflicting_information responses must include citations for the conflicting rules.")
            if not structured_output.escalation_recommended:
                errors.append("conflicting_information responses must set escalation_recommended to true.")
            if has_clarification:
                errors.append("conflicting_information responses must not include a clarification_question.")

        elif status == AnswerabilityStatus.CLARIFICATION_REQUIRED:
            if not has_clarification:
                errors.append("clarification_required responses must provide a non-empty clarification_question.")
            if not has_citations and _FACTUAL_QUANTIFIER_PATTERN.search(answer_for_checks):
                errors.append(
                    "clarification_required responses making specific factual claims must include citations."
                )

        validation_result = ResponseValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
        )

        if not validation_result.is_valid:
            logger.warning(
                "Structured response failed validation (status=%s, error_count=%d, errors=%s)",
                status.value,
                len(errors),
                errors,
            )

        return validation_result, cleaned_answer, resolved_ids, cited_sources
    finally:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        if timings_out is not None:
            timings_out["response_validation_ms"] = round(
                timings_out.get("response_validation_ms", 0.0) + elapsed_ms, 2
            )