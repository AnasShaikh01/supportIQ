import logging
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple
from sqlalchemy.orm import Session
from app.core.config import settings
from app.generation.context_builder import (
    _get_schema_token_overhead,
    build_context,
    count_estimated_tokens,
)
from app.generation.exceptions import LLMGenerationError
from app.generation.llm_service import llm_service
from app.generation.prompts import (
    PROMPT_VERSION,
    build_corrective_rag_messages,
    build_rag_messages,
)
from app.generation.schemas import (
    AnswerabilityStatus,
    CitedSource,
    GenerationRequest,
    GenerationRetrievalResult,
    RAGGenerationResult,
    SourceMappingEntry,
    StructuredGenerationOutput,
    StructuredLLMResponse,
)
from app.retrieval.retriever import retrieve_chunks
from app.retrieval.schemas import RetrievalQuery, RetrievalResponse

logger = logging.getLogger(__name__)

MAX_GENERATION_ATTEMPTS = 2

INSUFFICIENT_CONTEXT_RESPONSE = (
    "I'm sorry, I couldn't find enough information in our support documentation "
    "to answer your question."
)

_ZERO_WIDTH_CHARS_PATTERN = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_UNICODE_OPEN_BRACKET_PATTERN = re.compile(r"[【［]")
_UNICODE_CLOSE_BRACKET_PATTERN = re.compile(r"[】］]")

_INLINE_CITATION_GROUP_PATTERN = re.compile(
    r"\[([sS]\d+(?:\s*[,;]\s*[sS]\d+)*)\]"
)
_CANONICAL_CITATION_PATTERN = re.compile(r"\[(S\d+)\]")


def _normalize_inline_citations(answer: str) -> str:
    """
    Strip zero-width characters, normalize Unicode brackets (e.g., 【S1】 -> [S1]),
    and expand recognized inline citation variants (e.g., [s1] -> [S1],
    [S1, S2] -> [S1] [S2]) into canonical bracketed identifiers.
    """
    cleaned = _ZERO_WIDTH_CHARS_PATTERN.sub("", answer)
    cleaned = _UNICODE_OPEN_BRACKET_PATTERN.sub("[", cleaned)
    cleaned = _UNICODE_CLOSE_BRACKET_PATTERN.sub("]", cleaned)

    def _expand_group(match: re.Match[str]) -> str:
        parts = [part.strip().upper() for part in re.split(r"[,;]", match.group(1)) if part.strip()]
        return " ".join(f"[{cid}]" for cid in parts)

    return _INLINE_CITATION_GROUP_PATTERN.sub(_expand_group, cleaned)


def resolve_structured_citations(
    structured_output: StructuredGenerationOutput,
    citation_map: Dict[str, SourceMappingEntry],
) -> Tuple[str, List[str], List[CitedSource]]:
    """
    Validate and resolve structured citation IDs against the context citation map,
    normalize inline citation formatting, and verify consistency between structured
    citation_ids and inline markers in the answer.
    """
    normalized_answer = _normalize_inline_citations(structured_output.answer)

    deduped_ids: List[str] = []
    seen_ids: set[str] = set()
    for raw_id in structured_output.citation_ids:
        cleaned_raw = _ZERO_WIDTH_CHARS_PATTERN.sub("", raw_id) if isinstance(raw_id, str) else ""
        cid = cleaned_raw.strip().upper()
        if not cid:
            logger.error("LLM returned a blank or whitespace-only structured citation identifier.")
            raise LLMGenerationError(
                "Generated response contained a blank citation identifier."
            )
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        deduped_ids.append(cid)

    invalid_structured_ids = [cid for cid in deduped_ids if cid not in citation_map]
    if invalid_structured_ids:
        logger.error(
            "LLM returned unknown structured citation IDs: %s (available=%s)",
            invalid_structured_ids,
            list(citation_map.keys()),
        )
        raise LLMGenerationError(
            f"Generated response referenced invalid citation identifier(s): {', '.join(invalid_structured_ids)}"
        )

    inline_ids_ordered: List[str] = []
    seen_inline: set[str] = set()
    for cid in _CANONICAL_CITATION_PATTERN.findall(normalized_answer):
        if cid not in seen_inline:
            seen_inline.add(cid)
            inline_ids_ordered.append(cid)

    invalid_inline_ids = [cid for cid in inline_ids_ordered if cid not in citation_map]
    if invalid_inline_ids:
        logger.error(
            "LLM included unknown inline citation IDs in answer: %s (available=%s)",
            invalid_inline_ids,
            list(citation_map.keys()),
        )
        raise LLMGenerationError(
            f"Generated answer included invalid inline citation(s): {', '.join(invalid_inline_ids)}"
        )

    if seen_ids != seen_inline:
        logger.error(
            "Mismatch between structured citation_ids (%s) and inline answer citations (%s)",
            deduped_ids,
            inline_ids_ordered,
        )
        raise LLMGenerationError(
            "Generated response has inconsistent inline and structured citations."
        )

    cited_sources: List[CitedSource] = []
    for cid in deduped_ids:
        entry = citation_map[cid]
        cited_sources.append(
            CitedSource(
                citation_id=entry.citation_id,
                filename=entry.filename,
                document_id=entry.document_id,
                chunk_id=entry.chunk_id,
                page_number=entry.page_number,
                heading_path=entry.heading_path,
            )
        )

    return normalized_answer, deduped_ids, cited_sources


def _normalize_answerability_fields(
    structured_output: StructuredGenerationOutput,
) -> Tuple[List[str], Optional[str]]:
    """Clean whitespace from unanswered_aspects and optional clarification_question."""
    cleaned_aspects = [
        aspect.strip()
        for aspect in structured_output.unanswered_aspects
        if isinstance(aspect, str) and aspect.strip()
    ]
    raw_clarification = structured_output.clarification_question
    cleaned_clarification = (
        raw_clarification.strip()
        if isinstance(raw_clarification, str) and raw_clarification.strip()
        else None
    )
    return cleaned_aspects, cleaned_clarification


def _combine_token_counts(first: Optional[int], second: Optional[int]) -> Optional[int]:
    if first is None or second is None:
        return None
    return first + second


def _is_truncated_finish_reason(finish_reason: Optional[str]) -> bool:
    return finish_reason in {"length", "max_tokens"}


def _is_truncation_error(exc: LLMGenerationError) -> bool:
    return "truncated" in str(exc).lower()


def _fits_within_context_window(messages: List) -> bool:
    prompt_tokens = sum(count_estimated_tokens(str(msg.content)) for msg in messages)
    total_reserved = (
        prompt_tokens
        + _get_schema_token_overhead()
        + settings.LLM_MAX_TOKENS
        + settings.TOKEN_SAFETY_MARGIN
    )
    return total_reserved <= settings.LLM_CONTEXT_WINDOW


def retrieve_generation_context(
    db: Session,
    request: GenerationRequest,
    timings_out: Optional[Dict[str, float]] = None,
) -> GenerationRetrievalResult:
    """
    Execute the Phase 2 retrieval pipeline followed by model-aware token budgeting
    and structured context construction, returning preserved retrieval data,
    citation-mapped context, and a reliable has_context flag.
    """
    retrieval_query = RetrievalQuery(
        query=request.query,
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        top_k=settings.FINAL_TOP_K,
        metadata_filters=request.metadata_filters,
    )

    retrieval_response = retrieve_chunks(
        db=db,
        request=retrieval_query,
        timings_out=timings_out,
    )

    context_result = build_context(
        retrieval_response=retrieval_response,
        query=request.query,
        timings_out=timings_out,
    )

    result = GenerationRetrievalResult(
        retrieval_response=retrieval_response,
        context_result=context_result,
    )

    logger.info(
        "Generation retrieval and context stage completed (strategy=%s, retrieved=%d, included=%d, budget_excluded=%d, tokens=%d/%d, has_context=%s, retrieval_ms=%.2f, context_ms=%.2f)",
        retrieval_response.strategy,
        context_result.original_chunk_count,
        context_result.included_chunk_count,
        context_result.excluded_due_to_budget_count,
        context_result.estimated_context_tokens,
        context_result.context_token_budget,
        result.has_context,
        retrieval_response.execution_time_ms,
        context_result.execution_time_ms,
    )

    return result


def generate_from_retrieval(
    query: str,
    retrieval_response: RetrievalResponse,
    timings_out: Optional[Dict[str, float]] = None,
    history_text: Optional[str] = None,
    resolved_query: Optional[str] = None,
    detected_intents: Optional[Sequence[str]] = None,
    uncovered_requests: Optional[Sequence[str]] = None,
    rag_start_time: Optional[float] = None,
) -> RAGGenerationResult:
    """
    Run structured context building, grounded generation, response validation, and
    bounded corrective retry over an already-retrieved RetrievalResponse.
    Used by both stateless RAG and multi-intent conversational RAG.
    """
    from app.generation.response_validator import validate_structured_response

    rag_start = rag_start_time if rag_start_time is not None else time.perf_counter()
    timings: Dict[str, float] = timings_out if timings_out is not None else {}

    timings["context_construction_ms"] = 0.0
    timings["prompt_construction_ms"] = 0.0
    timings["llm_generation_ms"] = 0.0
    timings["response_validation_ms"] = 0.0
    timings["corrective_retry_ms"] = 0.0
    timings["rag_total_ms"] = 0.0

    try:
        context_result = build_context(
            retrieval_response=retrieval_response,
            query=query,
            timings_out=timings,
            history_text=history_text,
            resolved_query=resolved_query,
            detected_intents=detected_intents,
            uncovered_requests=uncovered_requests,
        )

        if not context_result.has_context:
            rag_total_ms = round((time.perf_counter() - rag_start) * 1000, 2)
            timings["rag_total_ms"] = rag_total_ms

            logger.info(
                "RAG pipeline bypassed LLM due to insufficient context (prompt_version=%s, status=%s, retrieved=%d, budget_excluded=%d, budget=%d, rag_total_ms=%.2f)",
                PROMPT_VERSION,
                AnswerabilityStatus.INSUFFICIENT_CONTEXT.value,
                context_result.original_chunk_count,
                context_result.excluded_due_to_budget_count,
                context_result.context_token_budget,
                rag_total_ms,
            )

            return RAGGenerationResult(
                query=query,
                answer=INSUFFICIENT_CONTEXT_RESPONSE,
                citation_ids=[],
                cited_sources=[],
                answerability_status=AnswerabilityStatus.INSUFFICIENT_CONTEXT,
                unanswered_aspects=[],
                clarification_question=None,
                escalation_recommended=False,
                prompt_version=PROMPT_VERSION,
                has_context=False,
                llm_called=False,
                generation_attempts=0,
                validation_result=None,
                citation_map={},
                retrieval_response=retrieval_response,
                context_result=context_result,
                llm_response=None,
                execution_time_ms=rag_total_ms,
            )

        messages = build_rag_messages(
            query=query,
            formatted_context=context_result.formatted_context,
            timings_out=timings,
            history_text=history_text,
            resolved_query=resolved_query,
            detected_intents=detected_intents,
            uncovered_requests=uncovered_requests,
        )

        if not _fits_within_context_window(messages):
            logger.error("Initial generation prompt exceeds model context window.")
            raise LLMGenerationError(
                "Generated prompt exceeded configured model context window."
            )

        # --- Attempt 1: Initial structured generation ---
        generation_attempts = 1
        attempt_1_timings: Dict[str, float] = {}
        first_llm_response: Optional[StructuredLLMResponse] = None
        previous_raw_response = ""
        validation_errors: List[str] = []

        try:
            first_llm_response = llm_service.generate_structured(
                messages=messages,
                timings_out=attempt_1_timings,
            )
            if _is_truncated_finish_reason(first_llm_response.finish_reason):
                logger.error(
                    "Initial generation truncated (finish_reason=%s); skipping corrective retry (model=%s)",
                    first_llm_response.finish_reason,
                    settings.LLM_MODEL_NAME,
                )
                raise LLMGenerationError(
                    "LLM structured response was truncated before completion."
                )
            previous_raw_response = (
                first_llm_response.raw_content
                or first_llm_response.parsed_output.model_dump_json()
            )
        except LLMGenerationError as exc:
            if _is_truncation_error(exc):
                logger.error(
                    "Initial generation truncated; skipping corrective retry (model=%s, llm_ms=%.2f)",
                    settings.LLM_MODEL_NAME,
                    attempt_1_timings.get("llm_generation_ms", 0.0),
                )
                raise
            validation_errors = [str(exc)]
            logger.warning(
                "Initial structured generation failed schema/parsing; scheduling corrective retry (error=%s)",
                exc,
            )
        finally:
            timings["llm_generation_ms"] = attempt_1_timings.get("llm_generation_ms", 0.0)

        accepted_llm_response: Optional[StructuredLLMResponse] = None
        accepted_validation = None
        cleaned_answer = ""
        citation_ids: List[str] = []
        cited_sources: List[CitedSource] = []

        if first_llm_response is not None:
            validation_res, cand_answer, cand_ids, cand_sources = validate_structured_response(
                structured_output=first_llm_response.parsed_output,
                citation_map=context_result.citation_map,
                finish_reason=first_llm_response.finish_reason,
                timings_out=timings,
            )
            if validation_res.is_valid and cand_answer is not None:
                accepted_llm_response = first_llm_response
                accepted_validation = validation_res
                cleaned_answer = cand_answer
                citation_ids = cand_ids
                cited_sources = cand_sources
            else:
                validation_errors = validation_res.errors

        # --- Attempt 2: Bounded single corrective retry ---
        if accepted_llm_response is None:
            if generation_attempts >= MAX_GENERATION_ATTEMPTS:
                raise LLMGenerationError("Maximum generation attempts exceeded.")

            retry_start = time.perf_counter()
            generation_attempts = 2

            corrective_messages = build_corrective_rag_messages(
                query=query,
                formatted_context=context_result.formatted_context,
                previous_response=previous_raw_response,
                validation_errors=validation_errors,
                timings_out=timings,
                history_text=history_text,
                resolved_query=resolved_query,
                detected_intents=detected_intents,
                uncovered_requests=uncovered_requests,
            )

            if not _fits_within_context_window(corrective_messages):
                timings["corrective_retry_ms"] = round((time.perf_counter() - retry_start) * 1000, 2)
                logger.error(
                    "Corrective prompt exceeds model context window; aborting retry (errors=%s)",
                    validation_errors,
                )
                raise LLMGenerationError(
                    "Generated response failed validation and corrective prompt exceeded context limits."
                )

            attempt_2_timings: Dict[str, float] = {}
            try:
                second_llm_response = llm_service.generate_structured(
                    messages=corrective_messages,
                    timings_out=attempt_2_timings,
                )
            finally:
                retry_llm_ms = attempt_2_timings.get("llm_generation_ms", 0.0)
                timings["llm_generation_ms"] = round(
                    timings["llm_generation_ms"] + retry_llm_ms, 2
                )
                timings["corrective_retry_ms"] = round((time.perf_counter() - retry_start) * 1000, 2)

            retry_validation, cand_answer, cand_ids, cand_sources = validate_structured_response(
                structured_output=second_llm_response.parsed_output,
                citation_map=context_result.citation_map,
                finish_reason=second_llm_response.finish_reason,
                timings_out=timings,
            )

            if not retry_validation.is_valid or cand_answer is None:
                logger.error(
                    "Corrective generation failed validation; returning controlled failure (attempts=%d, initial_errors=%s, retry_errors=%s)",
                    generation_attempts,
                    validation_errors,
                    retry_validation.errors,
                )
                raise LLMGenerationError(
                    "Generated response failed validation after corrective retry."
                )

            attempt_1_llm_ms = (
                first_llm_response.execution_time_ms
                if first_llm_response is not None
                else attempt_1_timings.get("llm_generation_ms", 0.0)
            )
            combined_llm_ms = round(attempt_1_llm_ms + second_llm_response.execution_time_ms, 2)

            combined_input_tokens = _combine_token_counts(
                first_llm_response.input_tokens if first_llm_response is not None else None,
                second_llm_response.input_tokens,
            )
            combined_output_tokens = _combine_token_counts(
                first_llm_response.output_tokens if first_llm_response is not None else None,
                second_llm_response.output_tokens,
            )
            combined_total_tokens = _combine_token_counts(
                first_llm_response.total_tokens if first_llm_response is not None else None,
                second_llm_response.total_tokens,
            )

            accepted_llm_response = second_llm_response.model_copy(
                update={
                    "input_tokens": combined_input_tokens,
                    "output_tokens": combined_output_tokens,
                    "total_tokens": combined_total_tokens,
                    "execution_time_ms": combined_llm_ms,
                }
            )
            accepted_validation = retry_validation
            cleaned_answer = cand_answer
            citation_ids = cand_ids
            cited_sources = cand_sources

        parsed_output = accepted_llm_response.parsed_output
        unanswered_aspects, clarification_question = _normalize_answerability_fields(parsed_output)

        rag_total_ms = round((time.perf_counter() - rag_start) * 1000, 2)
        timings["rag_total_ms"] = rag_total_ms

        logger.info(
            "RAG pipeline completed (prompt_version=%s, model=%s, attempts=%d, status=%s, escalation=%s, chunks=%d, budget_excluded=%d, est_context_tokens=%d/%d, provider_input_tokens=%s, provider_output_tokens=%s, citations=%d, retrieval_ms=%.2f, validation_ms=%.2f, retry_ms=%.2f, llm_ms=%.2f, rag_total_ms=%.2f)",
            PROMPT_VERSION,
            accepted_llm_response.model_name,
            generation_attempts,
            parsed_output.answerability_status.value,
            parsed_output.escalation_recommended,
            context_result.included_chunk_count,
            context_result.excluded_due_to_budget_count,
            context_result.estimated_context_tokens,
            context_result.context_token_budget,
            accepted_llm_response.input_tokens,
            accepted_llm_response.output_tokens,
            len(cited_sources),
            retrieval_response.execution_time_ms,
            timings["response_validation_ms"],
            timings["corrective_retry_ms"],
            accepted_llm_response.execution_time_ms,
            rag_total_ms,
        )

        return RAGGenerationResult(
            query=query,
            answer=cleaned_answer,
            citation_ids=citation_ids,
            cited_sources=cited_sources,
            answerability_status=parsed_output.answerability_status,
            unanswered_aspects=unanswered_aspects,
            clarification_question=clarification_question,
            escalation_recommended=parsed_output.escalation_recommended,
            prompt_version=PROMPT_VERSION,
            has_context=True,
            llm_called=True,
            generation_attempts=generation_attempts,
            validation_result=accepted_validation,
            citation_map=context_result.citation_map,
            retrieval_response=retrieval_response,
            context_result=context_result,
            llm_response=accepted_llm_response,
            execution_time_ms=rag_total_ms,
        )
    finally:
        timings["rag_total_ms"] = round((time.perf_counter() - rag_start) * 1000, 2)


def generate_rag_response(
    db: Session,
    request: GenerationRequest,
    timings_out: Optional[Dict[str, float]] = None,
) -> RAGGenerationResult:
    """
    Orchestrate end-to-end stateless structured RAG generation with answerability
    classification, runtime response validation, and bounded corrective retry.
    """
    rag_start = time.perf_counter()
    timings: Dict[str, float] = timings_out if timings_out is not None else {}

    retrieval_query = RetrievalQuery(
        query=request.query,
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        top_k=settings.FINAL_TOP_K,
        metadata_filters=request.metadata_filters,
    )

    retrieval_response = retrieve_chunks(
        db=db,
        request=retrieval_query,
        timings_out=timings,
    )

    return generate_from_retrieval(
        query=request.query,
        retrieval_response=retrieval_response,
        timings_out=timings,
        rag_start_time=rag_start,
    )