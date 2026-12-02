import logging
import re
import time
from typing import Dict, List, Optional, Tuple
from sqlalchemy.orm import Session
from app.core.config import settings
from app.generation.context_builder import build_context
from app.generation.exceptions import LLMGenerationError
from app.generation.llm_service import llm_service
from app.generation.prompts import PROMPT_VERSION, build_rag_messages
from app.generation.schemas import (
    CitedSource,
    GenerationRequest,
    GenerationRetrievalResult,
    RAGGenerationResult,
    SourceMappingEntry,
    StructuredGenerationOutput,
)
from app.retrieval.retriever import retrieve_chunks
from app.retrieval.schemas import RetrievalQuery

logger = logging.getLogger(__name__)

INSUFFICIENT_CONTEXT_RESPONSE = (
    "I'm sorry, I couldn't find enough information in our support documentation "
    "to answer your question."
)

_ZERO_WIDTH_CHARS_PATTERN = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_UNICODE_OPEN_BRACKET_PATTERN = re.compile(r"[【［]")
_UNICODE_CLOSE_BRACKET_PATTERN = re.compile(r"[】］]")

# Matches single or grouped bracketed source markers such as [S1], [s1], or [S1, S2]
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

    # Reject blank structured citation IDs and deduplicate while preserving order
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

    # Validate every structured citation ID exists in the supplied context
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

    # Extract inline canonical markers and verify consistency with structured citation_ids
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

    print("\n--- Step 2: Token Budget ---")
    print(f"Retrieved chunks: {context_result.original_chunk_count}")
    print(f"Included chunks: {context_result.included_chunk_count}")
    print(f"Budget excluded: {context_result.excluded_due_to_budget_count}")
    print(f"Token budget: {context_result.context_token_budget}")
    print(f"Estimated tokens: {context_result.estimated_context_tokens}")
    print(
        f"Budget respected: "
        f"{context_result.estimated_context_tokens <= context_result.context_token_budget}"
    )
    print("----------------------------\n")
    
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


def generate_rag_response(
    db: Session,
    request: GenerationRequest,
    timings_out: Optional[Dict[str, float]] = None,
) -> RAGGenerationResult:
    """
    Orchestrate end-to-end structured RAG generation:
    retrieval -> budget-aware context construction -> grounded prompt -> structured LLM generation -> citation resolution.
    Skips LLM invocation when no usable context fits within budget.
    """
    rag_start = time.perf_counter()
    timings: Dict[str, float] = timings_out if timings_out is not None else {}

    # Reset generation-stage timings so reused dicts never retain stale values
    timings["context_construction_ms"] = 0.0
    timings["prompt_construction_ms"] = 0.0
    timings["llm_generation_ms"] = 0.0
    timings["rag_total_ms"] = 0.0

    try:
        stage_result = retrieve_generation_context(
            db=db,
            request=request,
            timings_out=timings,
        )

        if not stage_result.has_context:
            rag_total_ms = round((time.perf_counter() - rag_start) * 1000, 2)
            timings["rag_total_ms"] = rag_total_ms

            logger.info(
                "RAG pipeline bypassed LLM due to insufficient context (prompt_version=%s, retrieved=%d, budget_excluded=%d, budget=%d, rag_total_ms=%.2f)",
                PROMPT_VERSION,
                stage_result.context_result.original_chunk_count,
                stage_result.context_result.excluded_due_to_budget_count,
                stage_result.context_result.context_token_budget,
                rag_total_ms,
            )

            return RAGGenerationResult(
                query=request.query,
                answer=INSUFFICIENT_CONTEXT_RESPONSE,
                citation_ids=[],
                cited_sources=[],
                prompt_version=PROMPT_VERSION,
                has_context=False,
                llm_called=False,
                citation_map={},
                retrieval_response=stage_result.retrieval_response,
                context_result=stage_result.context_result,
                llm_response=None,
                execution_time_ms=rag_total_ms,
            )

        messages = build_rag_messages(
            query=request.query,
            formatted_context=stage_result.context_result.formatted_context,
            timings_out=timings,
        )

        structured_llm_response = llm_service.generate_structured(
            messages=messages,
            timings_out=timings,
        )

        cleaned_answer, citation_ids, cited_sources = resolve_structured_citations(
            structured_output=structured_llm_response.parsed_output,
            citation_map=stage_result.context_result.citation_map,
        )

        rag_total_ms = round((time.perf_counter() - rag_start) * 1000, 2)
        timings["rag_total_ms"] = rag_total_ms

        logger.info(
            "RAG pipeline completed (prompt_version=%s, model=%s, chunks=%d, budget_excluded=%d, est_context_tokens=%d/%d, provider_input_tokens=%s, provider_output_tokens=%s, citations=%d, retrieval_ms=%.2f, llm_ms=%.2f, rag_total_ms=%.2f)",
            PROMPT_VERSION,
            structured_llm_response.model_name,
            stage_result.context_result.included_chunk_count,
            stage_result.context_result.excluded_due_to_budget_count,
            stage_result.context_result.estimated_context_tokens,
            stage_result.context_result.context_token_budget,
            structured_llm_response.input_tokens,
            structured_llm_response.output_tokens,
            len(cited_sources),
            stage_result.retrieval_response.execution_time_ms,
            structured_llm_response.execution_time_ms,
            rag_total_ms,
        )

        return RAGGenerationResult(
            query=request.query,
            answer=cleaned_answer,
            citation_ids=citation_ids,
            cited_sources=cited_sources,
            prompt_version=PROMPT_VERSION,
            has_context=True,
            llm_called=True,
            citation_map=stage_result.context_result.citation_map,
            retrieval_response=stage_result.retrieval_response,
            context_result=stage_result.context_result,
            llm_response=structured_llm_response,
            execution_time_ms=rag_total_ms,
        )
    finally:
        timings["rag_total_ms"] = round((time.perf_counter() - rag_start) * 1000, 2)