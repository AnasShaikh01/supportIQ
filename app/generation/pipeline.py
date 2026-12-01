import logging
import re
import time
from typing import Dict, List, Optional, Tuple
from sqlalchemy.orm import Session
from app.core.config import settings
from app.generation.context_builder import build_context
from app.generation.llm_service import llm_service
from app.generation.prompts import PROMPT_VERSION, build_rag_messages
from app.generation.schemas import (
    CitedSource,
    GenerationRequest,
    GenerationRetrievalResult,
    RAGGenerationResult,
    SourceMappingEntry,
)
from app.retrieval.retriever import retrieve_chunks
from app.retrieval.schemas import RetrievalQuery

logger = logging.getLogger(__name__)

INSUFFICIENT_CONTEXT_RESPONSE = (
    "I'm sorry, I couldn't find enough information in our support documentation "
    "to answer your question."
)

_CITATION_BRACKET_PATTERN = re.compile(r"\s*\[(S\d+(?:\s*,\s*S\d+)*)\]")


def resolve_and_clean_citations(
    answer: str,
    citation_map: Dict[str, SourceMappingEntry],
) -> Tuple[str, List[CitedSource]]:
    """
    Extract citation identifiers referenced in the generated answer (e.g., [S1], [S1, S2]),
    resolve valid ones against the citation map in order of appearance, and strip any
    unknown citation markers (e.g., [S99]) from the customer-facing answer text.
    """
    if not answer:
        return "", []

    seen_ids: set[str] = set()
    cited_sources: List[CitedSource] = []

    def _replace_bracket(match: re.Match[str]) -> str:
        full_match = match.group(0)
        leading_ws = full_match[: len(full_match) - len(full_match.lstrip())]
        raw_ids = [raw_id.strip() for raw_id in match.group(1).split(",")]

        valid_ids: List[str] = []
        for cid in raw_ids:
            if cid not in citation_map:
                logger.warning("Stripped unknown citation identifier '%s' from generated answer.", cid)
                continue

            valid_ids.append(cid)
            if cid not in seen_ids:
                seen_ids.add(cid)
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

        if not valid_ids:
            return ""

        return f"{leading_ws}[{', '.join(valid_ids)}]"

    cleaned_answer = _CITATION_BRACKET_PATTERN.sub(_replace_bracket, answer).strip()
    return cleaned_answer, cited_sources


def retrieve_generation_context(
    db: Session,
    request: GenerationRequest,
    timings_out: Optional[Dict[str, float]] = None,
) -> GenerationRetrievalResult:
    """
    Execute the Phase 2 retrieval pipeline followed by structured context
    construction, returning preserved retrieval data, citation-mapped context,
    and a reliable has_context flag to gate downstream LLM invocation.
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
        timings_out=timings_out,
    )

    result = GenerationRetrievalResult(
        retrieval_response=retrieval_response,
        context_result=context_result,
    )

    logger.info(
        "Generation retrieval and context stage completed (strategy=%s, retrieved=%d, included=%d, has_context=%s, retrieval_ms=%.2f, context_ms=%.2f)",
        retrieval_response.strategy,
        context_result.original_chunk_count,
        context_result.included_chunk_count,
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
    Orchestrate end-to-end baseline RAG generation:
    retrieval -> context construction -> grounded prompt -> LLM generation.
    Skips LLM invocation when no usable context is retrieved.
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
                "RAG pipeline bypassed LLM due to insufficient context (prompt_version=%s, rag_total_ms=%.2f)",
                PROMPT_VERSION,
                rag_total_ms,
            )

            return RAGGenerationResult(
                query=request.query,
                answer=INSUFFICIENT_CONTEXT_RESPONSE,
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

        llm_response = llm_service.generate(
            messages=messages,
            timings_out=timings,
        )

        rag_total_ms = round((time.perf_counter() - rag_start) * 1000, 2)
        timings["rag_total_ms"] = rag_total_ms

        logger.info(
            "RAG pipeline completed (prompt_version=%s, model=%s, chunks=%d, retrieval_ms=%.2f, llm_ms=%.2f, rag_total_ms=%.2f)",
            PROMPT_VERSION,
            llm_response.model_name,
            stage_result.context_result.included_chunk_count,
            stage_result.retrieval_response.execution_time_ms,
            llm_response.execution_time_ms,
            rag_total_ms,
        )

        return RAGGenerationResult(
            query=request.query,
            answer=llm_response.content.strip(),
            prompt_version=PROMPT_VERSION,
            has_context=True,
            llm_called=True,
            citation_map=stage_result.context_result.citation_map,
            retrieval_response=stage_result.retrieval_response,
            context_result=stage_result.context_result,
            llm_response=llm_response,
            execution_time_ms=rag_total_ms,
        )
    finally:
        timings["rag_total_ms"] = round((time.perf_counter() - rag_start) * 1000, 2)