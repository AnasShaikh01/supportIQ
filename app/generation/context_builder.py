from functools import lru_cache
import json
import logging
import time
from typing import Dict, List, Optional, Sequence
import tiktoken
from app.core.config import settings
from app.generation.prompts import build_rag_prompt_skeleton, escape_xml_delimiters
from app.generation.schemas import (
    ContextBuildResult,
    DuplicateSourceReference,
    RetrievalScores,
    SourceMappingEntry,
    StructuredGenerationOutput,
)
from app.retrieval.schemas import ChunkResult, RetrievalResponse

logger = logging.getLogger(__name__)

_BLOCK_SEPARATOR = "\n\n---\n\n"


@lru_cache(maxsize=1)
def _get_tokenizer() -> tiktoken.Encoding:
    """Initialize and cache the o200k_base tokenizer once per process."""
    return tiktoken.get_encoding("o200k_base")


@lru_cache(maxsize=1)
def _get_schema_token_overhead() -> int:
    """Estimate token overhead of the structured output JSON schema once per process."""
    schema_json = json.dumps(
        StructuredGenerationOutput.model_json_schema(),
        separators=(",", ":"),
    )
    return len(_get_tokenizer().encode(schema_json, disallowed_special=()))


def count_estimated_tokens(text: str) -> int:
    """Return estimated token count using o200k_base without failing on special-token literals."""
    if not text:
        return 0
    return len(_get_tokenizer().encode(text, disallowed_special=()))


def calculate_context_token_budget(
    query: str = "",
    history_text: Optional[str] = None,
    resolved_query: Optional[str] = None,
    detected_intents: Optional[Sequence[str]] = None,
    uncovered_requests: Optional[Sequence[str]] = None,
) -> int:
    """
    Calculate the available evidence token budget accounting for system instructions,
    optional conversation history, queries, schema overhead, max output, and safety margin:
    available_budget = max(0, context_window - prompt_tokens - schema_tokens - max_output_tokens - safety_margin)
    context_budget = min(max_context_tokens, available_budget)
    """
    skeleton_messages = build_rag_prompt_skeleton(
        query=query,
        history_text=history_text,
        resolved_query=resolved_query,
        detected_intents=detected_intents,
        uncovered_requests=uncovered_requests,
    )
    prompt_tokens = sum(
        count_estimated_tokens(str(msg.content)) for msg in skeleton_messages
    )
    schema_tokens = _get_schema_token_overhead()

    available_budget = max(
        0,
        settings.LLM_CONTEXT_WINDOW
        - prompt_tokens
        - schema_tokens
        - settings.LLM_MAX_TOKENS
        - settings.TOKEN_SAFETY_MARGIN,
    )
    return min(settings.MAX_CONTEXT_TOKENS, available_budget)


def _extract_heading_path(raw_heading: object) -> List[str]:
    if isinstance(raw_heading, list):
        return [str(h).strip() for h in raw_heading if str(h).strip()]
    if isinstance(raw_heading, str) and raw_heading.strip():
        return [raw_heading.strip()]
    return []


def _extract_int_or_none(value: object) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _extract_str_or_none(value: object) -> Optional[str]:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _build_scores(chunk: ChunkResult) -> RetrievalScores:
    return RetrievalScores(
        similarity_score=chunk.similarity_score,
        keyword_score=chunk.keyword_score,
        rrf_score=chunk.rrf_score,
        rerank_score=chunk.rerank_score,
    )


def _format_evidence_block(
    citation_id: str,
    filename: Optional[str],
    page_number: Optional[int],
    heading_path: List[str],
    content: str,
) -> str:
    header_lines: List[str] = [f"[{citation_id}]"]
    header_lines.append(f"Source: {filename or 'Unknown document'}")

    if page_number is not None:
        header_lines.append(f"Page: {page_number}")

    if heading_path:
        header_lines.append(f"Section: {' > '.join(heading_path)}")

    header_block = "\n".join(header_lines)
    return f"{header_block}\n\nContent:\n{content}"


def build_context(
    retrieval_response: RetrievalResponse,
    query: Optional[str] = None,
    timings_out: Optional[Dict[str, float]] = None,
    history_text: Optional[str] = None,
    resolved_query: Optional[str] = None,
    detected_intents: Optional[Sequence[str]] = None,
    uncovered_requests: Optional[Sequence[str]] = None,
) -> ContextBuildResult:
    """
    Construct a rank-preserving, deduplicated, budget-aware, citation-tagged
    context string and provenance mapping from a Phase 2 RetrievalResponse.
    """
    start_time = time.perf_counter()

    effective_query = query if query is not None else retrieval_response.query
    context_token_budget = calculate_context_token_budget(
        query=effective_query,
        history_text=history_text,
        resolved_query=resolved_query,
        detected_intents=detected_intents,
        uncovered_requests=uncovered_requests,
    )

    original_chunk_count = len(retrieval_response.results)
    unique_candidates: List[
        tuple[ChunkResult, str, Optional[str], Optional[int], Optional[int], List[str], RetrievalScores]
    ] = []
    candidate_index_by_content: Dict[str, int] = {}
    candidate_duplicates: List[List[DuplicateSourceReference]] = []
    removed_duplicate_count = 0

    for chunk in retrieval_response.results:
        cleaned_content = chunk.content.strip()
        if not cleaned_content:
            continue

        meta = chunk.metadata or {}
        filename = _extract_str_or_none(meta.get("filename"))
        page_number = _extract_int_or_none(meta.get("page_number"))
        chunk_index = _extract_int_or_none(meta.get("chunk_index"))
        heading_path = _extract_heading_path(meta.get("heading_path"))
        scores = _build_scores(chunk)

        if cleaned_content in candidate_index_by_content:
            primary_idx = candidate_index_by_content[cleaned_content]
            candidate_duplicates[primary_idx].append(
                DuplicateSourceReference(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    filename=filename,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    heading_path=heading_path,
                    retrieval_scores=scores,
                )
            )
            removed_duplicate_count += 1
            continue

        candidate_index_by_content[cleaned_content] = len(unique_candidates)
        unique_candidates.append(
            (chunk, cleaned_content, filename, page_number, chunk_index, heading_path, scores)
        )
        candidate_duplicates.append([])

    citation_map: Dict[str, SourceMappingEntry] = {}
    formatted_blocks: List[str] = []
    escaped_blocks: List[str] = []
    excluded_due_to_budget_count = 0
    estimated_context_tokens = 0

    for idx, (chunk, cleaned_content, filename, page_number, chunk_index, heading_path, scores) in enumerate(
        unique_candidates
    ):
        tentative_citation_id = f"S{len(citation_map) + 1}"
        candidate_block = _format_evidence_block(
            citation_id=tentative_citation_id,
            filename=filename,
            page_number=page_number,
            heading_path=heading_path,
            content=cleaned_content,
        )
        candidate_escaped_block = escape_xml_delimiters(candidate_block)

        if not escaped_blocks:
            trial_escaped_context = candidate_escaped_block
        else:
            trial_escaped_context = (
                _BLOCK_SEPARATOR.join(escaped_blocks)
                + _BLOCK_SEPARATOR
                + candidate_escaped_block
            )

        trial_tokens = count_estimated_tokens(trial_escaped_context)

        if trial_tokens > context_token_budget:
            excluded_due_to_budget_count += 1
            continue

        citation_map[tentative_citation_id] = SourceMappingEntry(
            citation_id=tentative_citation_id,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=filename,
            page_number=page_number,
            chunk_index=chunk_index,
            heading_path=heading_path,
            retrieval_scores=scores,
            duplicate_sources=candidate_duplicates[idx],
        )
        formatted_blocks.append(candidate_block)
        escaped_blocks.append(candidate_escaped_block)
        estimated_context_tokens = trial_tokens

    formatted_context = _BLOCK_SEPARATOR.join(formatted_blocks)
    execution_time_ms = round((time.perf_counter() - start_time) * 1000, 2)

    if timings_out is not None:
        timings_out["context_construction_ms"] = execution_time_ms

    result = ContextBuildResult(
        formatted_context=formatted_context,
        citation_map=citation_map,
        original_chunk_count=original_chunk_count,
        included_chunk_count=len(citation_map),
        removed_duplicate_count=removed_duplicate_count,
        excluded_due_to_budget_count=excluded_due_to_budget_count,
        context_token_budget=context_token_budget,
        estimated_context_tokens=estimated_context_tokens,
        execution_time_ms=execution_time_ms,
    )

    logger.info(
        "Context built (original=%d, included=%d, duplicates_removed=%d, budget_excluded=%d, estimated_tokens=%d/%d, has_context=%s, latency=%.2f ms)",
        original_chunk_count,
        result.included_chunk_count,
        removed_duplicate_count,
        excluded_due_to_budget_count,
        estimated_context_tokens,
        context_token_budget,
        result.has_context,
        execution_time_ms,
    )

    return result