import logging
import time
from typing import Dict, List, Optional
from app.generation.schemas import (
    ContextBuildResult,
    DuplicateSourceReference,
    RetrievalScores,
    SourceMappingEntry,
)
from app.retrieval.schemas import ChunkResult, RetrievalResponse

logger = logging.getLogger(__name__)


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
    timings_out: Optional[Dict[str, float]] = None,
) -> ContextBuildResult:
    """
    Construct a rank-preserving, deduplicated, citation-tagged context string
    and provenance mapping from a Phase 2 RetrievalResponse.
    """
    start_time = time.perf_counter()

    original_chunk_count = len(retrieval_response.results)
    seen_contents: Dict[str, str] = {}
    citation_map: Dict[str, SourceMappingEntry] = {}
    formatted_blocks: List[str] = []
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

        if cleaned_content in seen_contents:
            existing_citation_id = seen_contents[cleaned_content]
            citation_map[existing_citation_id].duplicate_sources.append(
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

        citation_id = f"S{len(citation_map) + 1}"
        seen_contents[cleaned_content] = citation_id

        citation_map[citation_id] = SourceMappingEntry(
            citation_id=citation_id,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=filename,
            page_number=page_number,
            chunk_index=chunk_index,
            heading_path=heading_path,
            retrieval_scores=scores,
            duplicate_sources=[],
        )

        formatted_blocks.append(
            _format_evidence_block(
                citation_id=citation_id,
                filename=filename,
                page_number=page_number,
                heading_path=heading_path,
                content=cleaned_content,
            )
        )

    formatted_context = "\n\n---\n\n".join(formatted_blocks)
    execution_time_ms = round((time.perf_counter() - start_time) * 1000, 2)

    if timings_out is not None:
        timings_out["context_construction_ms"] = execution_time_ms

    result = ContextBuildResult(
        formatted_context=formatted_context,
        citation_map=citation_map,
        original_chunk_count=original_chunk_count,
        included_chunk_count=len(citation_map),
        removed_duplicate_count=removed_duplicate_count,
        execution_time_ms=execution_time_ms,
    )

    logger.info(
        "Context built (original=%d, included=%d, duplicates_removed=%d, has_context=%s, latency=%.2f ms)",
        original_chunk_count,
        result.included_chunk_count,
        removed_duplicate_count,
        result.has_context,
        execution_time_ms,
    )

    return result