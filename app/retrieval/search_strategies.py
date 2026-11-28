import logging
import math
import re
import time
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
from sqlalchemy import select, func
from sqlalchemy.exc import SQLAlchemyError
from app.db.models import DocumentChunk
from app.core.config import settings

logger = logging.getLogger(__name__)

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her",
    "here", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "me", "my", "no", "not", "of", "on", "or", "our", "out", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "to", "too", "up", "us", "very",
    "was", "we", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "would", "you", "your"
})


def _apply_metadata_filters(stmt, metadata_filters: Optional[Dict[str, Any]]):
    if not metadata_filters:
        return stmt
    for key, value in metadata_filters.items():
        if key == "document_id":
            stmt = stmt.where(DocumentChunk.document_id == int(value))
        else:
            stmt = stmt.where(DocumentChunk.metadata_.contains({key: value}))
    return stmt


def _build_or_tsquery_string(query_text: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", query_text.lower())
    filtered = [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
    unique_tokens = list(dict.fromkeys(filtered))
    return " | ".join(unique_tokens)


def dense_vector_search(
    db: Session,
    query_embedding: List[float],
    top_k: int = settings.DENSE_CANDIDATE_LIMIT,
    similarity_threshold: float = settings.DENSE_CANDIDATE_THRESHOLD,
    metadata_filters: Optional[Dict[str, Any]] = None,
    timings_out: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()

    if not query_embedding:
        raise ValueError("Query embedding cannot be empty.")

    if len(query_embedding) != settings.EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected embedding dimension {settings.EMBEDDING_DIMENSION}, got {len(query_embedding)}."
        )

    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in query_embedding):
        raise ValueError("Query embedding contains invalid or non-finite values.")

    distance_threshold = 1.0 - similarity_threshold
    distance_expr = DocumentChunk.embedding.cosine_distance(query_embedding)

    stmt = (
        select(DocumentChunk, distance_expr.label("distance"))
        .where(distance_expr <= distance_threshold)
    )
    stmt = _apply_metadata_filters(stmt, metadata_filters)
    stmt = stmt.order_by(distance_expr).limit(top_k)

    try:
        rows = db.execute(stmt).all()
    except SQLAlchemyError as db_err:
        logger.error(f"Database error during dense vector search: {db_err}", exc_info=True)
        try:
            db.rollback()
        except Exception as rb_err:
            logger.error(f"Rollback failed after dense vector search error: {rb_err}", exc_info=True)
        raise RuntimeError("Database execution failed during dense vector search.") from db_err

    results = [
        {
            "chunk_id": str(chunk.id),
            "document_id": int(chunk.document_id),
            "content": chunk.content,
            "metadata": chunk.metadata_,
            "similarity_score": 1.0 - float(distance),
            "keyword_score": None,
            "rrf_score": None,
            "rerank_score": None,
        }
        for chunk, distance in rows
    ]

    if timings_out is not None:
        timings_out["dense_search_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    return results


def keyword_search(
    db: Session,
    query_text: str,
    top_k: int = settings.KEYWORD_CANDIDATE_LIMIT,
    metadata_filters: Optional[Dict[str, Any]] = None,
    timings_out: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()

    or_query_str = _build_or_tsquery_string(query_text)
    if not or_query_str:
        if timings_out is not None:
            timings_out["keyword_search_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return []

    ts_query = func.to_tsquery("simple", or_query_str)
    rank_expr = func.ts_rank_cd(DocumentChunk.search_vector, ts_query)

    stmt = (
        select(DocumentChunk, rank_expr.label("rank"))
        .where(DocumentChunk.search_vector.op("@@")(ts_query))
    )
    stmt = _apply_metadata_filters(stmt, metadata_filters)
    stmt = stmt.order_by(rank_expr.desc()).limit(top_k)

    try:
        rows = db.execute(stmt).all()
    except SQLAlchemyError as db_err:
        logger.error(f"Database error during keyword search: {db_err}", exc_info=True)
        try:
            db.rollback()
        except Exception as rb_err:
            logger.error(f"Rollback failed after keyword search error: {rb_err}", exc_info=True)
        raise RuntimeError("Database execution failed during keyword search.") from db_err

    results = [
        {
            "chunk_id": str(chunk.id),
            "document_id": int(chunk.document_id),
            "content": chunk.content,
            "metadata": chunk.metadata_,
            "similarity_score": None,
            "keyword_score": float(rank),
            "rrf_score": None,
            "rerank_score": None,
        }
        for chunk, rank in rows
    ]

    if timings_out is not None:
        timings_out["keyword_search_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    return results


def hybrid_search(
    db: Session,
    query_text: str,
    query_embedding: List[float],
    dense_limit: int = settings.DENSE_CANDIDATE_LIMIT,
    keyword_limit: int = settings.KEYWORD_CANDIDATE_LIMIT,
    fusion_limit: int = settings.FUSION_CANDIDATE_LIMIT,
    dense_threshold: float = settings.DENSE_CANDIDATE_THRESHOLD,
    rrf_k: int = settings.RRF_K,
    metadata_filters: Optional[Dict[str, Any]] = None,
    timings_out: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    dense_results = dense_vector_search(
        db=db,
        query_embedding=query_embedding,
        top_k=dense_limit,
        similarity_threshold=dense_threshold,
        metadata_filters=metadata_filters,
        timings_out=timings_out,
    )
    keyword_results = keyword_search(
        db=db,
        query_text=query_text,
        top_k=keyword_limit,
        metadata_filters=metadata_filters,
        timings_out=timings_out,
    )

    t_fusion = time.perf_counter()

    if not dense_results and not keyword_results:
        if timings_out is not None:
            timings_out["rrf_fusion_ms"] = round((time.perf_counter() - t_fusion) * 1000, 2)
        return []

    fused_map: Dict[str, Dict[str, Any]] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = item["chunk_id"]
        fused_map[cid] = dict(item)
        fused_map[cid]["rrf_score"] = 1.0 / (rrf_k + rank)

    for rank, item in enumerate(keyword_results, start=1):
        cid = item["chunk_id"]
        rrf_contrib = 1.0 / (rrf_k + rank)
        if cid in fused_map:
            fused_map[cid]["keyword_score"] = item["keyword_score"]
            fused_map[cid]["rrf_score"] += rrf_contrib
        else:
            fused_map[cid] = dict(item, rrf_score=rrf_contrib)

    fused_candidates = sorted(
        fused_map.values(),
        key=lambda x: x["rrf_score"],
        reverse=True,
    )[:fusion_limit]

    if timings_out is not None:
        timings_out["rrf_fusion_ms"] = round((time.perf_counter() - t_fusion) * 1000, 2)

    return fused_candidates