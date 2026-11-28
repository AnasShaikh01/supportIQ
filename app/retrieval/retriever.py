import logging
import time
from typing import Dict, Optional, Any
from sqlalchemy.orm import Session
from app.retrieval.schemas import RetrievalQuery, RetrievalResponse, ChunkResult
from app.retrieval.search_strategies import dense_vector_search, hybrid_search
from app.retrieval.post_processing import reranker_service
from app.ingestion.embeddings import embedding_service
from app.core.config import settings

logger = logging.getLogger(__name__)

_UNSET: Any = object()


def retrieve_chunks(
    db: Session,
    request: RetrievalQuery,
    timings_out: Optional[Dict[str, float]] = None,
    fallback_dense_threshold_override: Any = _UNSET,
) -> RetrievalResponse:
    query_text = request.query.strip()
    if not query_text:
        raise ValueError("Query cannot be empty.")

    total_start = time.perf_counter()
    timings: Dict[str, float] = {
        "embedding_ms": 0.0,
        "dense_search_ms": 0.0,
        "keyword_search_ms": 0.0,
        "rrf_fusion_ms": 0.0,
        "reranking_ms": 0.0,
        "filtering_ms": 0.0,
        "total_ms": 0.0,
    }

    t_emb = time.perf_counter()
    try:
        embeddings = embedding_service.generate_embeddings([query_text])
        if not embeddings:
            raise ValueError("Embedding service returned an empty list.")
        query_embedding = embeddings[0]
    except Exception as e:
        raise RuntimeError(f"Failed to generate query embedding: {str(e)}") from e
    timings["embedding_ms"] = round((time.perf_counter() - t_emb) * 1000, 2)

    strategy = request.strategy
    dense_threshold = (
        request.similarity_threshold
        if request.similarity_threshold is not None
        else settings.DENSE_CANDIDATE_THRESHOLD
    )

    if strategy == "dense_vector":
        raw_results = dense_vector_search(
            db=db,
            query_embedding=query_embedding,
            top_k=request.top_k,
            similarity_threshold=dense_threshold,
            metadata_filters=request.metadata_filters,
            timings_out=timings,
        )

    elif strategy in {"hybrid", "hybrid_rerank"}:
        fused_candidates = hybrid_search(
            db=db,
            query_text=query_text,
            query_embedding=query_embedding,
            dense_limit=settings.DENSE_CANDIDATE_LIMIT,
            keyword_limit=settings.KEYWORD_CANDIDATE_LIMIT,
            fusion_limit=settings.FUSION_CANDIDATE_LIMIT,
            dense_threshold=dense_threshold,
            rrf_k=settings.RRF_K,
            metadata_filters=request.metadata_filters,
            timings_out=timings,
        )

        if strategy == "hybrid":
            t_filt = time.perf_counter()
            raw_results = fused_candidates[: request.top_k]
            timings["filtering_ms"] = round((time.perf_counter() - t_filt) * 1000, 2)
        else:
            if "reranker_threshold" in request.model_fields_set:
                rerank_threshold = (
                    request.reranker_threshold
                    if request.reranker_threshold is not None
                    else float("-inf")
                )
            else:
                rerank_threshold = settings.RERANKER_THRESHOLD

            fallback_dense_threshold = (
                settings.RERANKER_FALLBACK_DENSE_THRESHOLD
                if fallback_dense_threshold_override is _UNSET
                else fallback_dense_threshold_override
            )

            raw_results = reranker_service.rerank_and_filter(
                query_text=query_text,
                candidates=fused_candidates,
                top_k=request.top_k,
                relevance_threshold=rerank_threshold,
                fallback_dense_threshold=fallback_dense_threshold,
                timings_out=timings,
            )
    else:
        raise ValueError(f"Unsupported retrieval strategy: {strategy}")

    formatted_results = [ChunkResult(**chunk) for chunk in raw_results]
    execution_time_ms = round((time.perf_counter() - total_start) * 1000, 2)
    timings["total_ms"] = execution_time_ms

    if timings_out is not None:
        timings_out.update(timings)

    logger.debug(f"Retrieval timings ({strategy}): {timings}")

    return RetrievalResponse(
        query=request.query,
        strategy=strategy,
        results=formatted_results,
        execution_time_ms=execution_time_ms,
    )