from unittest.mock import MagicMock, patch
import pytest
from pydantic import ValidationError

from app.core.config import settings
from app.generation.context_builder import build_context
from app.generation.pipeline import retrieve_generation_context
from app.generation.schemas import (
    ContextBuildResult,
    GenerationRequest,
    GenerationRetrievalResult,
)
from app.retrieval.retriever import retrieve_chunks
from app.retrieval.schemas import ChunkResult, RetrievalQuery, RetrievalResponse


def _make_sample_chunks() -> list[ChunkResult]:
    return [
        ChunkResult(
            chunk_id="chunk-101",
            document_id=1,
            content="Customers may return unused products within 14 days of delivery.",
            metadata={
                "filename": "return_policy.pdf",
                "page_number": 2,
                "chunk_index": 0,
                "heading_path": ["Returns", "Eligibility"],
                "chunk_hash": "hash-101",
            },
            similarity_score=0.84,
            keyword_score=0.42,
            rrf_score=0.032,
            rerank_score=4.75,
        ),
        ChunkResult(
            chunk_id="chunk-205",
            document_id=2,
            content="Approved refunds are processed within 5-7 business days.",
            metadata={
                "filename": "refund_policy.md",
                "page_number": 1,
                "chunk_index": 1,
                "heading_path": ["Refunds"],
                "chunk_hash": "hash-205",
            },
            similarity_score=0.78,
            keyword_score=0.31,
            rrf_score=0.029,
            rerank_score=2.10,
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Schema Validation Tests
# ---------------------------------------------------------------------------


def test_generation_request_valid_preserves_original_query():
    raw_query = "  How long do refunds take?  "
    req = GenerationRequest(query=raw_query, metadata_filters={"document_id": 2})

    assert req.query == raw_query
    assert req.metadata_filters == {"document_id": 2}


def test_generation_request_empty_query_raises_validation_error():
    with pytest.raises(ValidationError):
        GenerationRequest(query="")


def test_generation_request_whitespace_query_raises_validation_error():
    with pytest.raises(ValidationError):
        GenerationRequest(query="   \t\n  ")


def test_generation_request_forbids_extra_fields():
    with pytest.raises(ValidationError):
        GenerationRequest(query="What is the return window?", top_k=10)


# ---------------------------------------------------------------------------
# 2. Retrieval & Pipeline Integration Unit Tests (Mocked retrieve_chunks)
# ---------------------------------------------------------------------------


def test_retrieve_generation_context_invokes_retrieval_with_phase2_defaults():
    mock_db = MagicMock()
    request = GenerationRequest(query="What is your return policy?")
    mock_response = RetrievalResponse(
        query=request.query,
        strategy="hybrid_rerank",
        results=_make_sample_chunks(),
        execution_time_ms=125.4,
    )

    with patch("app.generation.pipeline.retrieve_chunks", return_value=mock_response) as mock_retrieve:
        result = retrieve_generation_context(db=mock_db, request=request)

    assert isinstance(result, GenerationRetrievalResult)
    assert isinstance(result.context_result, ContextBuildResult)
    assert result.has_context is True
    assert result.retrieval_response == mock_response

    mock_retrieve.assert_called_once()
    call_kwargs = mock_retrieve.call_args.kwargs
    assert call_kwargs["db"] is mock_db

    passed_query: RetrievalQuery = call_kwargs["request"]
    assert isinstance(passed_query, RetrievalQuery)
    assert passed_query.query == request.query
    assert passed_query.strategy == settings.DEFAULT_RETRIEVAL_STRATEGY
    assert passed_query.top_k == settings.FINAL_TOP_K
    assert passed_query.metadata_filters is None

    # Threshold overrides must NOT be explicitly set in model_fields_set
    assert "similarity_threshold" not in passed_query.model_fields_set
    assert "reranker_threshold" not in passed_query.model_fields_set
    assert passed_query.similarity_threshold is None
    assert passed_query.reranker_threshold is None


def test_retrieve_generation_context_forwards_metadata_filters():
    mock_db = MagicMock()
    filters = {"document_id": 1, "category": "returns"}
    request = GenerationRequest(query="Can I return opened items?", metadata_filters=filters)
    mock_response = RetrievalResponse(
        query=request.query,
        strategy="hybrid_rerank",
        results=_make_sample_chunks(),
        execution_time_ms=98.2,
    )

    with patch("app.generation.pipeline.retrieve_chunks", return_value=mock_response) as mock_retrieve:
        retrieve_generation_context(db=mock_db, request=request)

    passed_query: RetrievalQuery = mock_retrieve.call_args.kwargs["request"]
    assert passed_query.metadata_filters == filters


def test_retrieve_generation_context_preserves_complete_response_and_chunk_ordering():
    mock_db = MagicMock()
    chunks = _make_sample_chunks()
    request = GenerationRequest(query="Return and refund timeline")
    mock_response = RetrievalResponse(
        query=request.query,
        strategy="hybrid_rerank",
        results=chunks,
        execution_time_ms=210.0,
    )

    with patch("app.generation.pipeline.retrieve_chunks", return_value=mock_response):
        result = retrieve_generation_context(db=mock_db, request=request)

    assert result.retrieval_response is mock_response
    assert [c.chunk_id for c in result.retrieval_response.results] == ["chunk-101", "chunk-205"]
    assert result.retrieval_response.results[0].rerank_score == 4.75
    assert result.retrieval_response.results[1].rerank_score == 2.10


def test_retrieve_generation_context_empty_retrieval_sets_has_context_false():
    mock_db = MagicMock()
    request = GenerationRequest(query="Do you sell spaceship fuel?")
    empty_response = RetrievalResponse(
        query=request.query,
        strategy="hybrid_rerank",
        results=[],
        execution_time_ms=85.0,
    )

    with patch("app.generation.pipeline.retrieve_chunks", return_value=empty_response):
        result = retrieve_generation_context(db=mock_db, request=request)

    assert result.has_context is False
    assert result.context_result.has_context is False
    assert result.context_result.included_chunk_count == 0
    assert result.retrieval_response.results == []


def test_retrieve_generation_context_propagates_retrieval_exception():
    mock_db = MagicMock()
    request = GenerationRequest(query="What is the warranty period?")

    with patch(
        "app.generation.pipeline.retrieve_chunks",
        side_effect=RuntimeError("Database execution failed during dense vector search."),
    ):
        with pytest.raises(RuntimeError, match="Database execution failed"):
            retrieve_generation_context(db=mock_db, request=request)


def test_retrieve_generation_context_passes_timings_dict_through():
    mock_db = MagicMock()
    request = GenerationRequest(query="How do I reset my password?")
    timings: dict[str, float] = {}

    def _fake_retrieve(db, request, timings_out=None):
        if timings_out is not None:
            timings_out.update(
                {
                    "embedding_ms": 15.2,
                    "dense_search_ms": 120.4,
                    "keyword_search_ms": 80.1,
                    "rrf_fusion_ms": 0.05,
                    "reranking_ms": 45.0,
                    "filtering_ms": 0.0,
                    "total_ms": 260.75,
                }
            )
        return RetrievalResponse(
            query=request.query,
            strategy="hybrid_rerank",
            results=_make_sample_chunks(),
            execution_time_ms=260.75,
        )

    with patch("app.generation.pipeline.retrieve_chunks", side_effect=_fake_retrieve):
        retrieve_generation_context(db=mock_db, request=request, timings_out=timings)

    assert timings["embedding_ms"] == 15.2
    assert timings["total_ms"] == 260.75
    assert "context_construction_ms" in timings
    assert timings["context_construction_ms"] >= 0.0


# ---------------------------------------------------------------------------
# 3. Context Builder Targeted Checks (Step 3)
# ---------------------------------------------------------------------------


def test_build_context_deduplicates_identical_content_with_and_without_hash():
    shared_text = "Refunds are issued to the original payment method within 5-7 business days."
    retrieval_response = RetrievalResponse(
        query="How are refunds issued?",
        strategy="hybrid_rerank",
        results=[
            ChunkResult(
                chunk_id="chunk-primary",
                document_id=7,
                content=f"  {shared_text}\n",
                metadata={
                    "filename": "Refund policy.txt",
                    "page_number": 1,
                    "chunk_index": 0,
                    "heading_path": ["Refunds"],
                    "chunk_hash": "stored-hash-abc123",
                },
                similarity_score=0.85,
                rerank_score=5.2,
            ),
            ChunkResult(
                chunk_id="chunk-duplicate-no-hash",
                document_id=12,
                content=shared_text,
                metadata={
                    "filename": "faq.md",
                    "page_number": 3,
                    "chunk_index": 4,
                    "heading_path": ["Billing", "Refunds"],
                },
                similarity_score=0.79,
                rerank_score=3.1,
            ),
        ],
        execution_time_ms=110.0,
    )

    timings: dict[str, float] = {}
    ctx = build_context(retrieval_response, timings_out=timings)

    assert ctx.original_chunk_count == 2
    assert ctx.included_chunk_count == 1
    assert ctx.removed_duplicate_count == 1
    assert ctx.has_context is True
    assert list(ctx.citation_map.keys()) == ["S1"]

    s1 = ctx.citation_map["S1"]
    assert s1.chunk_id == "chunk-primary"
    assert s1.document_id == 7
    assert s1.filename == "Refund policy.txt"
    assert len(s1.duplicate_sources) == 1

    dup = s1.duplicate_sources[0]
    assert dup.chunk_id == "chunk-duplicate-no-hash"
    assert dup.document_id == 12
    assert dup.filename == "faq.md"
    assert dup.page_number == 3
    assert dup.chunk_index == 4
    assert dup.heading_path == ["Billing", "Refunds"]
    assert dup.retrieval_scores.rerank_score == 3.1
    assert "context_construction_ms" in timings


def test_build_context_citation_ids_correspond_to_source_mappings():
    retrieval_response = RetrievalResponse(
        query="Return and refund timeline",
        strategy="hybrid_rerank",
        results=_make_sample_chunks(),
        execution_time_ms=130.0,
    )

    ctx = build_context(retrieval_response)

    assert ctx.included_chunk_count == 2
    assert set(ctx.citation_map.keys()) == {"S1", "S2"}

    assert ctx.citation_map["S1"].chunk_id == "chunk-101"
    assert ctx.citation_map["S1"].filename == "return_policy.pdf"
    assert ctx.citation_map["S1"].page_number == 2
    assert ctx.citation_map["S1"].heading_path == ["Returns", "Eligibility"]

    assert ctx.citation_map["S2"].chunk_id == "chunk-205"
    assert ctx.citation_map["S2"].filename == "refund_policy.md"
    assert ctx.citation_map["S2"].page_number == 1
    assert ctx.citation_map["S2"].heading_path == ["Refunds"]

    assert "[S1]\nSource: return_policy.pdf\nPage: 2\nSection: Returns > Eligibility" in ctx.formatted_context
    assert "[S2]\nSource: refund_policy.md\nPage: 1\nSection: Refunds" in ctx.formatted_context
    # Internal scores and hashes must not leak into LLM-facing context
    assert "hash-101" not in ctx.formatted_context
    assert "4.75" not in ctx.formatted_context


def test_build_context_empty_or_whitespace_chunks_produce_no_usable_context():
    retrieval_response = RetrievalResponse(
        query="What is the policy?",
        strategy="hybrid_rerank",
        results=[
            ChunkResult(
                chunk_id="chunk-empty",
                document_id=1,
                content="",
                metadata={"filename": "empty.txt"},
            ),
            ChunkResult(
                chunk_id="chunk-whitespace",
                document_id=2,
                content="   \n\t   ",
                metadata={"filename": "blank.txt"},
            ),
        ],
        execution_time_ms=90.0,
    )

    ctx = build_context(retrieval_response)

    assert ctx.original_chunk_count == 2
    assert ctx.included_chunk_count == 0
    assert ctx.removed_duplicate_count == 0
    assert ctx.has_context is False
    assert ctx.formatted_context == ""
    assert ctx.citation_map == {}


# ---------------------------------------------------------------------------
# 4. Integration Test (Actual PostgreSQL Knowledge Base)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_retrieve_generation_context_matches_direct_retrieval():
    """
    Verifies against the live PostgreSQL knowledge base that
    retrieve_generation_context() produces identical chunk IDs, ordering,
    and scores as calling retrieve_chunks() directly with Phase 2 defaults.
    """
    from app.db.session import SessionLocal

    sample_query = "What is the return policy?"
    db = SessionLocal()

    try:
        direct_timings: dict[str, float] = {}
        direct_response = retrieve_chunks(
            db=db,
            request=RetrievalQuery(
                query=sample_query,
                strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
                top_k=settings.FINAL_TOP_K,
            ),
            timings_out=direct_timings,
        )

        gen_timings: dict[str, float] = {}
        gen_result = retrieve_generation_context(
            db=db,
            request=GenerationRequest(query=sample_query),
            timings_out=gen_timings,
        )

        assert gen_result.has_context == (len(direct_response.results) > 0)
        assert gen_result.retrieval_response.strategy == direct_response.strategy
        assert [c.chunk_id for c in gen_result.retrieval_response.results] == [
            c.chunk_id for c in direct_response.results
        ]
        assert [c.rerank_score for c in gen_result.retrieval_response.results] == [
            c.rerank_score for c in direct_response.results
        ]
        assert "total_ms" in gen_timings and gen_timings["total_ms"] > 0.0
        assert "context_construction_ms" in gen_timings
    finally:
        db.close()