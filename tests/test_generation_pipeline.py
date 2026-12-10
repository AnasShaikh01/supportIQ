from unittest.mock import MagicMock, patch
import pytest
from pydantic import ValidationError

from app.core.config import settings
from app.generation.context_builder import build_context
from app.generation.exceptions import LLMGenerationError
from app.generation.pipeline import (
    generate_rag_response,
    resolve_structured_citations,
    retrieve_generation_context,
)
from app.generation.schemas import (
    AnswerabilityStatus,
    ContextBuildResult,
    GenerationRequest,
    GenerationRetrievalResult,
    StructuredGenerationOutput,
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

# ---------------------------------------------------------------------------
# 5. Structured Output & Citation Resolution Checks (Increment 2 — Step 1)
# ---------------------------------------------------------------------------


def _build_sample_citation_map():
    retrieval_response = RetrievalResponse(
        query="Return and refund timeline",
        strategy="hybrid_rerank",
        results=_make_sample_chunks(),
        execution_time_ms=100.0,
    )
    return build_context(retrieval_response).citation_map


def test_structured_generation_output_rejects_empty_answer_or_missing_citation_ids():
    with pytest.raises(ValidationError):
        StructuredGenerationOutput(
            answer="   ",
            citation_ids=["S1"],
            answerability_status=AnswerabilityStatus.ANSWERABLE,
            unanswered_aspects=[],
            clarification_question=None,
            escalation_recommended=False,
        )

    with pytest.raises(ValidationError):
        StructuredGenerationOutput(
            answer="Valid answer text.",
            answerability_status=AnswerabilityStatus.ANSWERABLE,
            unanswered_aspects=[],
            clarification_question=None,
            escalation_recommended=False,
        )  # missing required citation_ids


def test_resolve_structured_citations_normalizes_unicode_brackets_and_zero_width_chars():
    citation_map = _build_sample_citation_map()
    output = StructuredGenerationOutput(
        answer="Returns take 14 days 【S1】 and refunds take 5-7 days [\u200bS2\u200b].",
        citation_ids=["S1", "S2"],
        answerability_status=AnswerabilityStatus.ANSWERABLE,
        unanswered_aspects=[],
        clarification_question=None,
        escalation_recommended=False,
    )

    cleaned_answer, citation_ids, cited_sources = resolve_structured_citations(output, citation_map)

    assert cleaned_answer == "Returns take 14 days [S1] and refunds take 5-7 days [S2]."
    assert citation_ids == ["S1", "S2"]
    assert [src.citation_id for src in cited_sources] == ["S1", "S2"]


def test_resolve_structured_citations_deduplicates_citation_ids_preserving_order():
    citation_map = _build_sample_citation_map()
    output = StructuredGenerationOutput(
        answer="First policy [S2] and second policy [S1] also repeated [S2].",
        citation_ids=["S2", "S1", "S2"],
        answerability_status=AnswerabilityStatus.ANSWERABLE,
        unanswered_aspects=[],
        clarification_question=None,
        escalation_recommended=False,
    )

    cleaned_answer, citation_ids, cited_sources = resolve_structured_citations(output, citation_map)

    assert citation_ids == ["S2", "S1"]
    assert [src.citation_id for src in cited_sources] == ["S2", "S1"]
    assert "[S2]" in cleaned_answer and "[S1]" in cleaned_answer


@pytest.mark.parametrize("bad_ids", [["S1", "S99"], ["S1", "   "], ["\u200b"]])
def test_resolve_structured_citations_rejects_unknown_or_blank_ids(bad_ids):
    citation_map = _build_sample_citation_map()
    output = StructuredGenerationOutput(
        answer="Returns take 14 days [S1].",
        citation_ids=bad_ids,
        answerability_status=AnswerabilityStatus.ANSWERABLE,
        unanswered_aspects=[],
        clarification_question=None,
        escalation_recommended=False,
    )

    with pytest.raises(LLMGenerationError):
        resolve_structured_citations(output, citation_map)


def test_resolve_structured_citations_rejects_inline_and_structured_mismatch():
    citation_map = _build_sample_citation_map()

    # Case A: Inline citation [S2] missing from structured citation_ids
    output_missing_in_list = StructuredGenerationOutput(
        answer="Returns take 14 days [S1] and refunds take 5-7 days [S2].",
        citation_ids=["S1"],
        answerability_status=AnswerabilityStatus.ANSWERABLE,
        unanswered_aspects=[],
        clarification_question=None,
        escalation_recommended=False,
    )
    with pytest.raises(LLMGenerationError, match="inconsistent inline and structured citations"):
        resolve_structured_citations(output_missing_in_list, citation_map)

    # Case B: Structured citation_ids includes S2, but answer never cites [S2]
    output_unused_in_answer = StructuredGenerationOutput(
        answer="Returns take 14 days [S1].",
        citation_ids=["S1", "S2"],
        answerability_status=AnswerabilityStatus.ANSWERABLE,
        unanswered_aspects=[],
        clarification_question=None,
        escalation_recommended=False,
    )
    with pytest.raises(LLMGenerationError, match="inconsistent inline and structured citations"):
        resolve_structured_citations(output_unused_in_answer, citation_map)

# ---------------------------------------------------------------------------
# 6. Model-Aware Token Budgeting & Context Selection Checks (Increment 2 — Step 2)
# ---------------------------------------------------------------------------


def test_build_context_all_chunks_fit_within_budget():
    retrieval_response = RetrievalResponse(
        query="What is the return policy?",
        strategy="hybrid_rerank",
        results=_make_sample_chunks(),
        execution_time_ms=95.0,
    )

    ctx = build_context(retrieval_response)

    assert ctx.original_chunk_count == 2
    assert ctx.included_chunk_count == 2
    assert ctx.excluded_due_to_budget_count == 0
    assert ctx.context_token_budget == settings.MAX_CONTEXT_TOKENS
    assert 0 < ctx.estimated_context_tokens <= ctx.context_token_budget
    assert list(ctx.citation_map.keys()) == ["S1", "S2"]


def test_build_context_skips_oversized_chunk_and_includes_smaller_subsequent_chunk(monkeypatch):
    from app.generation.context_builder import _format_evidence_block, count_estimated_tokens
    from app.generation.prompts import escape_xml_delimiters

    small_chunk_1 = ChunkResult(
        chunk_id="c1",
        document_id=1,
        content="Short return rule.",
        metadata={"filename": "a.txt", "page_number": 1},
        rerank_score=5.0,
    )
    oversized_chunk_2 = ChunkResult(
        chunk_id="c2",
        document_id=2,
        content="Very long policy details " * 80,
        metadata={"filename": "b.txt", "page_number": 1},
        rerank_score=4.0,
    )
    small_chunk_3 = ChunkResult(
        chunk_id="c3",
        document_id=3,
        content="Short refund rule.",
        metadata={"filename": "c.txt", "page_number": 1},
        rerank_score=3.0,
    )

    block_1 = escape_xml_delimiters(
        _format_evidence_block("S1", "a.txt", 1, [], "Short return rule.")
    )
    block_3 = escape_xml_delimiters(
        _format_evidence_block("S2", "c.txt", 1, [], "Short refund rule.")
    )
    tight_budget = count_estimated_tokens(f"{block_1}\n\n---\n\n{block_3}") + 5
    monkeypatch.setattr(settings, "MAX_CONTEXT_TOKENS", tight_budget)

    retrieval_response = RetrievalResponse(
        query="Policy?",
        strategy="hybrid_rerank",
        results=[small_chunk_1, oversized_chunk_2, small_chunk_3],
        execution_time_ms=80.0,
    )

    ctx = build_context(retrieval_response)

    assert ctx.original_chunk_count == 3
    assert ctx.included_chunk_count == 2
    assert ctx.excluded_due_to_budget_count == 1
    assert list(ctx.citation_map.keys()) == ["S1", "S2"]
    assert ctx.citation_map["S1"].chunk_id == "c1"
    assert ctx.citation_map["S2"].chunk_id == "c3"
    assert ctx.estimated_context_tokens <= tight_budget


def test_build_context_exact_budget_boundary_includes_chunk(monkeypatch):
    from app.generation.context_builder import _format_evidence_block, count_estimated_tokens
    from app.generation.prompts import escape_xml_delimiters

    chunk = ChunkResult(
        chunk_id="exact-1",
        document_id=1,
        content="Exact boundary policy.",
        metadata={"filename": "policy.txt", "page_number": 1},
    )
    exact_escaped = escape_xml_delimiters(
        _format_evidence_block("S1", "policy.txt", 1, [], "Exact boundary policy.")
    )
    exact_tokens = count_estimated_tokens(exact_escaped)
    monkeypatch.setattr(settings, "MAX_CONTEXT_TOKENS", exact_tokens)

    retrieval_response = RetrievalResponse(
        query="Policy?",
        strategy="hybrid_rerank",
        results=[chunk],
        execution_time_ms=50.0,
    )

    ctx = build_context(retrieval_response)

    assert ctx.included_chunk_count == 1
    assert ctx.excluded_due_to_budget_count == 0
    assert ctx.estimated_context_tokens == exact_tokens


def test_generate_rag_response_bypasses_llm_when_no_chunk_fits_budget(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONTEXT_TOKENS", 1)

    mock_db = MagicMock()
    request = GenerationRequest(query="What is the return policy?")
    mock_response = RetrievalResponse(
        query=request.query,
        strategy="hybrid_rerank",
        results=_make_sample_chunks(),
        execution_time_ms=100.0,
    )

    with (
        patch("app.generation.pipeline.retrieve_chunks", return_value=mock_response),
        patch("app.generation.pipeline.llm_service.generate_structured") as mock_llm,
    ):
        result = generate_rag_response(db=mock_db, request=request)

    assert result.has_context is False
    assert result.llm_called is False
    assert result.context_result.included_chunk_count == 0
    assert result.context_result.excluded_due_to_budget_count == 2
    mock_llm.assert_not_called()


def test_long_customer_query_reduces_available_token_budget(monkeypatch):
    from app.generation.context_builder import calculate_context_token_budget

    # Use a small context window so available_budget is the binding constraint
    monkeypatch.setattr(settings, "LLM_CONTEXT_WINDOW", 4_000)
    monkeypatch.setattr(settings, "MAX_CONTEXT_TOKENS", 3_500)
    monkeypatch.setattr(settings, "LLM_MAX_TOKENS", 1_000)
    monkeypatch.setattr(settings, "TOKEN_SAFETY_MARGIN", 256)

    short_budget = calculate_context_token_budget("Return window?")
    long_budget = calculate_context_token_budget("What is the return window? " * 80)

    assert long_budget < short_budget


def test_build_context_accounts_for_xml_escaping_overhead(monkeypatch):
    from app.generation.context_builder import _format_evidence_block, count_estimated_tokens
    from app.generation.prompts import escape_xml_delimiters

    raw_text = "If a < b && c > d & e < f"
    unescaped = _format_evidence_block("S1", "math.txt", 1, [], raw_text)
    escaped = escape_xml_delimiters(unescaped)

    unescaped_tokens = count_estimated_tokens(unescaped)
    escaped_tokens = count_estimated_tokens(escaped)
    assert escaped_tokens > unescaped_tokens

    # Set budget to unescaped_tokens so it only fits if XML escaping overhead were ignored
    monkeypatch.setattr(settings, "MAX_CONTEXT_TOKENS", unescaped_tokens)

    retrieval_response = RetrievalResponse(
        query="Compare values",
        strategy="hybrid_rerank",
        results=[
            ChunkResult(
                chunk_id="xml-1",
                document_id=1,
                content=raw_text,
                metadata={"filename": "math.txt", "page_number": 1},
            )
        ],
        execution_time_ms=40.0,
    )

    ctx = build_context(retrieval_response)
    assert ctx.included_chunk_count == 0
    assert ctx.excluded_due_to_budget_count == 1
    
# ---------------------------------------------------------------------------
# 7. End-to-End Pipeline & API Integration Checks (Increment 2 — Step 3)
# ---------------------------------------------------------------------------


def test_generate_rag_response_end_to_end_success_and_repeated_requests():
    from app.generation.schemas import StructuredLLMResponse

    mock_db = MagicMock()
    mock_retrieval_1 = RetrievalResponse(
        query="What is the return window?",
        strategy="hybrid_rerank",
        results=_make_sample_chunks(),
        execution_time_ms=110.0,
    )
    mock_llm_1 = StructuredLLMResponse(
        parsed_output=StructuredGenerationOutput(
            answer="You may return unused products within 14 days [S1].",
            citation_ids=["S1"],
            answerability_status=AnswerabilityStatus.ANSWERABLE,
            unanswered_aspects=[],
            clarification_question=None,
            escalation_recommended=False,
        ),
        raw_content='{"answer": "You may return unused products within 14 days [S1].", "citation_ids": ["S1"]}',
        model_name=settings.LLM_MODEL_NAME,
        input_tokens=320,
        output_tokens=28,
        total_tokens=348,
        execution_time_ms=410.0,
        finish_reason="stop",
    )

    timings: dict[str, float] = {}
    with (
        patch("app.generation.pipeline.retrieve_chunks", return_value=mock_retrieval_1),
        patch("app.generation.pipeline.llm_service.generate_structured", return_value=mock_llm_1),
    ):
        res_1 = generate_rag_response(
            db=mock_db,
            request=GenerationRequest(query="What is the return window?"),
            timings_out=timings,
        )

    assert res_1.has_context is True
    assert res_1.llm_called is True
    assert res_1.citation_ids == ["S1"]
    assert len(res_1.cited_sources) == 1
    assert res_1.cited_sources[0].chunk_id == "chunk-101"
    assert timings["rag_total_ms"] >= 0.0

    # Second sequential request reusing the same timings dict must bypass LLM and retain no stale data
    empty_retrieval = RetrievalResponse(
        query="Do you sell rockets?",
        strategy="hybrid_rerank",
        results=[],
        execution_time_ms=45.0,
    )
    with (
        patch("app.generation.pipeline.retrieve_chunks", return_value=empty_retrieval),
        patch("app.generation.pipeline.llm_service.generate_structured") as mock_llm_bypass,
    ):
        res_2 = generate_rag_response(
            db=mock_db,
            request=GenerationRequest(query="Do you sell rockets?"),
            timings_out=timings,
        )

    mock_llm_bypass.assert_not_called()
    assert res_2.has_context is False
    assert res_2.llm_called is False
    assert res_2.citation_ids == []
    assert res_2.cited_sources == []
    assert timings["prompt_construction_ms"] == 0.0
    assert timings["llm_generation_ms"] == 0.0


def test_budget_excluded_chunk_cannot_be_cited(monkeypatch):
    from app.generation.context_builder import _format_evidence_block, count_estimated_tokens
    from app.generation.prompts import escape_xml_delimiters
    from app.generation.schemas import StructuredLLMResponse

    chunk_1 = ChunkResult(
        chunk_id="c-fit",
        document_id=1,
        content="Fits in budget.",
        metadata={"filename": "a.txt", "page_number": 1},
    )
    chunk_2 = ChunkResult(
        chunk_id="c-excluded",
        document_id=2,
        content="Excluded oversized chunk " * 60,
        metadata={"filename": "b.txt", "page_number": 1},
    )

    fit_tokens = count_estimated_tokens(
        escape_xml_delimiters(_format_evidence_block("S1", "a.txt", 1, [], "Fits in budget."))
    )
    monkeypatch.setattr(settings, "MAX_CONTEXT_TOKENS", fit_tokens + 2)

    mock_db = MagicMock()
    mock_retrieval = RetrievalResponse(
        query="Policy?",
        strategy="hybrid_rerank",
        results=[chunk_1, chunk_2],
        execution_time_ms=70.0,
    )
    bad_llm_response = StructuredLLMResponse(
        parsed_output=StructuredGenerationOutput(
            answer="Policy details [S1] [S2].",
            citation_ids=["S1", "S2"],
            answerability_status=AnswerabilityStatus.ANSWERABLE,
            unanswered_aspects=[],
            clarification_question=None,
            escalation_recommended=False,
        ),
        model_name=settings.LLM_MODEL_NAME,
        execution_time_ms=250.0,
        finish_reason="stop",
    )

    timings: dict[str, float] = {}
    with (
        patch("app.generation.pipeline.retrieve_chunks", return_value=mock_retrieval),
        patch(
            "app.generation.pipeline.llm_service.generate_structured",
            return_value=bad_llm_response,
        ) as mock_llm,
    ):
        with pytest.raises(LLMGenerationError, match="failed validation after corrective retry"):
            generate_rag_response(
                db=mock_db,
                request=GenerationRequest(query="Policy?"),
                timings_out=timings,
            )

    assert mock_llm.call_count == 2
    assert "rag_total_ms" in timings and timings["rag_total_ms"] >= 0.0


def test_rag_api_endpoint_response_contract_and_error_mapping():
    from fastapi.testclient import TestClient
    from app.db.session import get_db
    from app.generation.exceptions import (
        LLMProviderUnavailableError,
        LLMRateLimitError,
        LLMTimeoutError,
    )
    from app.generation.schemas import StructuredLLMResponse
    from app.main import app

    def _override_get_db():
        yield MagicMock()

    previous_overrides = dict(app.dependency_overrides)
    app.dependency_overrides[get_db] = _override_get_db
    client = TestClient(app)

    try:
        # 1. Successful 200 public contract check (no internal scores/prompts/tokens exposed)
        mock_retrieval = RetrievalResponse(
            query="Return window?",
            strategy="hybrid_rerank",
            results=_make_sample_chunks(),
            execution_time_ms=90.0,
        )
        mock_llm = StructuredLLMResponse(
            parsed_output=StructuredGenerationOutput(
                answer="Unused products can be returned within 14 days [S1].",
                citation_ids=["S1"],
                answerability_status=AnswerabilityStatus.ANSWERABLE,
                unanswered_aspects=[],
                clarification_question=None,
                escalation_recommended=False,
            ),
            model_name=settings.LLM_MODEL_NAME,
            input_tokens=300,
            output_tokens=20,
            total_tokens=320,
            execution_time_ms=350.0,
            finish_reason="stop",
        )

        with (
            patch("app.generation.pipeline.retrieve_chunks", return_value=mock_retrieval),
            patch("app.generation.pipeline.llm_service.generate_structured", return_value=mock_llm),
        ):
            resp = client.post("/api/v1/rag/query", json={"query": "Return window?"})

        assert resp.status_code == 200
        body = resp.json()
        assert set(body.keys()) == {
            "request_id",
            "query",
            "answer",
            "has_context",
            "citations",
            "answerability_status",
            "unanswered_aspects",
            "clarification_question",
            "escalation_recommended",
            "model_name",
            "prompt_version",
            "execution_time_ms",
        }
        assert body["answerability_status"] == "answerable"
        assert body["unanswered_aspects"] == []
        assert body["clarification_question"] is None
        assert body["escalation_recommended"] is False
        assert body["has_context"] is True
        assert len(body["citations"]) == 1
        assert body["citations"][0]["citation_id"] == "S1"

        # 2. Provider failure HTTP status mapping
        error_cases = [
            (LLMRateLimitError("rate limit"), 429),
            (LLMGenerationError("bad structured output"), 502),
            (LLMProviderUnavailableError("down"), 503),
            (LLMTimeoutError("timeout"), 504),
        ]
        for exc, expected_status in error_cases:
            with patch("app.main.generate_rag_response", side_effect=exc):
                err_resp = client.post("/api/v1/rag/query", json={"query": "Return window?"})
                assert err_resp.status_code == expected_status
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)
        
# ---------------------------------------------------------------------------
# 8. Answerability Classification & Reliability Checks (Increment 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status_enum,answer_text,citation_ids,aspects,clarification,escalation",
    [
        (
            AnswerabilityStatus.ANSWERABLE,
            "Unused products can be returned within 14 days [S1].",
            ["S1"],
            [],
            None,
            False,
        ),
        (
            AnswerabilityStatus.PARTIALLY_ANSWERABLE,
            "Approved refunds take 5-7 business days [S2], though interest on delayed refunds is not documented.",
            ["S2"],
            ["Whether interest is paid on delayed refunds"],
            None,
            False,
        ),
        (
            AnswerabilityStatus.INSUFFICIENT_CONTEXT,
            "Our available support documentation does not mention cryptocurrency refunds.",
            [],
            [],
            None,
            False,
        ),
        (
            AnswerabilityStatus.OUT_OF_DOMAIN,
            "I can only assist with questions related to our products, orders, and support policies.",
            [],
            [],
            None,
            False,
        ),
        (
            AnswerabilityStatus.CLARIFICATION_REQUIRED,
            "Return eligibility depends on the product category [S1]. Could you share which product you purchased?",
            ["S1"],
            [],
            "Which product or category did you purchase?",
            False,
        ),
        (
            AnswerabilityStatus.CONFLICTING_INFORMATION,
            "One policy states a 14-day return window [S1], while another specifies 30 days [S2].",
            ["S1", "S2"],
            [],
            None,
            True,
        ),
    ],
)
def test_generate_rag_response_propagates_all_answerability_statuses(
    status_enum,
    answer_text,
    citation_ids,
    aspects,
    clarification,
    escalation,
):
    from app.generation.schemas import StructuredLLMResponse

    mock_db = MagicMock()
    mock_retrieval = RetrievalResponse(
        query="Customer support question",
        strategy="hybrid_rerank",
        results=_make_sample_chunks(),
        execution_time_ms=85.0,
    )
    mock_llm = StructuredLLMResponse(
        parsed_output=StructuredGenerationOutput(
            answer=answer_text,
            citation_ids=citation_ids,
            answerability_status=status_enum,
            unanswered_aspects=aspects,
            clarification_question=clarification,
            escalation_recommended=escalation,
        ),
        model_name=settings.LLM_MODEL_NAME,
        input_tokens=410,
        output_tokens=42,
        total_tokens=452,
        execution_time_ms=320.0,
        finish_reason="stop",
    )

    with (
        patch("app.generation.pipeline.retrieve_chunks", return_value=mock_retrieval),
        patch("app.generation.pipeline.llm_service.generate_structured", return_value=mock_llm),
    ):
        result = generate_rag_response(
            db=mock_db,
            request=GenerationRequest(query="Customer support question"),
        )

    assert result.answerability_status == status_enum
    assert result.unanswered_aspects == aspects
    assert result.clarification_question == clarification
    assert result.escalation_recommended is escalation
    assert result.citation_ids == citation_ids


def test_no_context_bypass_classifies_as_insufficient_context():
    mock_db = MagicMock()
    empty_retrieval = RetrievalResponse(
        query="Can I receive refunds in cryptocurrency?",
        strategy="hybrid_rerank",
        results=[],
        execution_time_ms=40.0,
    )

    with (
        patch("app.generation.pipeline.retrieve_chunks", return_value=empty_retrieval),
        patch("app.generation.pipeline.llm_service.generate_structured") as mock_llm,
    ):
        result = generate_rag_response(
            db=mock_db,
            request=GenerationRequest(query="Can I receive refunds in cryptocurrency?"),
        )

    mock_llm.assert_not_called()
    assert result.has_context is False
    assert result.llm_called is False
    assert result.answerability_status == AnswerabilityStatus.INSUFFICIENT_CONTEXT
    assert result.unanswered_aspects == []
    assert result.clarification_question is None
    assert result.escalation_recommended is False


def test_token_budget_dynamically_accounts_for_v3_prompt_and_extended_schema(monkeypatch):
    from app.generation.context_builder import (
        _get_schema_token_overhead,
        calculate_context_token_budget,
        count_estimated_tokens,
    )
    from app.generation.prompts import build_rag_prompt_skeleton

    monkeypatch.setattr(settings, "LLM_CONTEXT_WINDOW", 4_000)
    monkeypatch.setattr(settings, "MAX_CONTEXT_TOKENS", 3_500)
    monkeypatch.setattr(settings, "LLM_MAX_TOKENS", 1_000)
    monkeypatch.setattr(settings, "TOKEN_SAFETY_MARGIN", 256)

    query = "What is the return policy?"
    expected_prompt_tokens = sum(
        count_estimated_tokens(str(msg.content)) for msg in build_rag_prompt_skeleton(query)
    )
    expected_schema_tokens = _get_schema_token_overhead()
    expected_budget = 4_000 - expected_prompt_tokens - expected_schema_tokens - 1_000 - 256

    assert expected_schema_tokens > 0
    assert calculate_context_token_budget(query) == expected_budget
    
def test_generate_rag_response_skips_retry_when_first_response_has_truncated_finish_reason():
    from app.generation.schemas import StructuredLLMResponse

    mock_db = MagicMock()
    mock_retrieval = RetrievalResponse(
        query="What is the return policy?",
        strategy="hybrid_rerank",
        results=_make_sample_chunks(),
        execution_time_ms=80.0,
    )
    truncated_response = StructuredLLMResponse(
        parsed_output=StructuredGenerationOutput(
            answer="Unused products can be returned within 14 days [S1]",
            citation_ids=["S1"],
            answerability_status=AnswerabilityStatus.ANSWERABLE,
            unanswered_aspects=[],
            clarification_question=None,
            escalation_recommended=False,
        ),
        model_name=settings.LLM_MODEL_NAME,
        input_tokens=300,
        output_tokens=512,
        total_tokens=812,
        execution_time_ms=250.0,
        finish_reason="length",
    )

    with (
        patch("app.generation.pipeline.retrieve_chunks", return_value=mock_retrieval),
        patch(
            "app.generation.pipeline.llm_service.generate_structured",
            return_value=truncated_response,
        ) as mock_llm,
    ):
        with pytest.raises(LLMGenerationError, match="truncated"):
            generate_rag_response(
                db=mock_db,
                request=GenerationRequest(query="What is the return policy?"),
            )

    assert mock_llm.call_count == 1


def test_generate_rag_response_preserves_latency_and_marks_tokens_unknown_when_first_attempt_parse_fails():
    from app.generation.schemas import StructuredLLMResponse

    mock_db = MagicMock()
    mock_retrieval = RetrievalResponse(
        query="What is the return policy?",
        strategy="hybrid_rerank",
        results=_make_sample_chunks(),
        execution_time_ms=80.0,
    )
    second_good = StructuredLLMResponse(
        parsed_output=StructuredGenerationOutput(
            answer="Unused products can be returned within 14 days [S1].",
            citation_ids=["S1"],
            answerability_status=AnswerabilityStatus.ANSWERABLE,
            unanswered_aspects=[],
            clarification_question=None,
            escalation_recommended=False,
        ),
        raw_content='{"answer": "Unused products can be returned within 14 days [S1].", "citation_ids": ["S1"]}',
        model_name=settings.LLM_MODEL_NAME,
        input_tokens=420,
        output_tokens=30,
        total_tokens=450,
        execution_time_ms=240.0,
        finish_reason="stop",
    )

    calls = 0

    def _side_effect(messages, timings_out=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            if timings_out is not None:
                timings_out["llm_generation_ms"] = 185.0
            raise LLMGenerationError("LLM failed to produce a valid structured response.")
        if timings_out is not None:
            timings_out["llm_generation_ms"] = 240.0
        return second_good

    timings: dict[str, float] = {}
    with (
        patch("app.generation.pipeline.retrieve_chunks", return_value=mock_retrieval),
        patch("app.generation.pipeline.llm_service.generate_structured", side_effect=_side_effect),
    ):
        result = generate_rag_response(
            db=mock_db,
            request=GenerationRequest(query="What is the return policy?"),
            timings_out=timings,
        )

    assert result.generation_attempts == 2
    assert result.llm_response is not None
    assert result.llm_response.input_tokens is None
    assert result.llm_response.output_tokens is None
    assert result.llm_response.total_tokens is None
    assert result.llm_response.execution_time_ms == 425.0
    assert timings["llm_generation_ms"] == 425.0