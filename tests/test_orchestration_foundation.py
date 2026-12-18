import time
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.conversation.schemas import (
    ConversationIntelligenceResponse,
    IntentType,
    RetrievalQueryItem,
)
from app.core.config import Settings, settings
from app.generation.schemas import (
    AnswerabilityStatus,
    CitedSource,
    ContextBuildResult,
    RAGGenerationResult,
    ResponseValidationResult,
    RetrievalScores,
    SourceMappingEntry,
)
from app.orchestration import (
    HistoryTurn,
    build_supportiq_graph,
    create_initial_graph_state,
    invoke_supportiq_graph,
)
from app.orchestration.nodes import _record_node_telemetry
from app.orchestration.routing import route_after_intelligence
from app.retrieval.schemas import ChunkResult, RetrievalResponse


def _chunk(chunk_id: str, content: str = "Subscription cancellation policy.") -> ChunkResult:
    return ChunkResult(
        chunk_id=chunk_id,
        document_id=1,
        content=content,
        metadata={"filename": "policy.md", "page_number": 1},
        rerank_score=0.9,
    )


def _mock_rag_result(query: str) -> RAGGenerationResult:
    source_map = {
        "S1": SourceMappingEntry(
            citation_id="S1",
            chunk_id="chunk_1",
            document_id=1,
            filename="policy.md",
            page_number=1,
            chunk_index=0,
            heading_path=["Billing"],
            retrieval_scores=RetrievalScores(rerank_score=0.9),
        )
    }
    return RAGGenerationResult(
        query=query,
        answer=f"Answer for: {query} [S1].",
        citation_ids=["S1"],
        cited_sources=[
            CitedSource(
                citation_id="S1",
                filename="policy.md",
                document_id=1,
                chunk_id="chunk_1",
                page_number=1,
                heading_path=["Billing"],
            )
        ],
        answerability_status=AnswerabilityStatus.ANSWERABLE,
        unanswered_aspects=[],
        clarification_question=None,
        escalation_recommended=False,
        prompt_version="v3.3",
        has_context=True,
        llm_called=True,
        generation_attempts=1,
        validation_result=ResponseValidationResult(is_valid=True, errors=[]),
        citation_map=source_map,
        retrieval_response=RetrievalResponse(
            query=query,
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[],
            execution_time_ms=5.0,
        ),
        context_result=ContextBuildResult(
            formatted_context="[S1] Subscription cancellation policy.",
            citation_map=source_map,
            original_chunk_count=1,
            included_chunk_count=1,
            removed_duplicate_count=0,
            excluded_due_to_budget_count=0,
            context_token_budget=settings.MAX_CONTEXT_TOKENS,
            estimated_context_tokens=20,
            execution_time_ms=1.0,
        ),
        execution_time_ms=25.0,
    )


def test_initial_state_isolation():
    cid = str(uuid4())
    state_a = create_initial_graph_state(conversation_id=cid, customer_message="  Hello  ")
    state_b = create_initial_graph_state(conversation_id=cid, customer_message="Refund policy?")

    assert state_a["customer_message"] == "Hello"
    assert state_b["customer_message"] == "Refund policy?"
    assert state_a is not state_b
    assert state_a["evidence_status"] == "pending"
    assert state_a["execution_trace"] == []
    assert state_b["execution_trace"] == []


def test_nested_state_isolation():
    cid = str(uuid4())
    shared_history: list[HistoryTurn] = [
        {
            "role": "customer",
            "content": "Previous message",
            "metadata": {"nested": {"flag": True}, "tags": ["billing"]},
            "created_at": "2026-01-01T00:00:00Z",
        }
    ]
    shared_filters = {"category": {"sub": "refunds"}}

    state_a = create_initial_graph_state(
        conversation_id=cid,
        customer_message="Turn 1",
        conversation_history=shared_history,
        metadata_filters=shared_filters,
    )
    state_b = create_initial_graph_state(
        conversation_id=cid,
        customer_message="Turn 2",
        conversation_history=shared_history,
        metadata_filters=shared_filters,
    )

    state_a["conversation_history"][0]["metadata"]["nested"]["flag"] = False
    state_a["conversation_history"][0]["metadata"]["tags"].append("mutated")
    state_a["metadata_filters"]["category"]["sub"] = "mutated"  # type: ignore[index]

    assert shared_history[0]["metadata"]["nested"]["flag"] is True
    assert state_b["conversation_history"][0]["metadata"]["nested"]["flag"] is True
    assert state_b["conversation_history"][0]["metadata"]["tags"] == ["billing"]
    assert state_b["metadata_filters"] == {"category": {"sub": "refunds"}}


@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_direct_greeting_routing_skips_retrieval_and_generation(mock_analyze):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Hello!",
        intents=[IntentType.GREETING],
    )
    cid = str(uuid4())
    result = invoke_supportiq_graph(
        conversation_id=cid,
        customer_message="Hello!",
        turn_id=1,
        db=MagicMock(),
    )

    visited_nodes = [entry["node"] for entry in result["execution_trace"]]
    assert visited_nodes == ["intelligence", "direct_response", "finalize_output"]
    assert result["intents"] == [IntentType.GREETING]
    assert result["retrieval_attempts"] == 0
    assert result["generation_attempts"] == 0
    assert result["resolution_status"] == "not_applicable"
    assert result["final_response"] is not None
    assert result["final_response"]["resolution_status"] == "not_applicable"
    assert result["final_response"]["answerability_status"] == AnswerabilityStatus.ANSWERABLE.value


def test_clarification_routing_bypasses_retrieval():
    cid = str(uuid4())
    state = create_initial_graph_state(conversation_id=cid, customer_message="Cancel it")
    state["intents"] = [IntentType.SUBSCRIPTION_BILLING]
    state["requires_clarification"] = True
    state["clarification_question"] = "Which subscription would you like to cancel?"

    assert route_after_intelligence(state) == "direct_response"


def test_mixed_intent_routing_triggers_retrieval():
    cid = str(uuid4())
    state = create_initial_graph_state(
        conversation_id=cid,
        customer_message="Hi, where is my order?",
    )
    state["intents"] = [IntentType.GREETING, IntentType.ORDER_SHIPPING]
    state["requires_clarification"] = False

    assert route_after_intelligence(state) == "retrieval"


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.evaluate_retrieved_context")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_support_query_routes_through_retrieval_and_generation(
    mock_analyze, mock_retrieve, mock_evaluate, mock_generate
):
    query = "How do I cancel my subscription?"
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query=query,
        intents=[IntentType.GENERAL_SUPPORT],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.GENERAL_SUPPORT, query=query)
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query=query,
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_chunk("chunk_1")],
        execution_time_ms=5.0,
    )
    mock_evaluate.return_value = MagicMock(
        evidence_status="sufficient",
        reason="Retrieved evidence covers the request.",
        missing_information=[],
        requires_customer_clarification=False,
        clarification_question=None,
        llm_called=False,
        evidence_chunk_ids=["chunk_1"],
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        structured_invocation_attempts=0,
    )
    mock_generate.return_value = _mock_rag_result(query=query)

    cid = str(uuid4())
    result = invoke_supportiq_graph(
        conversation_id=cid,
        customer_message=query,
        turn_id=2,
        db=MagicMock(),
    )

    visited_nodes = [entry["node"] for entry in result["execution_trace"]]
    assert visited_nodes == [
        "intelligence",
        "retrieval",
        "context_evaluation",
        "generation",
        "finalize_output",
    ]
    assert result["intents"] == [IntentType.GENERAL_SUPPORT]
    assert result["retrieval_attempts"] == 1
    assert result["generation_attempts"] == 1
    assert result["previous_queries"] == [query]
    assert result["resolution_status"] == "resolved"
    assert result["final_response"] is not None
    assert query in result["final_response"]["answer"]


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.evaluate_retrieved_context")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_independent_invocations_do_not_leak_state(
    mock_analyze, mock_retrieve, mock_evaluate, mock_generate
):
    graph = build_supportiq_graph()
    cid_1 = str(uuid4())
    cid_2 = str(uuid4())

    mock_analyze.side_effect = [
        ConversationIntelligenceResponse(
            resolved_query="Where is my order?",
            intents=[IntentType.ORDER_SHIPPING],
            retrieval_queries=[
                RetrievalQueryItem(intent=IntentType.ORDER_SHIPPING, query="Where is my order?")
            ],
        ),
        ConversationIntelligenceResponse(
            resolved_query="Hi",
            intents=[IntentType.GREETING],
        ),
    ]
    mock_retrieve.return_value = RetrievalResponse(
        query="Where is my order?",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_chunk("chunk_1")],
        execution_time_ms=5.0,
    )
    mock_evaluate.return_value = MagicMock(
        evidence_status="sufficient",
        reason="Retrieved evidence covers the request.",
        missing_information=[],
        requires_customer_clarification=False,
        clarification_question=None,
        llm_called=False,
        evidence_chunk_ids=["chunk_1"],
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        structured_invocation_attempts=0,
    )
    mock_generate.return_value = _mock_rag_result(query="Where is my order?")

    first = invoke_supportiq_graph(
        conversation_id=cid_1,
        customer_message="Where is my order?",
        db=MagicMock(),
        graph=graph,
    )
    second = invoke_supportiq_graph(
        conversation_id=cid_2,
        customer_message="Hi",
        db=MagicMock(),
        graph=graph,
    )

    assert len(first["execution_trace"]) == 5
    assert first["previous_queries"] == ["Where is my order?"]

    assert len(second["execution_trace"]) == 3
    assert second["previous_queries"] == []
    assert second["retrieval_attempts"] == 0
    assert second["conversation_id"] == cid_2


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.evaluate_retrieved_context")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_same_conversation_invocations_do_not_inherit_stale_state(
    mock_analyze, mock_retrieve, mock_evaluate, mock_generate
):
    graph = build_supportiq_graph()
    shared_cid = str(uuid4())

    mock_analyze.side_effect = [
        ConversationIntelligenceResponse(
            resolved_query="What is the refund window?",
            intents=[IntentType.REFUND_RETURN],
            retrieval_queries=[
                RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="What is the refund window?")
            ],
        ),
        ConversationIntelligenceResponse(
            resolved_query="Hello",
            intents=[IntentType.GREETING],
        ),
    ]
    mock_retrieve.return_value = RetrievalResponse(
        query="What is the refund window?",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_chunk("chunk_1")],
        execution_time_ms=5.0,
    )
    mock_evaluate.return_value = MagicMock(
        evidence_status="sufficient",
        reason="Retrieved evidence covers the request.",
        missing_information=[],
        requires_customer_clarification=False,
        clarification_question=None,
        llm_called=False,
        evidence_chunk_ids=["chunk_1"],
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        structured_invocation_attempts=0,
    )
    mock_generate.return_value = _mock_rag_result(query="What is the refund window?")

    turn_1 = invoke_supportiq_graph(
        conversation_id=shared_cid,
        customer_message="What is the refund window?",
        turn_id=1,
        db=MagicMock(),
        graph=graph,
    )
    turn_2 = invoke_supportiq_graph(
        conversation_id=shared_cid,
        customer_message="Hello",
        turn_id=2,
        db=MagicMock(),
        graph=graph,
    )

    assert turn_1["turn_id"] == 1
    assert turn_1["previous_queries"] == ["What is the refund window?"]
    assert turn_1["retrieval_attempts"] == 1

    assert turn_2["conversation_id"] == shared_cid
    assert turn_2["turn_id"] == 2
    assert turn_2["previous_queries"] == []
    assert turn_2["retrieval_attempts"] == 0
    assert turn_2["generation_attempts"] == 0
    assert turn_2["resolution_status"] == "not_applicable"
    assert len(turn_2["execution_trace"]) == 3


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.evaluate_retrieved_context")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_diagnostics_disabled_skips_traces_and_timings(
    mock_analyze, mock_retrieve, mock_evaluate, mock_generate, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings, "ORCHESTRATION_DIAGNOSTICS_ENABLED", False)
    query = "How do I reset my password?"
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query=query,
        intents=[IntentType.ACCOUNT_ACCESS],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.ACCOUNT_ACCESS, query=query)
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query=query,
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_chunk("chunk_1")],
        execution_time_ms=5.0,
    )
    mock_evaluate.return_value = MagicMock(
        evidence_status="sufficient",
        reason="Retrieved evidence covers the request.",
        missing_information=[],
        requires_customer_clarification=False,
        clarification_question=None,
        llm_called=False,
        evidence_chunk_ids=["chunk_1"],
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        structured_invocation_attempts=0,
    )
    mock_generate.return_value = _mock_rag_result(query=query)

    result = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message=query,
        db=MagicMock(),
    )

    assert result["execution_trace"] == []
    assert result["node_timings_ms"] == {}
    assert result["final_response"] is not None


def test_repeated_node_telemetry_accumulates_timings():
    state = create_initial_graph_state(
        conversation_id=str(uuid4()),
        customer_message="Test timing accumulation",
    )

    pass_1 = _record_node_telemetry(state, "retrieval", time.perf_counter() - 0.01, detail="pass 1")
    state["node_timings_ms"] = pass_1["node_timings_ms"]
    state["execution_trace"] = state["execution_trace"] + pass_1["execution_trace"]

    pass_2 = _record_node_telemetry(state, "retrieval", time.perf_counter() - 0.02, detail="pass 2")
    state["node_timings_ms"] = pass_2["node_timings_ms"]
    state["execution_trace"] = state["execution_trace"] + pass_2["execution_trace"]

    assert len(state["execution_trace"]) == 2
    assert state["node_timings_ms"]["retrieval"] >= 25.0
    assert state["node_timings_ms"]["retrieval"] == round(
        state["execution_trace"][0]["duration_ms"] + state["execution_trace"][1]["duration_ms"],
        3,
    )


def test_invalid_orchestration_settings_rejected():
    with pytest.raises(ValidationError):
        Settings(MAX_RETRIEVAL_REFINEMENTS=-1)

    with pytest.raises(ValidationError):
        Settings(MAX_GENERATION_CORRECTIONS=-1)

    with pytest.raises(ValidationError):
        Settings(GRAPH_RECURSION_LIMIT=4)