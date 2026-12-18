from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from langgraph.runtime import Runtime

from app.conversation.pipeline import process_conversational_message
from app.conversation.prompts import format_conversation_history
from app.conversation.schemas import (
    ConversationIntelligenceResponse,
    ConversationalMessageRequest,
    ConversationalMessageResponse,
    IntentType,
    RetrievalQueryItem,
)
from app.core.config import settings
from app.db.models import Message
from app.generation.exceptions import LLMGenerationError
from app.generation.schemas import (
    AnswerabilityStatus,
    CitedSource,
    ContextBuildResult,
    RAGGenerationResult,
    ResponseValidationResult,
    RetrievalScores,
    SourceMappingEntry,
)
from app.orchestration import build_supportiq_graph, invoke_supportiq_graph
from app.orchestration.context import SupportIQRuntimeContext
from app.orchestration.nodes import UNKNOWN_INTENT_CLARIFICATION, direct_response_node
from app.orchestration.state import create_initial_graph_state
from app.retrieval.schemas import ChunkResult, RetrievalResponse


@pytest.fixture(autouse=True)
def mock_context_evaluation():
    with patch(
        "app.orchestration.nodes.evaluate_retrieved_context"
    ) as mock_evaluate:
        def evaluate_side_effect(**kwargs):
            chunks = kwargs.get("retrieved_chunks") or []
            return SimpleNamespace(
                evidence_status=(
                    "sufficient" if chunks else "insufficient"
                ),
                reason=(
                    "Sufficient test evidence."
                    if chunks
                    else "No retrieved evidence."
                ),
                missing_information=[],
                requires_customer_clarification=False,
                clarification_question=None,
                llm_called=False,
                evidence_chunk_ids=[
                    chunk.chunk_id for chunk in chunks
                ],
                included_chunk_count=len(chunks),
                excluded_due_to_budget_count=0,
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                structured_invocation_attempts=0,
                execution_time_ms=0.0,
            )

        mock_evaluate.side_effect = evaluate_side_effect
        yield mock_evaluate


def _make_chunk(
    chunk_id: str,
    doc_id: int = 1,
    content: str = "Refund policy allows 30 days.",
) -> ChunkResult:
    return ChunkResult(
        chunk_id=chunk_id,
        document_id=doc_id,
        content=content,
        metadata={"filename": "policy.md", "page_number": 1},
        rerank_score=0.9,
    )


def _make_rag_result(
    *,
    query: str,
    answer: str = "You can request a refund within 30 days [S1].",
    status: AnswerabilityStatus = AnswerabilityStatus.ANSWERABLE,
    citations: list[CitedSource] | None = None,
    escalation: bool = False,
    attempts: int = 1,
    has_context: bool = True,
    citation_map: dict[str, SourceMappingEntry] | None = None,
    estimated_tokens: int = 20,
) -> RAGGenerationResult:
    cited = (
        citations
        if citations is not None
        else [
            CitedSource(
                citation_id="S1",
                filename="policy.md",
                document_id=1,
                chunk_id="chunk_1",
                page_number=1,
                heading_path=["Returns"],
            )
        ]
    )
    resolved_map = (
        citation_map
        if citation_map is not None
        else (
            {
                "S1": SourceMappingEntry(
                    citation_id="S1",
                    chunk_id="chunk_1",
                    document_id=1,
                    filename="policy.md",
                    page_number=1,
                    chunk_index=0,
                    heading_path=["Returns"],
                    retrieval_scores=RetrievalScores(rerank_score=0.9),
                )
            }
            if has_context
            else {}
        )
    )
    return RAGGenerationResult(
        query=query,
        answer=answer,
        citation_ids=[c.citation_id for c in cited],
        cited_sources=cited,
        answerability_status=status,
        unanswered_aspects=[],
        clarification_question=None,
        escalation_recommended=escalation,
        prompt_version="v3.3",
        has_context=has_context,
        llm_called=has_context,
        generation_attempts=attempts,
        validation_result=ResponseValidationResult(is_valid=True, errors=[]) if has_context else None,
        citation_map=resolved_map,
        retrieval_response=RetrievalResponse(
            query=query,
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[],
            execution_time_ms=5.0,
        ),
        context_result=ContextBuildResult(
            formatted_context="[S1] Refund policy allows 30 days." if has_context else "",
            citation_map=resolved_map,
            original_chunk_count=1 if has_context else 0,
            included_chunk_count=1 if has_context else 0,
            removed_duplicate_count=0,
            excluded_due_to_budget_count=0,
            context_token_budget=settings.MAX_CONTEXT_TOKENS,
            estimated_context_tokens=estimated_tokens if has_context else 0,
            execution_time_ms=1.0,
        ),
        execution_time_ms=25.0,
    )


def _mock_db_and_persistence():
    db = MagicMock()
    saved_messages: list[SimpleNamespace] = []

    def save_message_side_effect(
        *,
        db,
        conversation_id,
        role,
        content,
        metadata=None,
        reply_to_message_id=None,
    ):
        msg = SimpleNamespace(
            id=len(saved_messages) + 100,
            conversation_id=conversation_id,
            role=role,
            content=content,
            metadata_=metadata or {},
            reply_to_message_id=reply_to_message_id,
            created_at=datetime.now(timezone.utc),
        )
        saved_messages.append(msg)
        return msg

    def save_assistant_side_effect(
        *,
        db,
        conversation_id,
        reply_to_message_id,
        content,
        metadata=None,
    ):
        for msg in saved_messages:
            if (
                msg.role == "assistant"
                and msg.conversation_id == conversation_id
                and msg.reply_to_message_id == reply_to_message_id
            ):
                return msg
        return save_message_side_effect(
            db=db,
            conversation_id=conversation_id,
            role="assistant",
            content=content,
            metadata=metadata,
            reply_to_message_id=reply_to_message_id,
        )

    return (
        db,
        saved_messages,
        save_message_side_effect,
        save_assistant_side_effect,
    )


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_greeting_skips_retrieval_and_generation(mock_analyze, mock_retrieve, mock_generate):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Hi there",
        intents=[IntentType.GREETING],
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Hi there",
        db=MagicMock(),
    )

    assert [t["node"] for t in state["execution_trace"]] == [
        "intelligence",
        "direct_response",
        "finalize_output",
    ]
    assert state["answerability_status"] == AnswerabilityStatus.ANSWERABLE
    assert state["resolution_status"] == "not_applicable"
    assert state["validation_passed"] is False
    mock_retrieve.assert_not_called()
    mock_generate.assert_not_called()


def test_empty_intents_falls_back_to_unknown_intent_clarification():
    state = create_initial_graph_state(
        conversation_id=str(uuid4()),
        customer_message="...",
    )
    state["intents"] = []
    runtime = Runtime(context=SupportIQRuntimeContext())

    updates = direct_response_node(state, runtime)

    assert updates["answer"] == UNKNOWN_INTENT_CLARIFICATION
    assert updates["clarification_question"] == UNKNOWN_INTENT_CLARIFICATION
    assert updates["answerability_status"] == AnswerabilityStatus.CLARIFICATION_REQUIRED
    assert updates["resolution_status"] == "clarification_needed"
    assert updates["validation_passed"] is False


@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_context_only_message_direct_acknowledgement(mock_analyze, mock_retrieve):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="My order number is #88412",
        intents=[IntentType.CONTEXT_ONLY],
        entities={"order_id": "88412"},
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="My order number is #88412",
        db=MagicMock(),
    )

    assert state["answerability_status"] == AnswerabilityStatus.ANSWERABLE
    assert state["resolution_status"] == "not_applicable"
    assert state["entities"] == {"order_id": "88412"}
    mock_retrieve.assert_not_called()


@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_clarification_returns_actual_question(mock_analyze, mock_retrieve):
    question = "Which order are you referring to—your recent laptop or headphones order?"
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Cancel my order",
        intents=[IntentType.ORDER_SHIPPING],
        requires_clarification=True,
        clarification_question=question,
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Cancel it",
        db=MagicMock(),
    )

    assert state["answer"] == question
    assert state["clarification_question"] == question
    assert state["answerability_status"] == AnswerabilityStatus.CLARIFICATION_REQUIRED
    assert state["resolution_status"] == "clarification_needed"
    mock_retrieve.assert_not_called()


@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_out_of_domain_rejection(mock_analyze, mock_retrieve):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Who won the World Cup?",
        intents=[IntentType.OUT_OF_DOMAIN],
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Who won the World Cup?",
        db=MagicMock(),
    )

    assert state["answerability_status"] == AnswerabilityStatus.OUT_OF_DOMAIN
    assert state["resolution_status"] == "out_of_domain"
    assert state["escalation_recommended"] is False
    mock_retrieve.assert_not_called()


@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_human_support_request_escalation(mock_analyze, mock_retrieve):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Connect me to an agent",
        intents=[IntentType.HUMAN_SUPPORT],
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Connect me to an agent",
        db=MagicMock(),
    )

    assert state["escalation_recommended"] is True
    assert state["resolution_status"] == "escalation_required"
    assert state["answerability_status"] == AnswerabilityStatus.INSUFFICIENT_CONTEXT
    mock_retrieve.assert_not_called()


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.evaluate_retrieved_context")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_greeting_plus_actionable_intent_triggers_retrieval(
    mock_analyze, mock_retrieve, mock_evaluate, mock_generate
):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="What is your refund policy?",
        intents=[IntentType.GREETING, IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund policy")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="refund policy",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk("chunk_1")],
        execution_time_ms=6.0,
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
    mock_generate.return_value = _make_rag_result(query="What is your refund policy?")

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Hi, what is your refund policy?",
        db=MagicMock(),
    )

    assert [t["node"] for t in state["execution_trace"]] == [
        "intelligence",
        "retrieval",
        "context_evaluation",
        "generation",
        "finalize_output",
    ]
    mock_retrieve.assert_called_once()
    mock_generate.assert_called_once()


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_human_support_plus_actionable_intent_generates_answer_and_escalates(
    mock_analyze, mock_retrieve, mock_generate
):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="What is the refund window and connect me to human support",
        intents=[IntentType.REFUND_RETURN, IntentType.HUMAN_SUPPORT],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund window")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="refund window",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk("chunk_1")],
        execution_time_ms=5.0,
    )
    mock_generate.return_value = _make_rag_result(
        query="What is the refund window and connect me to human support",
        answer="You can request a refund within 30 days [S1].",
        escalation=False,
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="What is the refund window? Also connect me to a human agent.",
        db=MagicMock(),
    )

    assert "30 days [S1]" in state["answer"]
    assert "human support team" in state["answer"].lower()
    assert state["escalation_recommended"] is True
    assert state["resolution_status"] == "escalation_required"


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_metadata_filters_reach_retrieval(mock_analyze, mock_retrieve, mock_generate):
    filters = {"category": "billing", "region": "IN"}
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="GST invoice format",
        intents=[IntentType.SUBSCRIPTION_BILLING],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.SUBSCRIPTION_BILLING, query="GST invoice")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="GST invoice",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk("chunk_1")],
        execution_time_ms=4.0,
    )
    mock_generate.return_value = _make_rag_result(query="GST invoice format")

    invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="GST invoice format",
        db=MagicMock(),
        metadata_filters=filters,
    )

    retrieval_request = mock_retrieve.call_args.kwargs["request"]
    assert retrieval_request.metadata_filters == filters


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_actual_evidence_diagnostics_captured_in_generation_node(
    mock_analyze, mock_retrieve, mock_generate
):
    diagnostics_out: dict = {}
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Refund policy",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund policy")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="refund policy",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk("chunk_1", content="Refunds are processed in 5 business days.")],
        execution_time_ms=4.0,
    )
    mock_generate.return_value = _make_rag_result(
        query="Refund policy",
        estimated_tokens=142,
    )

    invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Refund policy",
        db=MagicMock(),
        diagnostics_out=diagnostics_out,
    )

    assert diagnostics_out["generation_invoked"] is True
    assert diagnostics_out["supplied_citation_map"] == {"S1": "chunk_1"}
    assert diagnostics_out["supplied_chunk_contents"] == {
        "chunk_1": "Refunds are processed in 5 business days."
    }
    assert diagnostics_out["estimated_context_tokens"] == 142
    assert diagnostics_out["context_token_budget"] == settings.MAX_CONTEXT_TOKENS


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_empty_retrieval_preserves_insufficient_context_handling(
    mock_analyze, mock_retrieve, mock_generate, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings, "MAX_RETRIEVAL_REFINEMENTS", 0)
    diagnostics_out: dict = {}
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Obscure policy question",
        intents=[IntentType.GENERAL_SUPPORT],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.GENERAL_SUPPORT, query="obscure policy")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="obscure policy",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[],
        execution_time_ms=3.0,
    )
    mock_generate.return_value = _make_rag_result(
        query="Obscure policy question",
        answer="I'm sorry, I couldn't find enough information in our support documentation to answer your question.",
        status=AnswerabilityStatus.INSUFFICIENT_CONTEXT,
        citations=[],
        attempts=0,
        has_context=False,
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Obscure policy question",
        db=MagicMock(),
        diagnostics_out=diagnostics_out,
    )

    assert state["queries_without_evidence"] == ["general_support: obscure policy"]
    assert state["answerability_status"] == AnswerabilityStatus.INSUFFICIENT_CONTEXT
    assert state["llm_generation_attempts"] == 0
    assert state["validation_passed"] is False
    assert state["generation_diagnostics"]["validation_performed"] is False
    assert state["resolution_status"] == "unresolved"
    assert diagnostics_out["estimated_context_tokens"] == 0


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_generation_failure_keeps_customer_message_persisted(
    mock_analyze, mock_retrieve, mock_generate
):
    cid = uuid4()
    db, saved_messages, save_side_effect, save_assistant_side_effect = _mock_db_and_persistence()

    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Help with my bill",
        intents=[IntentType.SUBSCRIPTION_BILLING],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.SUBSCRIPTION_BILLING, query="billing help")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="billing help",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk("chunk_1")],
        execution_time_ms=4.0,
    )
    mock_generate.side_effect = LLMGenerationError("Validation failed after corrective retry")

    with (
        patch("app.conversation.pipeline.conversation_service.get_recent_messages", return_value=[]),
        patch("app.conversation.pipeline.conversation_service.save_message", side_effect=save_side_effect),
        patch(
            "app.conversation.pipeline.conversation_service.save_assistant_message_idempotent",
            side_effect=save_assistant_side_effect,
        ),
        pytest.raises(LLMGenerationError, match="Validation failed after corrective retry"),
    ):
        process_conversational_message(
            db=db,
            conversation_id=cid,
            request=ConversationalMessageRequest(message="Help with my bill"),
        )

    assert len(saved_messages) == 1
    assert saved_messages[0].role == "customer"
    assert saved_messages[0].content == "Help with my bill"


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_memory_budget_enforced_on_history_formatting(
    mock_analyze, mock_retrieve, mock_generate, monkeypatch: pytest.MonkeyPatch
):
    cid = uuid4()
    db, saved_messages, save_side_effect, save_assistant_side_effect = _mock_db_and_persistence()
    monkeypatch.setattr(settings, "CONVERSATION_HISTORY_TOKEN_BUDGET", 40)

    older_msg = Message(
        id=1,
        conversation_id=cid,
        role="customer",
        content="Older turn " * 40,
        metadata_={},
        created_at=datetime.now(timezone.utc),
    )
    recent_msg = Message(
        id=2,
        conversation_id=cid,
        role="assistant",
        content="Recent short reply.",
        metadata_={},
        created_at=datetime.now(timezone.utc),
    )

    db.execute.return_value.scalars.return_value.all.return_value = [recent_msg, older_msg]

    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Refund policy",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund policy")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="refund policy",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk("chunk_1")],
        execution_time_ms=4.0,
    )
    mock_generate.return_value = _make_rag_result(query="Refund policy")

    with (
        patch(
            "app.conversation.pipeline.conversation_service.get_conversation",
            return_value=SimpleNamespace(id=cid),
        ),
        patch(
            "app.conversation.pipeline.conversation_service.save_message",
            side_effect=save_side_effect,
        ),
        patch(
            "app.conversation.pipeline.conversation_service.save_assistant_message_idempotent",
            side_effect=save_assistant_side_effect,
        ),
    ):
        process_conversational_message(
            db=db,
            conversation_id=cid,
            request=ConversationalMessageRequest(message="Refund policy"),
        )

    passed_history = mock_analyze.call_args.kwargs["history"]
    assert len(passed_history) == 1
    assert passed_history[0].content == "Recent short reply."

    passed_history_text = mock_generate.call_args.kwargs["history_text"]
    assert "Older turn" not in passed_history_text
    assert "Recent short reply." in passed_history_text
    assert len(saved_messages) == 2


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_consecutive_turns_no_stale_state(mock_analyze, mock_retrieve, mock_generate):
    cid = uuid4()
    db, saved_messages, save_side_effect, save_assistant_side_effect = _mock_db_and_persistence()
    isolated_graph = build_supportiq_graph()

    mock_analyze.side_effect = [
        ConversationIntelligenceResponse(
            resolved_query="Refund policy",
            intents=[IntentType.REFUND_RETURN],
            retrieval_queries=[
                RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund policy")
            ],
        ),
        ConversationIntelligenceResponse(
            resolved_query="Thanks!",
            intents=[IntentType.GREETING],
        ),
    ]
    mock_retrieve.return_value = RetrievalResponse(
        query="refund policy",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk("chunk_1")],
        execution_time_ms=4.0,
    )
    mock_generate.return_value = _make_rag_result(query="Refund policy")

    with (
        patch("app.conversation.pipeline.conversation_service.get_recent_messages", return_value=[]),
        patch("app.conversation.pipeline.conversation_service.save_message", side_effect=save_side_effect),
        patch(
            "app.conversation.pipeline.conversation_service.save_assistant_message_idempotent",
            side_effect=save_assistant_side_effect,
        ),
        patch("app.orchestration.graph.supportiq_graph", isolated_graph),
    ):
        resp_1 = process_conversational_message(
            db=db,
            conversation_id=cid,
            request=ConversationalMessageRequest(message="Refund policy"),
        )
        resp_2 = process_conversational_message(
            db=db,
            conversation_id=cid,
            request=ConversationalMessageRequest(message="Thanks!"),
        )

    assert isinstance(resp_1, ConversationalMessageResponse)
    assert isinstance(resp_2, ConversationalMessageResponse)
    assert len(resp_1.citations) == 1
    assert resp_2.citations == []
    assert resp_2.intents == [IntentType.GREETING]
    assert len(saved_messages) == 4