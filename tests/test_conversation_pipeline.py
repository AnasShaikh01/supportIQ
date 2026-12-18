from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID, uuid4
import pytest
from fastapi.testclient import TestClient
from app.conversation.intelligence import conversation_intelligence_service
from app.conversation.pipeline import _execute_multi_query_retrieval
from app.conversation.schemas import (
    ConversationIntelligenceResponse,
    IntentType,
    RetrievalQueryItem,
)
from app.conversation.service import conversation_service
from app.core.config import settings
from app.db.database import engine
from app.db.models import Base, Conversation
from app.db.session import SessionLocal
from app.generation.exceptions import LLMProviderUnavailableError
from app.generation.llm_service import llm_service
from app.generation.schemas import (
    AnswerabilityStatus,
    StructuredGenerationOutput,
    StructuredLLMResponse,
)
from app.main import app
from app.retrieval.schemas import ChunkResult, RetrievalResponse


@pytest.fixture(scope="module", autouse=True)
def ensure_tables():
    Base.metadata.create_all(bind=engine)


@pytest.fixture
def db_session():
    session = SessionLocal()
    created_ids: list[UUID] = []
    try:
        yield session, created_ids
    finally:
        if created_ids:
            session.query(Conversation).filter(Conversation.id.in_(created_ids)).delete(
                synchronize_session=False
            )
            session.commit()
        session.close()


def _chunk(chunk_id: str, content: str, filename: str = "policy.md") -> ChunkResult:
    return ChunkResult(
        chunk_id=chunk_id,
        document_id=1,
        content=content,
        metadata={"filename": filename, "chunk_index": 0},
        rerank_score=1.5,
    )


def _mock_structured_gen(
    answer: str,
    citation_ids: list[str],
    status: AnswerabilityStatus = AnswerabilityStatus.ANSWERABLE,
    unanswered: list[str] | None = None,
    clarification: str | None = None,
    escalation: bool = False,
) -> StructuredLLMResponse:
    return StructuredLLMResponse(
        parsed_output=StructuredGenerationOutput(
            answer=answer,
            citation_ids=citation_ids,
            answerability_status=status,
            unanswered_aspects=unanswered or [],
            clarification_question=clarification,
            escalation_recommended=escalation,
        ),
        raw_content="",
        model_name="openai/gpt-oss-120b",
        provider="groq",
        input_tokens=100,
        output_tokens=40,
        total_tokens=140,
        execution_time_ms=15.0,
        finish_reason="stop",
    )


def _mock_context_evaluation(
    status: str = "sufficient",
    missing_information: list[str] | None = None,
    evidence_chunk_ids: list[str] | None = None,
):
    chunk_ids = evidence_chunk_ids or []
    return SimpleNamespace(
        evidence_status=status,
        reason=f"Controlled test assessment: {status}",
        missing_information=missing_information or [],
        requires_customer_clarification=False,
        clarification_question=None,
        llm_called=False,
        evidence_chunk_ids=chunk_ids,
        included_chunk_count=len(chunk_ids),
        excluded_due_to_budget_count=0,
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        structured_invocation_attempts=0,
        execution_time_ms=0.0,
    )


def test_multi_query_retrieval_merges_round_robin_and_deduplicates(db_session):
    session, _ = db_session
    queries = [
        RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="UPI refund timeline"),
        RetrievalQueryItem(intent=IntentType.ACCOUNT_ACCESS, query="How to enable MFA"),
    ]

    r1 = RetrievalResponse(
        query="UPI refund timeline",
        strategy="hybrid_rerank",
        results=[
            _chunk("c_shared", "Shared security and refund note"),
            _chunk("c_refund_2", "UPI refunds settle within 5 business days"),
        ],
        execution_time_ms=10.0,
    )
    r2 = RetrievalResponse(
        query="How to enable MFA",
        strategy="hybrid_rerank",
        results=[
            _chunk("c_shared", "Shared security and refund note"),
            _chunk("c_mfa_2", "Enable MFA under Account Security settings"),
        ],
        execution_time_ms=12.0,
    )

    timings: dict[str, float] = {}
    with patch("app.orchestration.nodes.retrieve_chunks", side_effect=[r1, r2]):
        merged, empty_queries = _execute_multi_query_retrieval(
            db=session,
            retrieval_queries=queries,
            resolved_query="UPI refund timeline and MFA setup",
            metadata_filters=None,
            timings_out=timings,
        )

    assert empty_queries == []
    assert [c.chunk_id for c in merged.results] == ["c_shared", "c_refund_2", "c_mfa_2"]
    assert timings["retrieval_total_ms"] == 22.0


def test_end_to_end_conversational_turns_and_routing(db_session):
    session, created_ids = db_session
    client = TestClient(app)

    create_resp = client.post("/api/v1/conversations", json={"title": "Multi-turn test"})
    assert create_resp.status_code == 201
    conv_id = create_resp.json()["id"]
    created_ids.append(UUID(conv_id))

    # Turn 1: Greeting -> direct conversational response without retrieval
    greeting_intel = ConversationIntelligenceResponse(
        resolved_query="Hi there!",
        intents=[IntentType.GREETING],
        entities={},
        retrieval_queries=[],
        requires_clarification=False,
        clarification_question=None,
    )
    with patch.object(
        conversation_intelligence_service, "analyze", return_value=greeting_intel
    ) as mock_analyze, patch(
        "app.orchestration.nodes.retrieve_chunks"
    ) as mock_retrieve:
        resp1 = client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            json={"message": "Hi there!"},
        )
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["intents"] == ["greeting"]
    assert body1["answerability_status"] == "answerable"
    assert mock_retrieve.call_count == 0
    assert mock_analyze.call_args.kwargs["history"] == []

    # Turn 2: Out-of-domain request -> direct rejection without retrieval
    ood_intel = ConversationIntelligenceResponse(
        resolved_query="Write a sorting script in Python",
        intents=[IntentType.OUT_OF_DOMAIN],
        entities={},
        retrieval_queries=[],
        requires_clarification=False,
        clarification_question=None,
    )
    with patch.object(
        conversation_intelligence_service, "analyze", return_value=ood_intel
    ), patch("app.orchestration.nodes.retrieve_chunks") as mock_retrieve_ood:
        resp2 = client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            json={"message": "Write a sorting script in Python"},
        )
    assert resp2.status_code == 200
    assert resp2.json()["answerability_status"] == "out_of_domain"
    assert mock_retrieve_ood.call_count == 0

    # Turn 3: Human-support-only request -> escalation recommended without retrieval
    human_intel = ConversationIntelligenceResponse(
        resolved_query="Connect me to a human agent",
        intents=[IntentType.HUMAN_SUPPORT],
        entities={},
        retrieval_queries=[],
        requires_clarification=False,
        clarification_question=None,
    )
    with patch.object(
        conversation_intelligence_service, "analyze", return_value=human_intel
    ), patch("app.orchestration.nodes.retrieve_chunks") as mock_retrieve_human:
        resp3 = client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            json={"message": "Connect me to a human agent"},
        )
    assert resp3.status_code == 200
    assert resp3.json()["escalation_recommended"] is True
    assert mock_retrieve_human.call_count == 0

    # Turn 4: Ambiguous follow-up -> clarification_required without retrieval
    clarify_intel = ConversationIntelligenceResponse(
        resolved_query="Can I return it?",
        intents=[IntentType.REFUND_RETURN],
        entities={},
        retrieval_queries=[],
        requires_clarification=True,
        clarification_question="Which item would you like to return?",
    )
    with patch.object(
        conversation_intelligence_service, "analyze", return_value=clarify_intel
    ) as mock_analyze_4, patch(
        "app.orchestration.nodes.retrieve_chunks"
    ) as mock_retrieve_4:
        resp4 = client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            json={"message": "Can I return it?"},
        )
    assert resp4.status_code == 200
    body4 = resp4.json()
    assert body4["answerability_status"] == "clarification_required"
    assert body4["clarification_question"] == "Which item would you like to return?"
    assert mock_retrieve_4.call_count == 0
    # History contains turns 1..3 (6 messages), not duplicated current message
    assert len(mock_analyze_4.call_args.kwargs["history"]) == 6

    # Turn 5: Multi-intent + human support mixed request -> multi-query retrieval + grounded generation
    multi_intel = ConversationIntelligenceResponse(
        resolved_query="What is the UPI refund timeline, how do I enable MFA, and let me talk to an agent?",
        intents=[IntentType.REFUND_RETURN, IntentType.ACCOUNT_ACCESS, IntentType.HUMAN_SUPPORT],
        entities={"payment_method": "UPI"},
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="UPI refund timeline"),
            RetrievalQueryItem(intent=IntentType.ACCOUNT_ACCESS, query="Enable MFA settings"),
        ],
        requires_clarification=False,
        clarification_question=None,
    )
    ret_refund = RetrievalResponse(
        query="UPI refund timeline",
        strategy="hybrid_rerank",
        results=[_chunk("c1", "UPI refunds take 5 business days.", "refunds.md")],
        execution_time_ms=8.0,
    )
    ret_mfa = RetrievalResponse(
        query="Enable MFA settings",
        strategy="hybrid_rerank",
        results=[_chunk("c2", "Enable MFA in Security Settings.", "security.md")],
        execution_time_ms=9.0,
    )
    gen_out = _mock_structured_gen(
        answer="UPI refunds take 5 business days [S1], and you can enable MFA in Security Settings [S2].",
        citation_ids=["S1", "S2"],
        status=AnswerabilityStatus.ANSWERABLE,
        escalation=False,
    )

    with (
        patch.object(
            conversation_intelligence_service,
            "analyze",
            return_value=multi_intel,
        ),
        patch(
            "app.orchestration.nodes.retrieve_chunks",
            side_effect=[ret_refund, ret_mfa],
        ) as mock_retrieve_multi,
        patch(
            "app.orchestration.nodes.evaluate_retrieved_context",
            return_value=_mock_context_evaluation(
                status="sufficient",
                evidence_chunk_ids=["c1", "c2"],
            ),
        ) as mock_evaluate,
        patch(
            "app.orchestration.nodes.refine_retrieval_queries_with_diagnostics"
        ) as mock_refine,
        patch.object(
            llm_service,
            "generate_structured",
            return_value=gen_out,
        ),
    ):
        resp5 = client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            json={
                "message": (
                    "What is the UPI refund timeline, "
                    "how do I enable MFA, "
                    "and let me talk to an agent?"
                )
            },
        )

    assert resp5.status_code == 200
    body5 = resp5.json()
    assert body5["intents"] == ["refund_return", "account_access", "human_support"]
    assert body5["escalation_recommended"] is True
    assert "human support" in body5["answer"].lower()
    assert len(body5["citations"]) == 2

    session.expire_all()
    history = conversation_service.get_conversation_history(session, UUID(conv_id))
    assert len(history) == 10
    assert history[-1].role == "assistant"
    assert history[-1].metadata_["entities"] == {"payment_method": "UPI"}
    assert history[-1].metadata_["escalation_recommended"] is True


def test_partial_evidence_empty_retrieval_and_budget_overflow(
    db_session,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        settings,
        "MAX_RETRIEVAL_REFINEMENTS",
        0,
    )
    session, created_ids = db_session
    client = TestClient(app)

    create_resp = client.post("/api/v1/conversations", json={"title": "Evidence edge cases"})
    conv_id = create_resp.json()["id"]
    created_ids.append(UUID(conv_id))

    # 1. One intent has evidence, another returns empty -> partially_answerable
    partial_intel = ConversationIntelligenceResponse(
        resolved_query="What is the UPI refund timeline and crypto refund policy?",
        intents=[IntentType.REFUND_RETURN, IntentType.SUBSCRIPTION_BILLING],
        entities={"payment_method": "UPI"},
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="UPI refund timeline"),
            RetrievalQueryItem(intent=IntentType.SUBSCRIPTION_BILLING, query="Crypto billing refund"),
        ],
        requires_clarification=False,
        clarification_question=None,
    )
    ret_hit = RetrievalResponse(
        query="UPI refund timeline",
        strategy="hybrid_rerank",
        results=[_chunk("c1", "UPI refunds take 5 business days.", "refunds.md")],
        execution_time_ms=7.0,
    )
    ret_miss = RetrievalResponse(
        query="Crypto billing refund",
        strategy="hybrid_rerank",
        results=[],
        execution_time_ms=6.0,
    )
    partial_gen = _mock_structured_gen(
        answer="UPI refunds take 5 business days [S1], however our documentation does not cover cryptocurrency billing refunds.",
        citation_ids=["S1"],
        status=AnswerabilityStatus.PARTIALLY_ANSWERABLE,
        unanswered=["Cryptocurrency billing refund policy"],
    )

    with (
        patch.object(
            conversation_intelligence_service,
            "analyze",
            return_value=partial_intel,
        ),
        patch(
            "app.orchestration.nodes.retrieve_chunks",
            side_effect=[ret_hit, ret_miss],
        ) as mock_retrieve_partial,
        patch(
            "app.orchestration.nodes.evaluate_retrieved_context",
            return_value=_mock_context_evaluation(
                status="partially_sufficient",
                missing_information=[
                    "Cryptocurrency billing refund policy"
                ],
                evidence_chunk_ids=["c1"],
            ),
        ),
        patch.object(
            llm_service,
            "generate_structured",
            return_value=partial_gen,
        ),
    ):
        resp_partial = client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            json={
                "message": (
                    "What is the UPI refund timeline "
                    "and crypto refund policy?"
                )
            },
        )
    assert resp_partial.status_code == 200
    assert resp_partial.json()["answerability_status"] == "partially_answerable"
    assert resp_partial.json()["unanswered_aspects"] == ["Cryptocurrency billing refund policy"]

    # 2. All retrieval queries return empty -> insufficient_context without calling generation LLM
    empty_intel = ConversationIntelligenceResponse(
        resolved_query="Do you support Martian shipping?",
        intents=[IntentType.ORDER_SHIPPING],
        entities={},
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.ORDER_SHIPPING, query="Martian shipping"),
        ],
        requires_clarification=False,
        clarification_question=None,
    )
    with patch.object(
        conversation_intelligence_service, "analyze", return_value=empty_intel
    ), patch(
        "app.orchestration.nodes.retrieve_chunks",
        return_value=RetrievalResponse(
            query="Martian shipping",
            strategy="hybrid_rerank",
            results=[],
            execution_time_ms=5.0,
        ),
    ), patch.object(llm_service, "generate_structured") as mock_gen_unused:
        resp_empty = client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            json={"message": "Do you support Martian shipping?"},
        )
    assert resp_empty.status_code == 200
    assert resp_empty.json()["answerability_status"] == "insufficient_context"
    assert mock_gen_unused.call_count == 0

    # 3. Retrieved chunks exceed context budget -> insufficient_context without calling generation LLM
    oversized_chunk = _chunk("c_huge", "Very long policy text. " * 600, "huge.md")
    with patch.object(
        conversation_intelligence_service, "analyze", return_value=empty_intel
    ), patch(
        "app.orchestration.nodes.retrieve_chunks",
        return_value=RetrievalResponse(
            query="Martian shipping",
            strategy="hybrid_rerank",
            results=[oversized_chunk],
            execution_time_ms=5.0,
        ),
    ), patch.object(
        settings, "MAX_CONTEXT_TOKENS", 50
    ), patch.object(llm_service, "generate_structured") as mock_gen_budget:
        resp_budget = client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            json={"message": "Do you support Martian shipping?"},
        )
    assert resp_budget.status_code == 200
    assert resp_budget.json()["answerability_status"] == "insufficient_context"
    assert mock_gen_budget.call_count == 0


def test_intelligence_failure_preserves_customer_message_without_open_transaction(db_session):
    session, created_ids = db_session
    client = TestClient(app)

    create_resp = client.post("/api/v1/conversations", json={"title": "Intelligence failure resilience"})
    conv_id = create_resp.json()["id"]
    created_ids.append(UUID(conv_id))

    tx_states_at_intelligence: list[bool] = []

    def fail_analyze(*args, **kwargs):
        tx_states_at_intelligence.append(session.in_transaction())
        raise LLMProviderUnavailableError("Groq intelligence outage")

    with patch.object(
        conversation_intelligence_service,
        "analyze",
        side_effect=fail_analyze,
    ):
        resp = client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            json={"message": "What is your refund policy?"},
        )

    assert resp.status_code == 503
    assert tx_states_at_intelligence == [False]

    session.expire_all()
    history = conversation_service.get_conversation_history(session, UUID(conv_id))
    assert len(history) == 1
    assert history[0].role == "customer"
    assert history[0].content == "What is your refund policy?"


def test_generation_failure_after_retrieval_preserves_customer_message_and_stateless_rag(db_session):
    session, created_ids = db_session
    client = TestClient(app)

    create_resp = client.post("/api/v1/conversations", json={"title": "Generation failure resilience"})
    conv_id = create_resp.json()["id"]
    created_ids.append(UUID(conv_id))

    intel = ConversationIntelligenceResponse(
        resolved_query="What is your refund policy?",
        intents=[IntentType.REFUND_RETURN],
        entities={},
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="Refund policy"),
        ],
        requires_clarification=False,
        clarification_question=None,
    )
    retrieved = RetrievalResponse(
        query="Refund policy",
        strategy="hybrid_rerank",
        results=[_chunk("c1", "Refunds are allowed within 7 days.", "refunds.md")],
        execution_time_ms=8.0,
    )

    tx_states_at_intelligence: list[bool] = []
    tx_states_at_generation: list[bool] = []

    def ok_analyze(*args, **kwargs):
        tx_states_at_intelligence.append(session.in_transaction())
        return intel

    def fail_generate(*args, **kwargs):
        tx_states_at_generation.append(session.in_transaction())
        raise LLMProviderUnavailableError("Groq generation outage")

    # Generation fails after successful retrieval -> 503, no open tx during LLM calls, customer message persisted
    with (
        patch.object(
            conversation_intelligence_service,
            "analyze",
            side_effect=ok_analyze,
        ),
        patch(
            "app.orchestration.nodes.retrieve_chunks",
            return_value=retrieved,
        ),
        patch(
            "app.orchestration.nodes.evaluate_retrieved_context",
            return_value=_mock_context_evaluation(
                status="sufficient",
                evidence_chunk_ids=["c1"],
            ),
        ),
        patch.object(
            llm_service,
            "generate_structured",
            side_effect=fail_generate,
        ),
    ):
        resp = client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            json={"message": "What is your refund policy?"},
        )

    assert resp.status_code == 503
    assert tx_states_at_intelligence == [False]
    assert tx_states_at_generation == [False]

    session.expire_all()
    history = conversation_service.get_conversation_history(session, UUID(conv_id))
    assert len(history) == 1
    assert history[0].role == "customer"
    assert history[0].content == "What is your refund policy?"

    # Existing stateless /api/v1/rag/query endpoint continues working normally
    stateless_gen = _mock_structured_gen(
        answer="Refunds are allowed within 7 days [S1].",
        citation_ids=["S1"],
        status=AnswerabilityStatus.ANSWERABLE,
    )
    with patch(
        "app.generation.pipeline.retrieve_chunks",
        return_value=retrieved,
    ), patch.object(
        llm_service,
        "generate_structured",
        return_value=stateless_gen,
    ):
        stateless_resp = client.post(
            "/api/v1/rag/query",
            json={"query": "What is your refund policy?"},
        )
    assert stateless_resp.status_code == 200
    assert stateless_resp.json()["answerability_status"] == "answerable"
    assert len(stateless_resp.json()["citations"]) == 1

    # Nonexistent conversation returns 404
    missing_resp = client.post(
        f"/api/v1/conversations/{uuid4()}/messages",
        json={"message": "Hello"},
    )
    assert missing_resp.status_code == 404