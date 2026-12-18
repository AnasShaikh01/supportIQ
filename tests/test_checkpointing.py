from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

from langgraph.checkpoint.memory import InMemorySaver
import pytest
from sqlalchemy.exc import IntegrityError

from app.conversation.pipeline import (
    _THREAD_LOCKS,
    process_conversational_message,
    recover_conversational_turn,
)
from app.conversation.schemas import (
    ConversationIntelligenceResponse,
    ConversationalMessageRequest,
    IntentType,
    RetrievalQueryItem,
)
from app.conversation.service import (
    ConversationNotFoundError,
    ConversationService,
    InvalidParentMessageError,
    MessageNotFoundError,
)
from app.core.config import settings
from app.db.models import Message
from app.generation.exceptions import LLMProviderUnavailableError
from app.generation.schemas import (
    AnswerabilityStatus,
    CitedSource,
    ContextBuildResult,
    RAGGenerationResult,
    ResponseValidationResult,
)
from app.orchestration.checkpoint import PostgresCheckpointManager
from app.orchestration.context_evaluator import ContextEvaluationResult
from app.orchestration.graph import (
    CheckpointAlreadyExistsError,
    CheckpointConfigurationError,
    CheckpointNotFoundError,
    build_supportiq_graph,
    build_thread_id,
    configure_graph_checkpointer,
    invoke_supportiq_graph,
    resume_supportiq_graph,
)
from app.retrieval.schemas import ChunkResult, RetrievalResponse


def _make_chunk(chunk_id: str = "c1") -> ChunkResult:
    return ChunkResult(
        chunk_id=chunk_id,
        document_id=1,
        content="Standard refund window is 30 days from delivery.",
        metadata={"filename": "returns.md", "page_number": 1},
        rerank_score=0.92,
    )


def _make_cited(citation_id: str = "S1", chunk_id: str = "c1") -> CitedSource:
    return CitedSource(
        citation_id=citation_id,
        filename="returns.md",
        document_id=1,
        chunk_id=chunk_id,
        page_number=1,
        heading_path=["Returns"],
    )


def _make_rag_result(query: str) -> RAGGenerationResult:
    cited = [_make_cited()]
    return RAGGenerationResult(
        query=query,
        answer="Refunds are accepted within 30 days [S1].",
        citation_ids=["S1"],
        cited_sources=cited,
        answerability_status=AnswerabilityStatus.ANSWERABLE,
        unanswered_aspects=[],
        clarification_question=None,
        escalation_recommended=False,
        prompt_version="v3.3",
        has_context=True,
        llm_called=True,
        generation_attempts=1,
        validation_result=ResponseValidationResult(is_valid=True, errors=[]),
        citation_map={},
        retrieval_response=RetrievalResponse(
            query=query,
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[],
            execution_time_ms=5.0,
        ),
        context_result=ContextBuildResult(
            formatted_context="[S1] Standard refund window is 30 days.",
            citation_map={},
            original_chunk_count=1,
            included_chunk_count=1,
            removed_duplicate_count=0,
            excluded_due_to_budget_count=0,
            context_token_budget=settings.MAX_CONTEXT_TOKENS,
            estimated_context_tokens=20,
            execution_time_ms=1.0,
        ),
        execution_time_ms=20.0,
    )


class InMemoryConversationStore:
    """Thread-safe in-memory store simulating ConversationService + DB unique constraint."""

    def __init__(self, conversation_id: UUID) -> None:
        self.conversation_id = conversation_id
        self.messages: list[Message] = []
        self._lock = threading.Lock()
        self.fail_next_assistant_save = False

    def get_conversation(self, db, conversation_id: UUID):
        return SimpleNamespace(id=conversation_id) if conversation_id == self.conversation_id else None

    def get_recent_messages(self, db, conversation_id: UUID, **kwargs):
        if conversation_id != self.conversation_id:
            raise ConversationNotFoundError(str(conversation_id))
        with self._lock:
            return list(self.messages[-10:])

    def get_message_by_id(self, db, conversation_id: UUID, message_id: int):
        with self._lock:
            for msg in self.messages:
                if msg.conversation_id == conversation_id and msg.id == message_id:
                    return msg
        return None

    def get_assistant_reply_for_message(self, db, conversation_id: UUID, customer_message_id: int):
        with self._lock:
            for msg in self.messages:
                if (
                    msg.conversation_id == conversation_id
                    and msg.role == "assistant"
                    and msg.reply_to_message_id == customer_message_id
                ):
                    return msg
        return None

    def save_message(
        self,
        db,
        conversation_id: UUID,
        role: str,
        content: str,
        metadata=None,
        reply_to_message_id=None,
    ) -> Message:
        if conversation_id != self.conversation_id:
            raise ConversationNotFoundError(str(conversation_id))
        if reply_to_message_id is not None and role != "assistant":
            raise InvalidParentMessageError("reply_to_message_id is only valid for assistant messages.")
        with self._lock:
            if reply_to_message_id is not None:
                parent = next(
                    (
                        m
                        for m in self.messages
                        if m.conversation_id == conversation_id and m.id == reply_to_message_id
                    ),
                    None,
                )
                if parent is None:
                    raise InvalidParentMessageError(f"Parent message {reply_to_message_id} not found.")
                if parent.role != "customer":
                    raise InvalidParentMessageError(f"Parent message {reply_to_message_id} must be customer.")

            if role == "assistant" and self.fail_next_assistant_save:
                self.fail_next_assistant_save = False
                raise RuntimeError("Simulated DB failure while persisting assistant reply")

            if reply_to_message_id is not None:
                for existing in self.messages:
                    if existing.reply_to_message_id == reply_to_message_id:
                        raise IntegrityError("duplicate reply_to_message_id", None, Exception())

            msg = Message(
                id=len(self.messages) + 1,
                conversation_id=conversation_id,
                reply_to_message_id=reply_to_message_id,
                role=role,
                content=content,
                metadata_=dict(metadata) if metadata else {},
                created_at=datetime.now(timezone.utc),
            )
            self.messages.append(msg)
            return msg

    def save_assistant_message_idempotent(
        self,
        db,
        conversation_id: UUID,
        reply_to_message_id: int,
        content: str,
        metadata=None,
    ) -> Message:
        existing = self.get_assistant_reply_for_message(db, conversation_id, reply_to_message_id)
        if existing is not None:
            return existing
        try:
            return self.save_message(
                db=db,
                conversation_id=conversation_id,
                role="assistant",
                content=content,
                metadata=metadata,
                reply_to_message_id=reply_to_message_id,
            )
        except IntegrityError:
            db.rollback()
            existing = self.get_assistant_reply_for_message(db, conversation_id, reply_to_message_id)
            assert existing is not None
            return existing


def _patch_store(store: InMemoryConversationStore):
    return patch.multiple(
        "app.conversation.pipeline.conversation_service",
        get_conversation=store.get_conversation,
        get_recent_messages=store.get_recent_messages,
        get_message_by_id=store.get_message_by_id,
        get_assistant_reply_for_message=store.get_assistant_reply_for_message,
        save_message=store.save_message,
        save_assistant_message_idempotent=store.save_assistant_message_idempotent,
    )


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.evaluate_retrieved_context")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_normal_checkpointed_execution_persists_linked_messages_and_cleans_locks(
    mock_analyze, mock_retrieve, mock_eval, mock_generate
):
    cid = uuid4()
    store = InMemoryConversationStore(cid)
    saver = InMemorySaver()
    graph = build_supportiq_graph(checkpointer=saver)

    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="What is the refund window?",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund window")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="refund window",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk()],
        execution_time_ms=4.0,
    )
    mock_eval.return_value = ContextEvaluationResult(
        evidence_status="sufficient",
        reason="Covered.",
    )
    mock_generate.return_value = _make_rag_result("What is the refund window?")

    diagnostics: dict = {}
    with _patch_store(store):
        resp = process_conversational_message(
            db=MagicMock(),
            conversation_id=cid,
            request=ConversationalMessageRequest(message="What is the refund window?"),
            diagnostics_out=diagnostics,
            graph=graph,
        )

    assert len(store.messages) == 2
    customer_msg, assistant_msg = store.messages
    assert customer_msg.role == "customer"
    assert customer_msg.reply_to_message_id is None
    assert assistant_msg.role == "assistant"
    assert assistant_msg.reply_to_message_id == customer_msg.id
    assert resp.message_id == assistant_msg.id
    assert diagnostics["thread_id"] == f"{cid}:{customer_msg.id}"
    assert diagnostics["execution_status"] == "completed"
    # Per-thread lock entry is evicted when no waiters remain
    assert f"{cid}:{customer_msg.id}" not in _THREAD_LOCKS


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.evaluate_retrieved_context")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_generation_failure_preserves_checkpoint_and_recovers_without_rerunning_prior_nodes(
    mock_analyze, mock_retrieve, mock_eval, mock_generate
):
    cid = uuid4()
    store = InMemoryConversationStore(cid)
    saver = InMemorySaver()
    graph = build_supportiq_graph(checkpointer=saver)

    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Refund window?",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund window")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="refund window",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk()],
        execution_time_ms=4.0,
    )
    mock_eval.return_value = ContextEvaluationResult(
        evidence_status="sufficient",
        reason="Covered.",
    )
    mock_generate.side_effect = [
        LLMProviderUnavailableError("Temporary Groq outage"),
        _make_rag_result("Refund window?"),
    ]

    first_diag: dict = {}
    with _patch_store(store), pytest.raises(LLMProviderUnavailableError):
        process_conversational_message(
            db=MagicMock(),
            conversation_id=cid,
            request=ConversationalMessageRequest(message="Refund window?"),
            diagnostics_out=first_diag,
            graph=graph,
        )

    assert len(store.messages) == 1
    customer_msg_id = store.messages[0].id
    assert first_diag["execution_status"] == "failed"
    assert mock_analyze.call_count == 1
    assert mock_retrieve.call_count == 1
    assert mock_eval.call_count == 1

    # Simulate application restart by compiling a brand-new graph attached to the same checkpointer
    restarted_graph = build_supportiq_graph(checkpointer=saver)
    recovery_diag: dict = {}

    with _patch_store(store):
        recovered = recover_conversational_turn(
            db=MagicMock(),
            conversation_id=cid,
            customer_message_id=customer_msg_id,
            diagnostics_out=recovery_diag,
            graph=restarted_graph,
        )

    assert mock_analyze.call_count == 1
    assert mock_retrieve.call_count == 1
    assert mock_eval.call_count == 1
    assert mock_generate.call_count == 2

    assert recovered.answer == "Refunds are accepted within 30 days [S1]."
    assert len(store.messages) == 2
    assert store.messages[1].reply_to_message_id == customer_msg_id
    assert recovery_diag["recovery_status"] == "resumed_from_checkpoint"
    assert recovery_diag["execution_status"] == "completed"


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.evaluate_retrieved_context")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_assistant_persistence_failure_reuses_completed_checkpoint_without_llm_call(
    mock_analyze, mock_retrieve, mock_eval, mock_generate
):
    cid = uuid4()
    store = InMemoryConversationStore(cid)
    store.fail_next_assistant_save = True
    saver = InMemorySaver()
    graph = build_supportiq_graph(checkpointer=saver)

    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Refund window?",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund window")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="refund window",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk()],
        execution_time_ms=4.0,
    )
    mock_eval.return_value = ContextEvaluationResult(
        evidence_status="sufficient",
        reason="Covered.",
    )
    mock_generate.return_value = _make_rag_result("Refund window?")

    with _patch_store(store), pytest.raises(RuntimeError, match="Simulated DB failure"):
        process_conversational_message(
            db=MagicMock(),
            conversation_id=cid,
            request=ConversationalMessageRequest(message="Refund window?"),
            graph=graph,
        )

    assert len(store.messages) == 1
    customer_msg_id = store.messages[0].id
    assert mock_generate.call_count == 1

    recovery_diag: dict = {}
    with _patch_store(store):
        recovered = recover_conversational_turn(
            db=MagicMock(),
            conversation_id=cid,
            customer_message_id=customer_msg_id,
            diagnostics_out=recovery_diag,
            graph=graph,
        )

    assert mock_analyze.call_count == 1
    assert mock_retrieve.call_count == 1
    assert mock_eval.call_count == 1
    assert mock_generate.call_count == 1
    assert recovery_diag["recovery_status"] == "reused_completed_checkpoint"
    assert len(store.messages) == 2

    repeat_diag: dict = {}
    with _patch_store(store):
        repeat_resp = recover_conversational_turn(
            db=MagicMock(),
            conversation_id=cid,
            customer_message_id=customer_msg_id,
            diagnostics_out=repeat_diag,
            graph=graph,
        )

    assert repeat_resp.message_id == recovered.message_id
    assert repeat_diag["recovery_status"] == "already_persisted"
    assert len(store.messages) == 2


def test_repeated_fresh_invocation_with_existing_thread_id_is_rejected():
    saver = InMemorySaver()
    graph = build_supportiq_graph(checkpointer=saver)
    cid = str(uuid4())

    with patch(
        "app.orchestration.nodes.conversation_intelligence_service.analyze",
        return_value=ConversationIntelligenceResponse(
            resolved_query="Hello",
            intents=[IntentType.GREETING],
        ),
    ):
        invoke_supportiq_graph(
            conversation_id=cid,
            customer_message="Hello",
            turn_id=12,
            graph=graph,
        )

        with pytest.raises(CheckpointAlreadyExistsError, match="Use recovery instead"):
            invoke_supportiq_graph(
                conversation_id=cid,
                customer_message="Hello",
                turn_id=12,
                graph=graph,
            )


def test_checkpoint_enabled_without_initialized_graph_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "GRAPH_CHECKPOINT_ENABLED", True)
    configure_graph_checkpointer(None)

    with pytest.raises(CheckpointConfigurationError):
        invoke_supportiq_graph(
            conversation_id=str(uuid4()),
            customer_message="Hello",
            turn_id=1,
        )


def test_checkpoint_manager_closes_pool_if_setup_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "GRAPH_CHECKPOINT_ENABLED", True)

    mgr = PostgresCheckpointManager()
    mock_pool = MagicMock()
    mock_pool.closed = False

    with (
        patch(
            "app.orchestration.checkpoint.ConnectionPool",
            return_value=mock_pool,
        ),
        patch(
            "app.orchestration.checkpoint.PostgresSaver"
        ) as mock_saver_cls,
        pytest.raises(RuntimeError, match="setup boom"),
    ):
        mock_saver_cls.return_value.setup.side_effect = RuntimeError(
            "setup boom"
        )

        mgr.startup()

    mock_pool.open.assert_called_once_with(wait=True)
    mock_pool.close.assert_called_once()

    assert mgr.saver is None
    assert mgr._pool is None
    assert not mgr.is_initialized


def test_invalid_parent_message_associations_rejected():
    svc = ConversationService()
    cid = uuid4()
    other_cid = uuid4()
    db = MagicMock()

    with (
        patch.object(svc, "get_conversation", return_value=SimpleNamespace(id=cid)),
        patch.object(svc, "get_message_by_id", return_value=None),
        pytest.raises(InvalidParentMessageError, match="does not exist"),
    ):
        svc.save_message(
            db=db,
            conversation_id=cid,
            role="assistant",
            content="Reply",
            reply_to_message_id=999,
        )

    assistant_parent = Message(
        id=2,
        conversation_id=cid,
        role="assistant",
        content="Prior assistant reply",
        metadata_={},
        created_at=datetime.now(timezone.utc),
    )
    with (
        patch.object(svc, "get_conversation", return_value=SimpleNamespace(id=cid)),
        patch.object(svc, "get_message_by_id", return_value=assistant_parent),
        pytest.raises(InvalidParentMessageError, match="must have role 'customer'"),
    ):
        svc.save_message(
            db=db,
            conversation_id=cid,
            role="assistant",
            content="Reply to assistant",
            reply_to_message_id=2,
        )

    # Also ensure get_message_by_id filters by conversation_id so cross-conversation IDs fail
    with (
        patch.object(svc, "get_conversation", return_value=SimpleNamespace(id=other_cid)),
        patch.object(svc, "get_message_by_id", return_value=None),
        pytest.raises(InvalidParentMessageError),
    ):
        svc.save_message(
            db=db,
            conversation_id=other_cid,
            role="assistant",
            content="Cross-conversation reply",
            reply_to_message_id=1,
        )


def test_invalid_customer_message_or_missing_checkpoint_rejected():
    cid = uuid4()
    store = InMemoryConversationStore(cid)
    saver = InMemorySaver()
    graph = build_supportiq_graph(checkpointer=saver)

    with _patch_store(store), pytest.raises(MessageNotFoundError):
        recover_conversational_turn(
            db=MagicMock(),
            conversation_id=cid,
            customer_message_id=999,
            graph=graph,
        )

    c_msg = store.save_message(MagicMock(), cid, "customer", "Orphaned turn")
    with _patch_store(store), pytest.raises(CheckpointNotFoundError):
        recover_conversational_turn(
            db=MagicMock(),
            conversation_id=cid,
            customer_message_id=c_msg.id,
            graph=graph,
        )


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.evaluate_retrieved_context")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_concurrent_recovery_produces_single_assistant_response(
    mock_analyze, mock_retrieve, mock_eval, mock_generate
):
    cid = uuid4()
    store = InMemoryConversationStore(cid)
    saver = InMemorySaver()
    graph = build_supportiq_graph(checkpointer=saver)

    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Refund window?",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund window")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="refund window",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk()],
        execution_time_ms=4.0,
    )
    mock_eval.return_value = ContextEvaluationResult(
        evidence_status="sufficient",
        reason="Covered.",
    )

    def _slow_or_fail_generate(**kwargs):
        if mock_generate.call_count == 1:
            raise LLMProviderUnavailableError("Transient failure")
        time.sleep(0.05)
        return _make_rag_result("Refund window?")

    mock_generate.side_effect = _slow_or_fail_generate

    # Patch store once outside worker threads to avoid overlapping global mock patches
    with _patch_store(store):
        with pytest.raises(LLMProviderUnavailableError):
            process_conversational_message(
                db=MagicMock(),
                conversation_id=cid,
                request=ConversationalMessageRequest(message="Refund window?"),
                graph=graph,
            )

        customer_msg_id = store.messages[0].id

        def _run_recovery():
            return recover_conversational_turn(
                db=MagicMock(),
                conversation_id=cid,
                customer_message_id=customer_msg_id,
                graph=graph,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_run_recovery)
            f2 = pool.submit(_run_recovery)
            r1 = f1.result()
            r2 = f2.result()

    assert r1.message_id == r2.message_id
    assistant_msgs = [m for m in store.messages if m.role == "assistant"]
    assert len(assistant_msgs) == 1
    assert mock_generate.call_count == 2
    assert build_thread_id(str(cid), customer_msg_id) not in _THREAD_LOCKS


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.evaluate_retrieved_context")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_checkpoint_serialization_restores_pydantic_models_and_enums(
    mock_analyze, mock_retrieve, mock_eval, mock_generate
):
    saver = InMemorySaver()
    graph = build_supportiq_graph(checkpointer=saver)
    cid = str(uuid4())

    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Refund window?",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund window")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="refund window",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk("c_serial_1")],
        execution_time_ms=4.0,
    )
    mock_eval.return_value = ContextEvaluationResult(
        evidence_status="sufficient",
        reason="Covered.",
    )
    mock_generate.return_value = _make_rag_result("Refund window?")

    invoke_supportiq_graph(
        conversation_id=cid,
        customer_message="Refund window?",
        turn_id=7,
        db=MagicMock(),
        graph=graph,
    )

    snap = graph.get_state({"configurable": {"thread_id": build_thread_id(cid, 7)}})
    values = snap.values

    assert isinstance(values["intents"][0], IntentType)
    assert isinstance(values["answerability_status"], AnswerabilityStatus)
    assert isinstance(values["rewritten_queries"][0], RetrievalQueryItem)
    assert values["rewritten_queries"][0].query == "refund window"
    assert isinstance(values["retrieved_chunks"][0], ChunkResult)
    assert values["retrieved_chunks"][0].chunk_id == "c_serial_1"
    assert isinstance(values["citations"][0], CitedSource)
    assert values["citations"][0].citation_id == "S1"


def test_checkpointing_disabled_retains_stateless_workflow(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "GRAPH_CHECKPOINT_ENABLED", False)
    saver = InMemorySaver()
    configure_graph_checkpointer(saver)
    try:
        with patch(
            "app.orchestration.nodes.conversation_intelligence_service.analyze",
            return_value=ConversationIntelligenceResponse(
                resolved_query="Hi",
                intents=[IntentType.GREETING],
            ),
        ):
            state = invoke_supportiq_graph(
                conversation_id=str(uuid4()),
                customer_message="Hi",
                turn_id=1,
            )
        assert state["answerability_status"] == AnswerabilityStatus.ANSWERABLE
    finally:
        configure_graph_checkpointer(None)


@pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_CHECKPOINT_TESTS") != "1",
    reason="Set RUN_POSTGRES_CHECKPOINT_TESTS=1 to run live PostgreSQL/Supabase checkpoint recovery test.",
)
@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.evaluate_retrieved_context")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
def test_live_postgres_checkpoint_recovery_across_connection_reopen(
    mock_analyze, mock_retrieve, mock_eval, mock_generate, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings, "GRAPH_CHECKPOINT_ENABLED", True)
    cid = str(uuid4())
    turn_id = int(time.time() * 1000) % 1_000_000_000

    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Live PG checkpoint test",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund window")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="refund window",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk("pg_chunk_1")],
        execution_time_ms=4.0,
    )
    mock_eval.return_value = ContextEvaluationResult(
        evidence_status="sufficient",
        reason="Covered.",
    )
    mock_generate.side_effect = [
        LLMProviderUnavailableError("Simulated failure before generation"),
        _make_rag_result("Live PG checkpoint test"),
    ]

    mgr1 = PostgresCheckpointManager()
    saver1 = mgr1.startup()
    assert saver1 is not None
    try:
        graph1 = build_supportiq_graph(checkpointer=saver1)
        with pytest.raises(LLMProviderUnavailableError):
            invoke_supportiq_graph(
                conversation_id=cid,
                customer_message="Live PG checkpoint test",
                turn_id=turn_id,
                db=MagicMock(),
                graph=graph1,
            )
    finally:
        mgr1.shutdown()

    # Reopen brand-new PostgreSQL connection + graph instance (simulates full process restart)
    mgr2 = PostgresCheckpointManager()
    saver2 = mgr2.startup()
    assert saver2 is not None
    try:
        graph2 = build_supportiq_graph(checkpointer=saver2)
        resumed = resume_supportiq_graph(
            conversation_id=cid,
            customer_message_id=turn_id,
            db=MagicMock(),
            graph=graph2,
        )
        assert mock_analyze.call_count == 1
        assert mock_retrieve.call_count == 1
        assert mock_eval.call_count == 1
        assert mock_generate.call_count == 2
        assert resumed["final_response"]["answer"] == "Refunds are accepted within 30 days [S1]."
    finally:
        mgr2.shutdown()