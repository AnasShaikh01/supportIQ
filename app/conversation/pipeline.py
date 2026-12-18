from contextlib import contextmanager
import logging
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence
from uuid import UUID

from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.orm import Session

from app.conversation.prompts import format_conversation_history
from app.conversation.schemas import (
    ConversationalMessageRequest,
    ConversationalMessageResponse,
    IntentType,
)
from app.conversation.service import (
    ConversationNotFoundError,
    MessageNotFoundError,
    conversation_service,
)
from app.core.config import settings
from app.db.models import Message
from app.generation.schemas import AnswerabilityStatus, CitedSource
from app.orchestration.graph import (
    build_thread_id,
    invoke_supportiq_graph,
    resume_supportiq_graph,
)
from app.orchestration.nodes import _execute_multi_query_retrieval  # noqa: F401
from app.orchestration.state import HistoryTurn, SupportIQGraphState

logger = logging.getLogger(__name__)


class _RefCountedThreadLock:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.waiters = 0


_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: Dict[str, _RefCountedThreadLock] = {}


@contextmanager
def _acquire_thread_lock(thread_id: str) -> Iterator[None]:
    """
    Acquire a per-thread lock shared across initial execution and recovery,
    and evict the entry once no threads are holding or waiting on it.
    """
    with _THREAD_LOCKS_GUARD:
        entry = _THREAD_LOCKS.get(thread_id)
        if entry is None:
            entry = _RefCountedThreadLock()
            _THREAD_LOCKS[thread_id] = entry
        entry.waiters += 1

    entry.lock.acquire()
    try:
        yield
    finally:
        entry.lock.release()
        with _THREAD_LOCKS_GUARD:
            entry.waiters -= 1
            if entry.waiters == 0 and _THREAD_LOCKS.get(thread_id) is entry:
                del _THREAD_LOCKS[thread_id]


def _serialize_history_turns(messages: Sequence[Message]) -> List[HistoryTurn]:
    turns: List[HistoryTurn] = []
    for msg in messages:
        role = "assistant" if msg.role == "assistant" else "customer"
        turns.append(
            HistoryTurn(
                role=role,
                content=msg.content,
                metadata=dict(msg.metadata_) if msg.metadata_ else {},
                created_at=msg.created_at.isoformat() if msg.created_at else None,
            )
        )
    return turns


def _build_response_from_persisted_assistant(
    conversation_id: UUID,
    assistant_msg: Message,
    execution_time_ms: float = 0.01,
) -> ConversationalMessageResponse:
    meta = dict(assistant_msg.metadata_) if assistant_msg.metadata_ else {}
    raw_intents = meta.get("intents") or []
    intents = [IntentType(i) for i in raw_intents if i in {it.value for it in IntentType}]

    raw_status = meta.get("answerability_status", AnswerabilityStatus.ANSWERABLE.value)
    try:
        answerability_status = AnswerabilityStatus(raw_status)
    except ValueError:
        answerability_status = AnswerabilityStatus.ANSWERABLE

    citations = [CitedSource.model_validate(c) for c in (meta.get("citations") or [])]
    raw_exec_ms = meta.get("execution_time_ms")
    effective_ms = float(raw_exec_ms) if raw_exec_ms is not None else float(execution_time_ms)
    if effective_ms <= 0.0:
        effective_ms = 0.01

    return ConversationalMessageResponse(
        conversation_id=conversation_id,
        message_id=assistant_msg.id,
        answer=assistant_msg.content,
        intents=intents,
        answerability_status=answerability_status,
        citations=citations,
        unanswered_aspects=list(meta.get("unanswered_aspects") or []),
        clarification_question=meta.get("clarification_question"),
        escalation_recommended=bool(meta.get("escalation_recommended", False)),
        execution_time_ms=effective_ms,
    )


def _build_orchestration_diagnostics_from_state(
    final_state: SupportIQGraphState,
    existing_llm_usage: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    retrieval_diag = dict(final_state.get("retrieval_diagnostics") or {})
    generation_diag = dict(final_state.get("generation_diagnostics") or {})
    state_llm_usage = final_state.get("llm_usage")
    llm_usage = (
        dict(state_llm_usage)
        if isinstance(state_llm_usage, dict) and state_llm_usage
        else dict(existing_llm_usage or {})
    )

    return {
        "execution_trace": list(final_state.get("execution_trace") or []),
        "node_timings_ms": dict(final_state.get("node_timings_ms") or {}),
        "retrieval_diagnostics": retrieval_diag,
        "generation_diagnostics": generation_diag,
        "evidence_status_history": list(retrieval_diag.get("evidence_status_history") or []),
        "evidence_assessments": list(retrieval_diag.get("evidence_assessments") or []),
        "retrieval_refinement_count": int(final_state.get("retrieval_refinement_count", 0)),
        "retrieval_attempts": int(final_state.get("retrieval_attempts", 0)),
        "generation_attempts": int(final_state.get("generation_attempts", 0)),
        "llm_generation_attempts": int(final_state.get("llm_generation_attempts", 0)),
        "validation_passed": bool(final_state.get("validation_passed", False)),
        "validation_errors": list(final_state.get("validation_errors") or []),
        "resolution_status": final_state.get("resolution_status", "pending"),
        "escalation_reason": final_state.get("escalation_reason"),
        "intents": [
            i.value if hasattr(i, "value") else str(i)
            for i in (final_state.get("intents") or [])
        ],
        "entities": dict(final_state.get("entities") or {}),
        "resolved_query": final_state.get("resolved_query"),
        "previous_queries": list(final_state.get("previous_queries") or []),
        "evidence_status": final_state.get("evidence_status"),
        "missing_information": list(final_state.get("missing_information") or []),
        "answerability_status": (
            final_state["answerability_status"].value
            if hasattr(final_state.get("answerability_status"), "value")
            else final_state.get("answerability_status")
        ),
        "escalation_recommended": bool(final_state.get("escalation_recommended", False)),
        "clarification_question": final_state.get("clarification_question"),
        "llm_usage": llm_usage,
    }


def _finalize_and_persist_graph_output(
    *,
    db: Session,
    conversation_id: UUID,
    customer_message_id: int,
    fallback_query: str,
    final_state: SupportIQGraphState,
    pipeline_start: float,
    timings: Dict[str, float],
    diagnostics_out: Optional[Dict[str, Any]] = None,
) -> ConversationalMessageResponse:
    graph_output = final_state.get("final_response")
    if not isinstance(graph_output, dict):
        raise RuntimeError("LangGraph workflow terminated without producing a final_response.")

    total_ms = max(round((time.perf_counter() - pipeline_start) * 1000, 2), 0.01)
    timings["conversation_total_ms"] = total_ms

    validated_response = ConversationalMessageResponse.model_validate(
        {
            "conversation_id": conversation_id,
            "message_id": 0,
            "answer": graph_output["answer"],
            "intents": [IntentType(i) for i in graph_output.get("intents", [])],
            "answerability_status": AnswerabilityStatus(graph_output["answerability_status"]),
            "citations": [CitedSource.model_validate(c) for c in graph_output.get("citations", [])],
            "unanswered_aspects": graph_output.get("unanswered_aspects", []),
            "clarification_question": graph_output.get("clarification_question"),
            "escalation_recommended": graph_output.get("escalation_recommended", False),
            "execution_time_ms": total_ms,
        }
    )

    entities = dict(graph_output.get("entities") or {})
    resolved_query = graph_output.get("resolved_query") or fallback_query
    metadata: Dict[str, Any] = {
        "reply_to_message_id": customer_message_id,
        "intents": [intent.value for intent in validated_response.intents],
        "entities": entities,
        "resolved_query": resolved_query,
        "answerability_status": validated_response.answerability_status.value,
        "citations": [c.model_dump(mode="json") for c in validated_response.citations],
        "unanswered_aspects": list(validated_response.unanswered_aspects),
        "clarification_question": validated_response.clarification_question,
        "escalation_recommended": validated_response.escalation_recommended,
        "resolution_status": graph_output.get("resolution_status", "pending"),
        "execution_time_ms": validated_response.execution_time_ms,
    }

    assistant_msg = conversation_service.save_assistant_message_idempotent(
        db=db,
        conversation_id=conversation_id,
        reply_to_message_id=customer_message_id,
        content=validated_response.answer,
        metadata=metadata,
    )

    # Always construct the returned response from the persisted assistant message
    # so concurrent or pre-existing persisted outputs stay consistent.
    persisted_response = _build_response_from_persisted_assistant(
        conversation_id=conversation_id,
        assistant_msg=assistant_msg,
        execution_time_ms=total_ms,
    )

    if diagnostics_out is not None:
        orchestration = _build_orchestration_diagnostics_from_state(
            final_state=final_state,
            existing_llm_usage=diagnostics_out.get("llm_usage"),
        )
        diagnostics_out["orchestration"] = orchestration
        diagnostics_out["llm_usage"] = dict(orchestration["llm_usage"])
        diagnostics_out["execution_status"] = "completed"
        diagnostics_out["resolution_status"] = graph_output.get("resolution_status", "pending")
        diagnostics_out["assistant_message_id"] = assistant_msg.id

    return persisted_response


def _record_failure_diagnostics(
    diagnostics_out: Optional[Dict[str, Any]],
    exc: BaseException,
) -> None:
    if diagnostics_out is None:
        return
    diagnostics_out["execution_status"] = "failed"
    diagnostics_out["error_type"] = type(exc).__name__
    failed_node = getattr(exc, "__langgraph_node__", None)
    if isinstance(failed_node, str) and failed_node:
        diagnostics_out["failed_node"] = failed_node


def _fmt_ms(value: Optional[float]) -> str:
    if value is None:
        return "Not applicable"
    return f"{round(float(value))} ms"


def _fmt_tokens(value: Any) -> str:
    if value is None:
        return "Unavailable"
    return str(value)


def _log_orchestration_diagnostics(
    *,
    status: str,
    conversation_id: UUID,
    customer_message_id: Optional[Any] = None,
    assistant_message_id: Optional[Any] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
    timings: Optional[Dict[str, float]] = None,
    total_execution_ms: Optional[float] = None,
    failed_stage: Optional[str] = None,
    error_type: Optional[str] = None,
) -> None:
    """Emit a concise, structured LangGraph execution summary to the terminal."""
    if not getattr(settings, "ORCHESTRATION_DEBUG_LOGGING", False):
        return

    try:
        diag = diagnostics or {}
        orch = diag.get("orchestration") or {}
        retrieval_diag = orch.get("retrieval_diagnostics") or {}
        gen_diag = orch.get("generation_diagnostics") or {}
        node_timings = orch.get("node_timings_ms") or {}
        llm_usage = orch.get("llm_usage") or diag.get("llm_usage") or {}
        t = timings or {}

        thread_id = diag.get("thread_id") or "Unavailable"
        checkpoint_label = (
            "Enabled" if getattr(settings, "GRAPH_CHECKPOINT_ENABLED", False) else "Disabled"
        )

        execution_trace = orch.get("execution_trace") or []
        executed_nodes = [
            entry["node"] if isinstance(entry, dict) else str(entry)
            for entry in execution_trace
        ]

        intents = orch.get("intents") or []
        entities = orch.get("entities") or {}
        entities_str = (
            ", ".join(f"{k}={v}" for k, v in entities.items()) if entities else "None"
        )
        resolved_query = orch.get("resolved_query") or "Unavailable"

        retrieval_executed = (
            "retrieval" in executed_nodes or int(orch.get("retrieval_attempts", 0)) > 0
        )
        eval_executed = "context_evaluation" in executed_nodes
        gen_executed = (
            "generation" in executed_nodes or bool(diag.get("generation_invoked"))
        )

        lines: List[str] = [
            "",
            "========== SUPPORTIQ WORKFLOW ==========",
            "",
            f"Execution Status : {status}",
            f"Conversation ID  : {conversation_id}",
            f"Thread ID        : {thread_id}",
            f"Checkpointing    : {checkpoint_label}",
        ]

        if status == "Failed":
            lines.extend([
                f"Failed Stage     : {failed_stage or diag.get('failed_node') or 'Unknown'}",
                f"Error Type       : {error_type or diag.get('error_type') or 'Unknown'}",
                f"Customer Saved   : {customer_message_id is not None}",
                f"Assistant Saved  : {assistant_message_id is not None}",
                "",
                "========================================",
            ])
            logger.warning("\n".join(lines))
            return

        # [INTELLIGENCE]
        lines.extend([
            "",
            "[INTELLIGENCE]",
            f"Intents          : {', '.join(str(i) for i in intents) if intents else 'None'}",
            f"Entities         : {entities_str}",
            f"Resolved Query   : {resolved_query}",
        ])

        # [GRAPH EXECUTION]
        lines.extend(["", "[GRAPH EXECUTION]"])
        if executed_nodes:
            lines.extend(executed_nodes)
        else:
            lines.append("Unavailable")

        # [RETRIEVAL]
        lines.extend(["", "[RETRIEVAL]"])
        if retrieval_executed:
            initial_queries = (
                retrieval_diag.get("initial_queries")
                or orch.get("previous_queries")
                or []
            )
            chunk_contents = diag.get("supplied_chunk_contents") or {}
            chunk_count = retrieval_diag.get("retrieved_chunk_count", len(chunk_contents))
            lines.append(
                f"Initial Queries  : {', '.join(str(q) for q in initial_queries) if initial_queries else 'None'}"
            )
            lines.append(f"Retrieved Chunks : {chunk_count}")
        else:
            lines.append("Executed         : No")
            lines.append("Status           : Not applicable")

        # [CONTEXT EVALUATION]
        lines.extend(["", "[CONTEXT EVALUATION]"])
        if eval_executed:
            status_history = orch.get("evidence_status_history") or []
            final_status = orch.get("evidence_status") or "Unavailable"
            missing_info = orch.get("missing_information") or []
            if len(status_history) > 1 and status_history[0] != status_history[-1]:
                lines.append(f"Initial Status   : {status_history[0]}")
                lines.append(f"Final Status     : {status_history[-1]}")
            else:
                lines.append(f"Evidence Status  : {final_status}")
            lines.append(
                f"Missing Info     : {', '.join(str(m) for m in missing_info) if missing_info else 'None'}"
            )
        else:
            lines.append("Status           : Not applicable")

        # [REFINEMENT]
        refinement_count = int(orch.get("retrieval_refinement_count") or 0)
        refined_queries = retrieval_diag.get("refined_queries") or []
        new_chunk_ids = retrieval_diag.get("new_chunk_ids") or []
        lines.extend([
            "",
            "[REFINEMENT]",
            f"Executed         : {'Yes' if refinement_count > 0 else 'No'}",
            (
                f"Refinement Count : {refinement_count} rounds"
                if refinement_count == 0
                else f"Refinement Count : {refinement_count}"
            ),
        ])
        if refinement_count > 0:
            lines.append(
                f"Refined Queries  : {', '.join(str(q) for q in refined_queries) if refined_queries else 'None'}"
            )
            if new_chunk_ids:
                lines.append(
                    f"New Chunk IDs    : {', '.join(str(c) for c in new_chunk_ids)}"
                )

        # [GENERATION]
        lines.extend(["", "[GENERATION]"])
        if gen_executed:
            attempts = orch.get("llm_generation_attempts", "Unavailable")
            validation_performed = gen_diag.get("validation_performed")
            citation_valid = (
                "Not applicable"
                if validation_performed is False
                else str(orch.get("validation_passed", "Unavailable"))
            )
            lines.append(f"Attempts         : {attempts}")
            lines.append(f"Citation Valid   : {citation_valid}")
        else:
            lines.append("Executed         : No")
            lines.append("Citation Valid   : Not applicable")

        # [RESOLUTION]
        lines.extend([
            "",
            "[RESOLUTION]",
            f"Answerability    : {orch.get('answerability_status', 'Unavailable')}",
            f"Resolution       : {orch.get('resolution_status', diag.get('resolution_status', 'Unavailable'))}",
            f"Escalation       : {orch.get('escalation_recommended', False)}",
        ])
        if orch.get("clarification_question"):
            lines.append(f"Clarification    : {orch['clarification_question']}")

        # [PERSISTENCE]
        lines.extend([
            "",
            "[PERSISTENCE]",
            f"Customer Saved   : {customer_message_id is not None} (id={customer_message_id})",
            f"Assistant Saved  : {assistant_message_id is not None} (id={assistant_message_id})",
        ])

        # [PERFORMANCE]
        lines.extend([
            "",
            "[PERFORMANCE]",
            f"Intelligence     : {_fmt_ms(t.get('intelligence_llm_ms') or node_timings.get('intelligence'))}",
            f"Retrieval        : {_fmt_ms(t.get('retrieval_total_ms') or node_timings.get('retrieval'))}",
            f"Context Eval     : {_fmt_ms(t.get('context_evaluation_ms') or node_timings.get('context_evaluation'))}",
            f"Generation       : {_fmt_ms(t.get('llm_generation_ms') or node_timings.get('generation'))}",
            f"Total Execution  : {_fmt_ms(total_execution_ms or t.get('conversation_total_ms'))}",
        ])

        # [LLM USAGE]
        lines.extend([
            "",
            "[LLM USAGE]",
            f"Logical Calls    : {llm_usage.get('logical_calls', 'Unavailable')}",
            f"Input Tokens     : {_fmt_tokens(llm_usage.get('input_tokens'))}",
            f"Output Tokens    : {_fmt_tokens(llm_usage.get('output_tokens'))}",
            f"Total Tokens     : {_fmt_tokens(llm_usage.get('total_tokens'))}",
            "",
            "========================================",
        ])

        logger.info("\n".join(lines))
    except Exception:
        logger.warning(
            "Failed to emit orchestration debug diagnostics (conversation_id=%s)",
            conversation_id,
            exc_info=True,
        )


def process_conversational_message(
    db: Session,
    conversation_id: UUID,
    request: ConversationalMessageRequest,
    timings_out: Optional[Dict[str, float]] = None,
    diagnostics_out: Optional[Dict[str, Any]] = None,
    graph: Optional[CompiledStateGraph] = None,
) -> ConversationalMessageResponse:
    pipeline_start = time.perf_counter()
    debug_enabled = bool(getattr(settings, "ORCHESTRATION_DEBUG_LOGGING", False))
    timings: Dict[str, float] = timings_out if timings_out is not None else {}
    active_diagnostics: Optional[Dict[str, Any]] = (
        diagnostics_out if diagnostics_out is not None else ({} if debug_enabled else None)
    )

    # Validate conversation existence and snapshot bounded history before saving current turn.
    recent_orm_messages = conversation_service.get_recent_messages(
        db=db,
        conversation_id=conversation_id,
    )
    history_snapshot: List[Message] = [
        Message(
            role=msg.role,
            content=msg.content,
            metadata_=dict(msg.metadata_) if msg.metadata_ else {},
            created_at=msg.created_at,
        )
        for msg in recent_orm_messages
    ]
    history_text = format_conversation_history(history_snapshot) if history_snapshot else None
    serialized_history = _serialize_history_turns(history_snapshot)

    if active_diagnostics is not None:
        for stale_key in ("error_type", "failed_node", "recovery_latency_ms", "assistant_message_id"):
            active_diagnostics.pop(stale_key, None)
        active_diagnostics["history_snapshot_count"] = len(history_snapshot)
        active_diagnostics["supplied_citation_map"] = {}
        active_diagnostics["supplied_chunk_contents"] = {}
        active_diagnostics["estimated_context_tokens"] = 0
        active_diagnostics["context_token_budget"] = settings.MAX_CONTEXT_TOKENS
        active_diagnostics["generation_invoked"] = False
        active_diagnostics["llm_usage"] = {}
        active_diagnostics["orchestration"] = {}
        active_diagnostics["execution_status"] = "running"
        active_diagnostics["recovery_status"] = "fresh_execution"

    # Persist customer message and commit before external LLM execution.
    customer_msg = conversation_service.save_message(
        db=db,
        conversation_id=conversation_id,
        role="customer",
        content=request.message,
    )

    thread_id = build_thread_id(str(conversation_id), customer_msg.id)
    if active_diagnostics is not None:
        active_diagnostics["customer_message_id"] = customer_msg.id
        active_diagnostics["thread_id"] = thread_id
        active_diagnostics.setdefault("llm_usage", {})

    with _acquire_thread_lock(thread_id):
        try:
            final_state = invoke_supportiq_graph(
                conversation_id=str(conversation_id),
                customer_message=request.message,
                db=db,
                turn_id=customer_msg.id,
                metadata_filters=request.metadata_filters,
                conversation_history=serialized_history,
                formatted_history=history_text,
                timings_out=timings,
                diagnostics_out=active_diagnostics,
                pipeline_start_time=pipeline_start,
                graph=graph,
            )

            response = _finalize_and_persist_graph_output(
                db=db,
                conversation_id=conversation_id,
                customer_message_id=customer_msg.id,
                fallback_query=request.message,
                final_state=final_state,
                pipeline_start=pipeline_start,
                timings=timings,
                diagnostics_out=active_diagnostics,
            )
        except Exception as exc:
            db.rollback()
            _record_failure_diagnostics(active_diagnostics, exc)
            _log_orchestration_diagnostics(
                status="Failed",
                conversation_id=conversation_id,
                customer_message_id=customer_msg.id,
                assistant_message_id=None,
                diagnostics=active_diagnostics,
                timings=timings,
                failed_stage=getattr(exc, "__langgraph_node__", None),
                error_type=type(exc).__name__,
            )
            raise

    _log_orchestration_diagnostics(
        status="Completed",
        conversation_id=conversation_id,
        customer_message_id=customer_msg.id,
        assistant_message_id=response.message_id,
        diagnostics=active_diagnostics,
        timings=timings,
        total_execution_ms=response.execution_time_ms,
    )

    logger.info(
        "Conversational turn completed (conversation_id=%s, customer_msg_id=%d, assistant_msg_id=%d, intents=%s, status=%s, escalation=%s, citations=%d, total_ms=%.2f)",
        conversation_id,
        customer_msg.id,
        response.message_id,
        [i.value for i in response.intents],
        response.answerability_status.value,
        response.escalation_recommended,
        len(response.citations),
        response.execution_time_ms,
    )

    return response


def recover_conversational_turn(
    db: Session,
    conversation_id: UUID,
    customer_message_id: int,
    timings_out: Optional[Dict[str, float]] = None,
    diagnostics_out: Optional[Dict[str, Any]] = None,
    graph: Optional[CompiledStateGraph] = None,
) -> ConversationalMessageResponse:
    """
    Internal recovery workflow for an interrupted customer turn.
    Validates message ownership, prevents concurrent same-thread execution/recovery
    within the process, checks for an already-persisted assistant reply, and resumes
    the checkpointed graph only when necessary.
    """
    recovery_start = time.perf_counter()
    timings: Dict[str, float] = timings_out if timings_out is not None else {}

    if conversation_service.get_conversation(db, conversation_id) is None:
        raise ConversationNotFoundError(f"Conversation {conversation_id} not found.")

    customer_msg = conversation_service.get_message_by_id(
        db=db,
        conversation_id=conversation_id,
        message_id=customer_message_id,
    )
    if customer_msg is None or customer_msg.role != "customer":
        raise MessageNotFoundError(
            f"Customer message {customer_message_id} not found in conversation {conversation_id}."
        )

    thread_id = build_thread_id(str(conversation_id), customer_message_id)
    if diagnostics_out is not None:
        existing_thread_id = diagnostics_out.get("thread_id")
        if existing_thread_id is not None and existing_thread_id != thread_id:
            diagnostics_out.clear()

        diagnostics_out.pop("error_type", None)
        diagnostics_out.pop("failed_node", None)
        diagnostics_out.pop("recovery_latency_ms", None)
        diagnostics_out["thread_id"] = thread_id
        diagnostics_out["customer_message_id"] = customer_message_id
        diagnostics_out["execution_status"] = "recovering"
        diagnostics_out.setdefault("llm_usage", {})
        diagnostics_out.setdefault("orchestration", {})

    with _acquire_thread_lock(thread_id):
        # Fast path: assistant reply already persisted in PostgreSQL
        existing_assistant = conversation_service.get_assistant_reply_for_message(
            db=db,
            conversation_id=conversation_id,
            customer_message_id=customer_message_id,
        )
        if existing_assistant is not None:
            recovery_ms = round((time.perf_counter() - recovery_start) * 1000, 2)
            timings["recovery_total_ms"] = recovery_ms
            if diagnostics_out is not None:
                diagnostics_out["execution_status"] = "completed"
                diagnostics_out["recovery_status"] = "already_persisted"
                diagnostics_out["recovery_latency_ms"] = recovery_ms
                diagnostics_out["assistant_message_id"] = existing_assistant.id
                diagnostics_out["historical_diagnostics_available"] = False
                diagnostics_out["orchestration"] = {}
                diagnostics_out["llm_usage"] = {}

            logger.info(
                "Turn recovery skipped graph resume; assistant reply already persisted (thread_id=%s, assistant_msg_id=%d, latency=%.2f ms)",
                thread_id,
                existing_assistant.id,
                recovery_ms,
            )
            return _build_response_from_persisted_assistant(
                conversation_id=conversation_id,
                assistant_msg=existing_assistant,
                execution_time_ms=recovery_ms,
            )

        try:
            resumed_state = resume_supportiq_graph(
                conversation_id=str(conversation_id),
                customer_message_id=customer_message_id,
                db=db,
                timings_out=timings,
                diagnostics_out=diagnostics_out,
                pipeline_start_time=recovery_start,
                graph=graph,
            )

            response = _finalize_and_persist_graph_output(
                db=db,
                conversation_id=conversation_id,
                customer_message_id=customer_message_id,
                fallback_query=customer_msg.content,
                final_state=resumed_state,
                pipeline_start=recovery_start,
                timings=timings,
                diagnostics_out=diagnostics_out,
            )
        except Exception as exc:
            db.rollback()
            recovery_ms = round((time.perf_counter() - recovery_start) * 1000, 2)
            timings["recovery_total_ms"] = recovery_ms
            if diagnostics_out is not None:
                diagnostics_out["recovery_latency_ms"] = recovery_ms
            _record_failure_diagnostics(diagnostics_out, exc)
            raise

        recovery_ms = round((time.perf_counter() - recovery_start) * 1000, 2)
        timings["recovery_total_ms"] = recovery_ms
        if diagnostics_out is not None:
            diagnostics_out["recovery_latency_ms"] = recovery_ms

        logger.info(
            "Turn recovery completed (thread_id=%s, assistant_msg_id=%d, recovery_status=%s, latency=%.2f ms)",
            thread_id,
            response.message_id,
            (diagnostics_out or {}).get("recovery_status", "recovered"),
            recovery_ms,
        )
        return response