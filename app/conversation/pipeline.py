import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from uuid import UUID
from sqlalchemy.orm import Session
from app.conversation.intelligence import conversation_intelligence_service
from app.conversation.prompts import format_conversation_history
from app.conversation.schemas import (
    ConversationIntelligenceResponse,
    ConversationalMessageRequest,
    ConversationalMessageResponse,
    IntentType,
    NON_RETRIEVAL_INTENTS,
    RetrievalQueryItem,
)
from app.conversation.service import conversation_service
from app.core.config import settings
from app.db.models import Message
from app.generation.context_builder import build_context
from app.generation.pipeline import INSUFFICIENT_CONTEXT_RESPONSE, generate_from_retrieval
from app.generation.schemas import AnswerabilityStatus, CitedSource
from app.retrieval.retriever import retrieve_chunks
from app.retrieval.schemas import ChunkResult, RetrievalQuery, RetrievalResponse

logger = logging.getLogger(__name__)

_GREETING_RESPONSE = (
    "Hello! How can I help you today with our products, orders, billing, or account support?"
)
_CONTEXT_ONLY_RESPONSE = (
    "Got it, thanks for sharing those details. How can I help you with this today?"
)
_OUT_OF_DOMAIN_RESPONSE = (
    "I'm sorry, I can only assist with customer support questions related to our products, "
    "orders, subscriptions, billing, and account services."
)
_UNKNOWN_INTENT_CLARIFICATION = (
    "Could you please clarify what you need help with regarding your account, order, or subscription?"
)
_HUMAN_SUPPORT_ONLY_RESPONSE = (
    "I understand you would like to speak with a human support agent. "
    "I recommend reaching out to our human support team so they can assist you directly."
)
_HUMAN_SUPPORT_NOTE = (
    "Additionally, since you requested human assistance, I recommend connecting with our human support team for direct help."
)


def _execute_multi_query_retrieval(
    db: Session,
    retrieval_queries: Sequence[RetrievalQueryItem],
    resolved_query: str,
    metadata_filters: Optional[Dict[str, Any]],
    timings_out: Dict[str, float],
) -> Tuple[RetrievalResponse, List[str]]:
    """
    Run existing retrieval per distinct query (max 3), merge results round-robin
    so each intent receives top-ranked coverage, and deduplicate by chunk_id.
    """
    bounded_queries = list(retrieval_queries[:3])
    per_query_results: List[List[ChunkResult]] = []
    queries_without_evidence: List[str] = []
    total_retrieval_ms = 0.0

    for item in bounded_queries:
        req = RetrievalQuery(
            query=item.query,
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            top_k=settings.FINAL_TOP_K,
            metadata_filters=metadata_filters,
        )
        q_timings: Dict[str, float] = {}
        resp = retrieve_chunks(db=db, request=req, timings_out=q_timings)
        total_retrieval_ms += resp.execution_time_ms
        per_query_results.append(resp.results)
        if not resp.results:
            queries_without_evidence.append(f"{item.intent.value}: {item.query}")

    merged_chunks: List[ChunkResult] = []
    seen_chunk_ids: set[str] = set()
    max_len = max((len(r) for r in per_query_results), default=0)

    for rank_idx in range(max_len):
        for query_chunks in per_query_results:
            if rank_idx >= len(query_chunks):
                continue
            chunk = query_chunks[rank_idx]
            if chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk.chunk_id)
            merged_chunks.append(chunk)

    rounded_ms = round(total_retrieval_ms, 2)
    timings_out["retrieval_total_ms"] = rounded_ms

    combined_response = RetrievalResponse(
        query=resolved_query,
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=merged_chunks,
        execution_time_ms=rounded_ms,
    )
    return combined_response, queries_without_evidence


def _collect_uncovered_requests(
    intelligence: ConversationIntelligenceResponse,
    queries_without_evidence: Sequence[str],
) -> List[str]:
    covered_intents = {item.intent for item in intelligence.retrieval_queries[:3]}
    uncovered: List[str] = []

    for intent in intelligence.intents:
        if intent in NON_RETRIEVAL_INTENTS:
            continue
        if intent not in covered_intents:
            uncovered.append(
                f"Potentially uncovered request for intent '{intent.value}' (shared or capacity-limited retrieval)"
            )

    uncovered.extend(queries_without_evidence)
    return uncovered


def _persist_assistant_turn(
    db: Session,
    conversation_id: UUID,
    answer: str,
    intelligence: ConversationIntelligenceResponse,
    answerability_status: AnswerabilityStatus,
    citations: Sequence[CitedSource],
    unanswered_aspects: Sequence[str],
    clarification_question: Optional[str],
    escalation_recommended: bool,
    execution_time_ms: float,
) -> int:
    metadata: Dict[str, Any] = {
        "intents": [intent.value for intent in intelligence.intents],
        "entities": intelligence.entities,
        "resolved_query": intelligence.resolved_query,
        "answerability_status": answerability_status.value,
        "citations": [c.model_dump(mode="json") for c in citations],
        "unanswered_aspects": list(unanswered_aspects),
        "clarification_question": clarification_question,
        "escalation_recommended": escalation_recommended,
        "execution_time_ms": execution_time_ms,
    }
    assistant_msg = conversation_service.save_message(
        db=db,
        conversation_id=conversation_id,
        role="assistant",
        content=answer,
        metadata=metadata,
    )
    return assistant_msg.id


def process_conversational_message(
    db: Session,
    conversation_id: UUID,
    request: ConversationalMessageRequest,
    timings_out: Optional[Dict[str, float]] = None,
    diagnostics_out: Optional[Dict[str, Any]] = None,
) -> ConversationalMessageResponse:
    """
    End-to-end conversational RAG orchestration:
    1. Validate conversation & load bounded recent history before saving current turn
    2. Persist customer message and commit/close transaction before external LLM calls
    3. Analyze turn with single-call conversation intelligence
    4. Route direct conversational intents or execute multi-query retrieval + grounded generation
    5. Persist assistant message with JSON-safe metadata and return response
    """
    pipeline_start = time.perf_counter()
    timings: Dict[str, float] = timings_out if timings_out is not None else {}

    # 1. Validate conversation & snapshot bounded history as detached plain Message objects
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

    if diagnostics_out is not None:
        diagnostics_out["history_snapshot_count"] = len(history_snapshot)
        diagnostics_out["supplied_citation_map"] = {}
        diagnostics_out["supplied_chunk_contents"] = {}
        diagnostics_out["estimated_context_tokens"] = 0
        diagnostics_out["context_token_budget"] = settings.MAX_CONTEXT_TOKENS
        diagnostics_out["generation_invoked"] = False

    # 2. Persist customer message and close active DB transaction before external LLM calls
    conversation_service.save_message(
        db=db,
        conversation_id=conversation_id,
        role="customer",
        content=request.message,
    )
    db.commit()

    # 3. Single-call Conversation Intelligence (no open DB transaction)
    intelligence = conversation_intelligence_service.analyze(
        query=request.message,
        history=history_snapshot,
        timings_out=timings,
    )

    intents = intelligence.intents
    has_human_support = IntentType.HUMAN_SUPPORT in intents
    actionable_intents = [i for i in intents if i not in NON_RETRIEVAL_INTENTS]

    # 4A. Direct conversational routes (no retrieval / second LLM call required)
    if intelligence.requires_clarification:
        clarification_q = intelligence.clarification_question or _UNKNOWN_INTENT_CLARIFICATION
        total_ms = round((time.perf_counter() - pipeline_start) * 1000, 2)
        timings["conversation_total_ms"] = total_ms
        msg_id = _persist_assistant_turn(
            db=db,
            conversation_id=conversation_id,
            answer=clarification_q,
            intelligence=intelligence,
            answerability_status=AnswerabilityStatus.CLARIFICATION_REQUIRED,
            citations=[],
            unanswered_aspects=[],
            clarification_question=clarification_q,
            escalation_recommended=has_human_support,
            execution_time_ms=total_ms,
        )
        return ConversationalMessageResponse(
            conversation_id=conversation_id,
            message_id=msg_id,
            answer=clarification_q,
            intents=intents,
            answerability_status=AnswerabilityStatus.CLARIFICATION_REQUIRED,
            citations=[],
            unanswered_aspects=[],
            clarification_question=clarification_q,
            escalation_recommended=has_human_support,
            execution_time_ms=total_ms,
        )

    if not actionable_intents:
        non_retrieval_set = set(intents)
        if non_retrieval_set == {IntentType.GREETING}:
            answer = _GREETING_RESPONSE
            status_val = AnswerabilityStatus.ANSWERABLE
            clarification_q = None
            escalate = False
        elif non_retrieval_set <= {IntentType.CONTEXT_ONLY, IntentType.GREETING}:
            answer = _CONTEXT_ONLY_RESPONSE
            status_val = AnswerabilityStatus.ANSWERABLE
            clarification_q = None
            escalate = False
        elif non_retrieval_set <= {IntentType.OUT_OF_DOMAIN, IntentType.GREETING}:
            answer = _OUT_OF_DOMAIN_RESPONSE
            status_val = AnswerabilityStatus.OUT_OF_DOMAIN
            clarification_q = None
            escalate = False
        elif IntentType.HUMAN_SUPPORT in non_retrieval_set:
            answer = _HUMAN_SUPPORT_ONLY_RESPONSE
            status_val = AnswerabilityStatus.INSUFFICIENT_CONTEXT
            clarification_q = None
            escalate = True
        else:
            answer = _UNKNOWN_INTENT_CLARIFICATION
            status_val = AnswerabilityStatus.CLARIFICATION_REQUIRED
            clarification_q = _UNKNOWN_INTENT_CLARIFICATION
            escalate = False

        total_ms = round((time.perf_counter() - pipeline_start) * 1000, 2)
        timings["conversation_total_ms"] = total_ms
        msg_id = _persist_assistant_turn(
            db=db,
            conversation_id=conversation_id,
            answer=answer,
            intelligence=intelligence,
            answerability_status=status_val,
            citations=[],
            unanswered_aspects=[],
            clarification_question=clarification_q,
            escalation_recommended=escalate,
            execution_time_ms=total_ms,
        )
        return ConversationalMessageResponse(
            conversation_id=conversation_id,
            message_id=msg_id,
            answer=answer,
            intents=intents,
            answerability_status=status_val,
            citations=[],
            unanswered_aspects=[],
            clarification_question=clarification_q,
            escalation_recommended=escalate,
            execution_time_ms=total_ms,
        )

    # 4B. Multi-query retrieval, then close DB read transaction before generation LLM call
    combined_retrieval, queries_without_evidence = _execute_multi_query_retrieval(
        db=db,
        retrieval_queries=intelligence.retrieval_queries,
        resolved_query=intelligence.resolved_query,
        metadata_filters=request.metadata_filters,
        timings_out=timings,
    )
    db.commit()

    uncovered_requests = _collect_uncovered_requests(
        intelligence=intelligence,
        queries_without_evidence=queries_without_evidence,
    )

    if diagnostics_out is not None:
        chunk_text_lookup = {c.chunk_id: c.content for c in combined_retrieval.results}
        built_preview = build_context(
            retrieval_response=combined_retrieval,
            query=request.message,
            history_text=history_text,
            resolved_query=intelligence.resolved_query,
            detected_intents=[intent.value for intent in intents],
            uncovered_requests=uncovered_requests,
        )
        diagnostics_out["generation_invoked"] = True
        diagnostics_out["supplied_citation_map"] = {
            cid: entry.chunk_id for cid, entry in built_preview.citation_map.items()
        }
        diagnostics_out["supplied_chunk_contents"] = {
            entry.chunk_id: chunk_text_lookup.get(entry.chunk_id, "")
            for entry in built_preview.citation_map.values()
        }
        diagnostics_out["estimated_context_tokens"] = built_preview.estimated_context_tokens
        diagnostics_out["context_token_budget"] = built_preview.context_token_budget

    rag_result = generate_from_retrieval(
        query=request.message,
        retrieval_response=combined_retrieval,
        timings_out=timings,
        history_text=history_text,
        resolved_query=intelligence.resolved_query,
        detected_intents=[intent.value for intent in intents],
        uncovered_requests=uncovered_requests,
        rag_start_time=pipeline_start,
    )

    final_answer = rag_result.answer
    final_escalation = rag_result.escalation_recommended or has_human_support
    if has_human_support and "human support" not in final_answer.lower():
        final_answer = f"{final_answer}\n\n{_HUMAN_SUPPORT_NOTE}"

    final_status = rag_result.answerability_status

    if not final_answer.strip():
        final_answer = INSUFFICIENT_CONTEXT_RESPONSE

    total_ms = round((time.perf_counter() - pipeline_start) * 1000, 2)
    timings["conversation_total_ms"] = total_ms

    msg_id = _persist_assistant_turn(
        db=db,
        conversation_id=conversation_id,
        answer=final_answer,
        intelligence=intelligence,
        answerability_status=final_status,
        citations=rag_result.cited_sources,
        unanswered_aspects=rag_result.unanswered_aspects,
        clarification_question=rag_result.clarification_question,
        escalation_recommended=final_escalation,
        execution_time_ms=total_ms,
    )

    logger.info(
        "Conversational turn completed (conversation_id=%s, message_id=%d, intents=%s, status=%s, escalation=%s, citations=%d, total_ms=%.2f)",
        conversation_id,
        msg_id,
        [i.value for i in intents],
        final_status.value,
        final_escalation,
        len(rag_result.cited_sources),
        total_ms,
    )

    return ConversationalMessageResponse(
        conversation_id=conversation_id,
        message_id=msg_id,
        answer=final_answer,
        intents=intents,
        answerability_status=final_status,
        citations=rag_result.cited_sources,
        unanswered_aspects=rag_result.unanswered_aspects,
        clarification_question=rag_result.clarification_question,
        escalation_recommended=final_escalation,
        execution_time_ms=total_ms,
    )