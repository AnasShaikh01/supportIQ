from datetime import datetime
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langgraph.runtime import Runtime
from sqlalchemy.orm import Session

from app.conversation.intelligence import conversation_intelligence_service
from app.conversation.schemas import (
    IntentType,
    NON_RETRIEVAL_INTENTS,
    RetrievalQueryItem,
)
from app.core.config import settings
from app.db.models import Message
from app.generation.pipeline import INSUFFICIENT_CONTEXT_RESPONSE, generate_from_retrieval
from app.generation.schemas import AnswerabilityStatus
from app.orchestration.context import SupportIQRuntimeContext
from app.orchestration.context_evaluator import evaluate_retrieved_context
from app.orchestration.query_refiner import refine_retrieval_queries_with_diagnostics
from app.orchestration.state import (
    HistoryTurn,
    NodeExecutionStatus,
    NodeTraceEntry,
    ResolutionStatus,
    SupportIQGraphState,
)
from app.retrieval.retriever import retrieve_chunks
from app.retrieval.schemas import ChunkResult, RetrievalQuery, RetrievalResponse

GREETING_RESPONSE = (
    "Hello! How can I help you today with our products, orders, billing, or account support?"
)
CONTEXT_ONLY_RESPONSE = (
    "Got it, thanks for sharing those details. How can I help you with this today?"
)
OUT_OF_DOMAIN_RESPONSE = (
    "I'm sorry, I can only assist with customer support questions related to our products, "
    "orders, subscriptions, billing, and account services."
)
UNKNOWN_INTENT_CLARIFICATION = (
    "Could you please clarify what you need help with regarding your account, order, or subscription?"
)
HUMAN_SUPPORT_ONLY_RESPONSE = (
    "I understand you would like to speak with a human support agent. "
    "I recommend reaching out to our human support team so they can assist you directly."
)
HUMAN_SUPPORT_NOTE = (
    "Additionally, since you requested human assistance, I recommend connecting with our human support team for direct help."
)


def _get_db_session(runtime: Runtime[SupportIQRuntimeContext]) -> Session:
    if runtime.context is None or runtime.context.db is None:
        raise RuntimeError("Database session 'db' is required in SupportIQRuntimeContext.")
    return runtime.context.db


def _get_external_timings(runtime: Runtime[SupportIQRuntimeContext]) -> Dict[str, float]:
    if runtime.context is not None and isinstance(runtime.context.timings_out, dict):
        return runtime.context.timings_out
    return {}


def _get_external_diagnostics(
    runtime: Runtime[SupportIQRuntimeContext],
) -> Optional[Dict[str, Any]]:
    if runtime.context is not None and isinstance(runtime.context.diagnostics_out, dict):
        return runtime.context.diagnostics_out
    return None


def _record_node_telemetry(
    state: SupportIQGraphState,
    node_name: str,
    start_time: float,
    status: NodeExecutionStatus = "ok",
    detail: Optional[str] = None,
) -> Dict[str, Any]:
    if not settings.ORCHESTRATION_DIAGNOSTICS_ENABLED:
        return {}

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 3)
    updated_timings = dict(state.get("node_timings_ms") or {})
    updated_timings[node_name] = round(updated_timings.get(node_name, 0.0) + elapsed_ms, 3)

    trace_entry: NodeTraceEntry = {
        "node": node_name,
        "status": status,
        "duration_ms": elapsed_ms,
        "detail": detail,
    }
    return {
        "node_timings_ms": updated_timings,
        "execution_trace": [trace_entry],
    }


def _merge_stage_llm_usage(
    state: SupportIQGraphState,
    diagnostics_out: Optional[Dict[str, Any]],
    stage: str,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    total_tokens: Optional[int] = None,
    logical_calls: int = 1,
    structured_invocation_attempts: Optional[int] = None,
) -> Dict[str, Any]:
    usage_bucket = {
        k: dict(v) for k, v in (state.get("llm_usage") or {}).items()
    }
    stage_entry = usage_bucket.setdefault(
        stage,
        {
            "logical_calls": 0,
            "structured_invocation_attempts": None,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "missing_usage_calls": 0,
            "usage_complete": True,
        },
    )
    stage_entry["logical_calls"] += logical_calls
    if structured_invocation_attempts is not None:
        stage_entry["structured_invocation_attempts"] = (
            stage_entry["structured_invocation_attempts"] or 0
        ) + structured_invocation_attempts

    call_has_complete_usage = (
        input_tokens is not None
        and output_tokens is not None
        and total_tokens is not None
    )
    if not call_has_complete_usage:
        stage_entry["missing_usage_calls"] += logical_calls
        stage_entry["usage_complete"] = False

    for key, val in (
        ("input_tokens", input_tokens),
        ("output_tokens", output_tokens),
        ("total_tokens", total_tokens),
    ):
        if val is not None:
            stage_entry[key] = (stage_entry[key] or 0) + val

    if diagnostics_out is not None:
        diagnostics_out["llm_usage"] = {k: dict(v) for k, v in usage_bucket.items()}
    return usage_bucket


def _reconstruct_history_messages(history: Sequence[HistoryTurn]) -> List[Message]:
    messages: List[Message] = []
    for turn in history:
        created_at = None
        raw_created = turn.get("created_at")
        if isinstance(raw_created, str) and raw_created:
            try:
                created_at = datetime.fromisoformat(raw_created)
            except ValueError:
                created_at = None
        messages.append(
            Message(
                role=turn["role"],
                content=turn["content"],
                metadata_=dict(turn.get("metadata") or {}),
                created_at=created_at,
            )
        )
    return messages


def _execute_multi_query_retrieval(
    db: Session,
    retrieval_queries: Sequence[RetrievalQueryItem],
    resolved_query: str,
    metadata_filters: Optional[Dict[str, Any]],
    timings_out: Dict[str, float],
) -> Tuple[RetrievalResponse, List[str]]:
    bounded_queries = list(retrieval_queries[:3])
    per_query_results: List[List[ChunkResult]] = []
    queries_without_evidence: List[str] = []
    pass_retrieval_ms = 0.0

    for item in bounded_queries:
        req = RetrievalQuery(
            query=item.query,
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            top_k=settings.FINAL_TOP_K,
            metadata_filters=metadata_filters,
        )
        q_timings: Dict[str, float] = {}
        resp = retrieve_chunks(db=db, request=req, timings_out=q_timings)
        pass_retrieval_ms += resp.execution_time_ms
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

    rounded_pass_ms = round(pass_retrieval_ms, 2)
    timings_out["retrieval_total_ms"] = round(
        timings_out.get("retrieval_total_ms", 0.0) + rounded_pass_ms, 2
    )

    combined_response = RetrievalResponse(
        query=resolved_query,
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=merged_chunks,
        execution_time_ms=rounded_pass_ms,
    )
    return combined_response, queries_without_evidence


def _interleave_deduplicated_chunks(
    existing_chunks: Sequence[ChunkResult],
    new_chunks: Sequence[ChunkResult],
) -> List[ChunkResult]:
    if not existing_chunks:
        lists_to_merge: List[Sequence[ChunkResult]] = [new_chunks]
    elif not new_chunks:
        lists_to_merge = [existing_chunks]
    else:
        lists_to_merge = [existing_chunks, new_chunks]

    merged: List[ChunkResult] = []
    seen_ids: set[str] = set()
    max_len = max((len(lst) for lst in lists_to_merge), default=0)

    for idx in range(max_len):
        for chunk_list in lists_to_merge:
            if idx >= len(chunk_list):
                continue
            chunk = chunk_list[idx]
            if chunk.chunk_id in seen_ids:
                continue
            seen_ids.add(chunk.chunk_id)
            merged.append(chunk)

    return merged


def _build_preliminary_coverage_hints(
    intents: Sequence[IntentType],
    executed_queries: Sequence[RetrievalQueryItem],
) -> List[str]:
    queried_intents = {item.intent for item in executed_queries}
    hints: List[str] = []
    for intent in intents:
        if intent in NON_RETRIEVAL_INTENTS:
            continue
        if intent not in queried_intents:
            hints.append(
                f"Potentially uncovered request for intent '{intent.value}' (shared or capacity-limited retrieval)"
            )
    return hints


def _build_direct_response_payload(
    state: SupportIQGraphState,
) -> Tuple[str, AnswerabilityStatus, Optional[str], bool, Optional[str], ResolutionStatus]:
    intents = state.get("intents") or []
    has_human_support = IntentType.HUMAN_SUPPORT in intents

    if state.get("requires_clarification", False):
      clarification_q = state.get("clarification_question") or UNKNOWN_INTENT_CLARIFICATION
      answer = clarification_q
      if has_human_support and HUMAN_SUPPORT_NOTE not in answer:
          answer = f"{answer}\n\n{HUMAN_SUPPORT_NOTE}"
      return (
          answer,
          AnswerabilityStatus.CLARIFICATION_REQUIRED,
          clarification_q,
          has_human_support,
          "Customer requested human support alongside ambiguous request" if has_human_support else None,
          "clarification_needed",
      )

    non_retrieval_set = set(intents)
    if not non_retrieval_set:
        return (
            UNKNOWN_INTENT_CLARIFICATION,
            AnswerabilityStatus.CLARIFICATION_REQUIRED,
            UNKNOWN_INTENT_CLARIFICATION,
            False,
            None,
            "clarification_needed",
        )
    if non_retrieval_set == {IntentType.GREETING}:
        return (
            GREETING_RESPONSE,
            AnswerabilityStatus.ANSWERABLE,
            None,
            False,
            None,
            "not_applicable",
        )
    if non_retrieval_set <= {IntentType.CONTEXT_ONLY, IntentType.GREETING}:
        return (
            CONTEXT_ONLY_RESPONSE,
            AnswerabilityStatus.ANSWERABLE,
            None,
            False,
            None,
            "not_applicable",
        )
    if non_retrieval_set <= {IntentType.OUT_OF_DOMAIN, IntentType.GREETING}:
        return (
            OUT_OF_DOMAIN_RESPONSE,
            AnswerabilityStatus.OUT_OF_DOMAIN,
            None,
            False,
            None,
            "out_of_domain",
        )
    if IntentType.HUMAN_SUPPORT in non_retrieval_set:
        return (
            HUMAN_SUPPORT_ONLY_RESPONSE,
            AnswerabilityStatus.INSUFFICIENT_CONTEXT,
            None,
            True,
            "Customer explicitly requested human support",
            "escalation_required",
        )

    return (
        UNKNOWN_INTENT_CLARIFICATION,
        AnswerabilityStatus.CLARIFICATION_REQUIRED,
        UNKNOWN_INTENT_CLARIFICATION,
        False,
        None,
        "clarification_needed",
    )


def intelligence_node(
    state: SupportIQGraphState,
    runtime: Runtime[SupportIQRuntimeContext],
) -> Dict[str, Any]:
    start = time.perf_counter()
    timings = _get_external_timings(runtime)
    diagnostics_out = _get_external_diagnostics(runtime)
    history_messages = _reconstruct_history_messages(state.get("conversation_history") or [])

    intelligence = conversation_intelligence_service.analyze(
        query=state["customer_message"],
        history=history_messages,
        timings_out=timings,
    )

    updated_usage = _merge_stage_llm_usage(
        state=state,
        diagnostics_out=diagnostics_out,
        stage="conversation_intelligence",
        input_tokens=getattr(intelligence, "input_tokens", None),
        output_tokens=getattr(intelligence, "output_tokens", None),
        total_tokens=getattr(intelligence, "total_tokens", None),
        logical_calls=1,
        structured_invocation_attempts=getattr(intelligence, "structured_invocation_attempts", None),
    )

    detail = (
        f"intents={[i.value for i in intelligence.intents]}, "
        f"queries={len(intelligence.retrieval_queries)}, "
        f"clarification={intelligence.requires_clarification}"
    )
    telemetry = _record_node_telemetry(state, "intelligence", start, detail=detail)

    return {
        "resolved_query": intelligence.resolved_query,
        "intents": intelligence.intents,
        "entities": intelligence.entities,
        "rewritten_queries": intelligence.retrieval_queries,
        "requires_clarification": intelligence.requires_clarification,
        "clarification_question": intelligence.clarification_question,
        "llm_usage": updated_usage,
        **telemetry,
    }


def direct_response_node(
    state: SupportIQGraphState,
    runtime: Runtime[SupportIQRuntimeContext],
) -> Dict[str, Any]:
    start = time.perf_counter()
    (
        answer,
        answerability_status,
        clarification_q,
        escalate,
        escalation_reason,
        resolution_status,
    ) = _build_direct_response_payload(state)

    telemetry = _record_node_telemetry(
        state,
        "direct_response",
        start,
        detail=f"status={answerability_status.value}, resolution={resolution_status}",
    )
    return {
        "answer": answer,
        "citation_ids": [],
        "citations": [],
        "answerability_status": answerability_status,
        "unanswered_aspects": [],
        "clarification_question": clarification_q,
        "escalation_recommended": escalate,
        "escalation_reason": escalation_reason,
        "validation_passed": False,
        "validation_errors": [],
        "resolution_status": resolution_status,
        **telemetry,
    }


def retrieval_node(
    state: SupportIQGraphState,
    runtime: Runtime[SupportIQRuntimeContext],
) -> Dict[str, Any]:
    start = time.perf_counter()
    db = _get_db_session(runtime)
    timings = _get_external_timings(runtime)

    is_refined_pass = state.get("retrieval_refinement_count", 0) > 0 and bool(
        state.get("refinement_queries")
    )
    target_queries = (
        list(state.get("refinement_queries") or [])
        if is_refined_pass
        else list(state.get("rewritten_queries") or [])
    )

    combined_retrieval, queries_without_evidence = _execute_multi_query_retrieval(
        db=db,
        retrieval_queries=target_queries,
        resolved_query=state["resolved_query"],
        metadata_filters=state.get("metadata_filters"),
        timings_out=timings,
    )
    db.commit()

    prior_chunks = list(state.get("retrieved_chunks") or []) if is_refined_pass else []
    merged_chunks = _interleave_deduplicated_chunks(prior_chunks, combined_retrieval.results)

    pass_chunk_ids = [c.chunk_id for c in combined_retrieval.results]
    prior_chunk_ids = {c.chunk_id for c in prior_chunks}
    final_chunk_ids = [c.chunk_id for c in merged_chunks]

    all_executed_items = (
        [*list(state.get("rewritten_queries") or [])[:3], *target_queries[:3]]
        if is_refined_pass
        else target_queries[:3]
    )
    preliminary_hints = _build_preliminary_coverage_hints(
        intents=state.get("intents") or [],
        executed_queries=all_executed_items,
    )

    attempt = state.get("retrieval_attempts", 0) + 1
    executed_query_strings = [q.query for q in target_queries[:3]]
    prior_diagnostics = dict(state.get("retrieval_diagnostics") or {})
    accumulated_ms = round(
        float(prior_diagnostics.get("execution_time_ms", 0.0)) + combined_retrieval.execution_time_ms,
        2,
    )

    initial_chunk_ids = (
        list(prior_diagnostics.get("initial_retrieved_chunk_ids") or [])
        if is_refined_pass
        else pass_chunk_ids
    )
    refined_chunk_ids = (
        pass_chunk_ids
        if is_refined_pass
        else list(prior_diagnostics.get("refined_retrieved_chunk_ids") or [])
    )
    new_chunk_ids = (
        [cid for cid in pass_chunk_ids if cid not in prior_chunk_ids]
        if is_refined_pass
        else list(prior_diagnostics.get("new_chunk_ids") or [])
    )
    total_executed_queries = int(prior_diagnostics.get("total_executed_queries", 0)) + len(
        executed_query_strings
    )

    merged_diagnostics: Dict[str, Any] = {
        **prior_diagnostics,
        "strategy": combined_retrieval.strategy,
        "pass_type": "refined" if is_refined_pass else "initial",
        "attempt": attempt,
        "initial_queries": (
            prior_diagnostics.get("initial_queries", [])
            if is_refined_pass
            else executed_query_strings
        ),
        "refined_queries": (
            executed_query_strings
            if is_refined_pass
            else prior_diagnostics.get("refined_queries", [])
        ),
        "query_count": len(executed_query_strings),
        "total_executed_queries": total_executed_queries,
        "pass_chunk_count": len(combined_retrieval.results),
        "retrieved_chunk_count": len(merged_chunks),
        "initial_retrieved_chunk_ids": initial_chunk_ids,
        "refined_retrieved_chunk_ids": refined_chunk_ids,
        "final_retrieved_chunk_ids": final_chunk_ids,
        "new_chunk_ids": new_chunk_ids,
        "queries_without_evidence_count": len(queries_without_evidence),
        "execution_time_ms": accumulated_ms,
    }

    telemetry = _record_node_telemetry(
        state,
        "retrieval",
        start,
        detail=(
            f"attempt={attempt}, pass={merged_diagnostics['pass_type']}, "
            f"queries={len(executed_query_strings)}, merged_chunks={len(merged_chunks)}"
        ),
    )
    return {
        "active_queries": target_queries[:3],
        "retrieved_chunks": merged_chunks,
        "queries_without_evidence": queries_without_evidence,
        "uncovered_requests": preliminary_hints,
        "retrieval_attempts": attempt,
        "previous_queries": executed_query_strings,
        "retrieval_diagnostics": merged_diagnostics,
        **telemetry,
    }


def context_evaluation_node(
    state: SupportIQGraphState,
    runtime: Runtime[SupportIQRuntimeContext],
) -> Dict[str, Any]:
    start = time.perf_counter()
    timings = _get_external_timings(runtime)
    diagnostics_out = _get_external_diagnostics(runtime)
    retrieved_chunks = state.get("retrieved_chunks") or []

    eval_result = evaluate_retrieved_context(
        customer_message=state["customer_message"],
        resolved_query=state["resolved_query"],
        intents=state.get("intents") or [],
        entities=state.get("entities") or {},
        retrieved_chunks=retrieved_chunks,
        active_queries=state.get("active_queries") or [],
        queries_without_evidence=state.get("queries_without_evidence") or [],
        uncovered_requests=state.get("uncovered_requests") or [],
        history_text=state.get("formatted_history"),
        timings_out=timings,
    )

    updated_usage = state.get("llm_usage") or {}
    if eval_result.llm_called:
        updated_usage = _merge_stage_llm_usage(
            state=state,
            diagnostics_out=diagnostics_out,
            stage="context_evaluation",
            input_tokens=eval_result.input_tokens,
            output_tokens=eval_result.output_tokens,
            total_tokens=eval_result.total_tokens,
            logical_calls=1,
            structured_invocation_attempts=eval_result.structured_invocation_attempts,
        )

    prior_diagnostics = dict(state.get("retrieval_diagnostics") or {})
    status_history = list(prior_diagnostics.get("evidence_status_history") or [])
    status_history.append(eval_result.evidence_status)

    assessments = list(prior_diagnostics.get("evidence_assessments") or [])
    assessments.append(
        {
            "evidence_status": eval_result.evidence_status,
            "reason": eval_result.reason,
            "missing_information": list(eval_result.missing_information),
            "llm_called": bool(eval_result.llm_called),
            "retrieved_chunk_ids": [c.chunk_id for c in retrieved_chunks],
            "evidence_chunk_ids": list(eval_result.evidence_chunk_ids),
        }
    )

    eval_llm_calls = int(prior_diagnostics.get("context_evaluation_llm_calls", 0)) + (
        1 if eval_result.llm_called else 0
    )

    prior_diagnostics["evidence_status_history"] = status_history
    prior_diagnostics["evidence_assessments"] = assessments
    prior_diagnostics["last_evidence_status"] = eval_result.evidence_status
    prior_diagnostics["last_evidence_reason"] = eval_result.reason
    prior_diagnostics["context_evaluation_llm_calls"] = eval_llm_calls

    if eval_result.evidence_status == "sufficient":
        reassessed_uncovered: List[str] = []
    elif eval_result.missing_information:
        reassessed_uncovered = list(eval_result.missing_information)
    else:
        reassessed_uncovered = list(state.get("uncovered_requests") or [])

    telemetry = _record_node_telemetry(
        state,
        "context_evaluation",
        start,
        detail=(
            f"status={eval_result.evidence_status}, "
            f"missing={len(eval_result.missing_information)}, "
            f"llm_called={eval_result.llm_called}, "
            f"clarification={eval_result.requires_customer_clarification}"
        ),
    )

    updates: Dict[str, Any] = {
        "evidence_status": eval_result.evidence_status,
        "evidence_assessment_reason": eval_result.reason,
        "missing_information": eval_result.missing_information,
        "uncovered_requests": reassessed_uncovered,
        "retrieval_diagnostics": prior_diagnostics,
        "llm_usage": updated_usage,
        **telemetry,
    }

    if eval_result.requires_customer_clarification and eval_result.clarification_question:
        updates["requires_clarification"] = True
        updates["clarification_question"] = eval_result.clarification_question

    return updates


def query_refinement_node(
    state: SupportIQGraphState,
    runtime: Runtime[SupportIQRuntimeContext],
) -> Dict[str, Any]:
    start = time.perf_counter()
    timings = _get_external_timings(runtime)
    diagnostics_out = _get_external_diagnostics(runtime)

    current_count = state.get("retrieval_refinement_count", 0)
    if current_count >= settings.MAX_RETRIEVAL_REFINEMENTS:
        telemetry = _record_node_telemetry(
            state,
            "query_refinement",
            start,
            status="skipped",
            detail="Refinement budget exhausted",
        )
        return {
            "refinement_queries": [],
            **telemetry,
        }

    refinement_result = refine_retrieval_queries_with_diagnostics(
        resolved_query=state["resolved_query"],
        intents=state.get("intents") or [],
        entities=state.get("entities") or {},
        missing_information=state.get("missing_information") or [],
        previous_queries=state.get("previous_queries") or [],
        timings_out=timings,
    )
    refined = refinement_result.queries

    updated_usage = state.get("llm_usage") or {}
    if refinement_result.llm_called:
        updated_usage = _merge_stage_llm_usage(
            state=state,
            diagnostics_out=diagnostics_out,
            stage="query_refinement",
            input_tokens=refinement_result.input_tokens,
            output_tokens=refinement_result.output_tokens,
            total_tokens=refinement_result.total_tokens,
            logical_calls=1,
            structured_invocation_attempts=refinement_result.structured_invocation_attempts,
        )

    next_count = current_count + 1
    prior_diagnostics = dict(state.get("retrieval_diagnostics") or {})
    prior_diagnostics["refinement_count"] = next_count
    prior_diagnostics["refinement_reason"] = state.get("evidence_assessment_reason")
    prior_diagnostics["generated_refinement_queries"] = [q.query for q in refined]
    prior_diagnostics["query_refinement_llm_calls"] = (
        int(prior_diagnostics.get("query_refinement_llm_calls", 0))
        + (1 if refinement_result.llm_called else 0)
    )

    telemetry = _record_node_telemetry(
        state,
        "query_refinement",
        start,
        detail=f"refinement={next_count}/{settings.MAX_RETRIEVAL_REFINEMENTS}, valid_queries={len(refined)}",
    )

    updates: Dict[str, Any] = {
        "refinement_queries": refined,
        "retrieval_refinement_count": next_count,
        "retrieval_diagnostics": prior_diagnostics,
        "llm_usage": updated_usage,
        **telemetry,
    }
    if refined:
        updates["active_queries"] = refined

    return updates


def generation_node(
    state: SupportIQGraphState,
    runtime: Runtime[SupportIQRuntimeContext],
) -> Dict[str, Any]:
    start = time.perf_counter()
    timings = _get_external_timings(runtime)
    diagnostics_out = _get_external_diagnostics(runtime)
    rag_start_time = (
        runtime.context.pipeline_start_time if runtime.context is not None else None
    )

    if diagnostics_out is not None:
        diagnostics_out["generation_invoked"] = True

    retrieved_chunks = state.get("retrieved_chunks") or []
    retrieval_diag = state.get("retrieval_diagnostics") or {}
    retrieval_response = RetrievalResponse(
        query=state["resolved_query"],
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=retrieved_chunks,
        execution_time_ms=float(retrieval_diag.get("execution_time_ms", 0.0)),
    )

    combined_uncovered: List[str] = []
    seen_uncovered: set[str] = set()
    for item in [*(state.get("uncovered_requests") or []), *(state.get("missing_information") or [])]:
        norm = item.strip().lower()
        if norm and norm not in seen_uncovered:
            seen_uncovered.add(norm)
            combined_uncovered.append(item.strip())

    intents = state.get("intents") or []
    rag_result = generate_from_retrieval(
        query=state["customer_message"],
        retrieval_response=retrieval_response,
        timings_out=timings,
        history_text=state.get("formatted_history"),
        resolved_query=state["resolved_query"],
        detected_intents=[intent.value for intent in intents],
        uncovered_requests=combined_uncovered,
        rag_start_time=rag_start_time,
    )

    updated_usage = state.get("llm_usage") or {}
    if rag_result.llm_called:
        updated_usage = _merge_stage_llm_usage(
            state=state,
            diagnostics_out=diagnostics_out,
            stage="grounded_generation",
            input_tokens=getattr(rag_result, "input_tokens", None),
            output_tokens=getattr(rag_result, "output_tokens", None),
            total_tokens=getattr(rag_result, "total_tokens", None),
            logical_calls=1,
            structured_invocation_attempts=getattr(rag_result, "structured_invocation_attempts", None),
        )
        correction_attempts = max(int(rag_result.generation_attempts or 1) - 1, 0)
        if correction_attempts > 0:
            updated_usage = _merge_stage_llm_usage(
                state={**state, "llm_usage": updated_usage},
                diagnostics_out=diagnostics_out,
                stage="generation_correction",
                logical_calls=correction_attempts,
            )

    if diagnostics_out is not None:
        chunk_text_lookup = {c.chunk_id: c.content for c in retrieved_chunks}
        actual_context = rag_result.context_result
        diagnostics_out["supplied_citation_map"] = {
            cid: entry.chunk_id for cid, entry in actual_context.citation_map.items()
        }
        diagnostics_out["supplied_chunk_contents"] = {
            entry.chunk_id: chunk_text_lookup.get(entry.chunk_id, "")
            for entry in actual_context.citation_map.values()
        }
        diagnostics_out["estimated_context_tokens"] = actual_context.estimated_context_tokens
        diagnostics_out["context_token_budget"] = actual_context.context_token_budget

    has_human_support = IntentType.HUMAN_SUPPORT in intents
    final_answer = rag_result.answer
    final_escalation = rag_result.escalation_recommended or has_human_support

    if has_human_support and "human support" not in final_answer.lower():
        final_answer = f"{final_answer}\n\n{HUMAN_SUPPORT_NOTE}"

    if not final_answer.strip():
        final_answer = INSUFFICIENT_CONTEXT_RESPONSE

    status = rag_result.answerability_status
    if final_escalation:
        resolution_status: ResolutionStatus = "escalation_required"
        if has_human_support:
            escalation_reason = "Customer requested human support"
        elif status == AnswerabilityStatus.CONFLICTING_INFORMATION:
            escalation_reason = (
                state.get("evidence_assessment_reason")
                or "Unresolved conflicting policies in retrieved evidence"
            )
        else:
            escalation_reason = "Generation recommended human support escalation"
    elif status == AnswerabilityStatus.ANSWERABLE:
        resolution_status = "resolved"
        escalation_reason = None
    elif status == AnswerabilityStatus.PARTIALLY_ANSWERABLE:
        resolution_status = "partially_resolved"
        escalation_reason = None
    elif status == AnswerabilityStatus.CLARIFICATION_REQUIRED:
        resolution_status = "clarification_needed"
        escalation_reason = None
    elif status == AnswerabilityStatus.OUT_OF_DOMAIN:
        resolution_status = "out_of_domain"
        escalation_reason = None
    else:
        resolution_status = "unresolved"
        escalation_reason = None

    validation_performed = rag_result.validation_result is not None
    validation_passed = (
        bool(rag_result.validation_result.is_valid)
        if rag_result.validation_result is not None
        else False
    )
    validation_errors = (
        list(rag_result.validation_result.errors)
        if rag_result.validation_result is not None
        else []
    )

    node_attempt = state.get("generation_attempts", 0) + 1
    generation_diagnostics: Dict[str, Any] = {
        "prompt_version": rag_result.prompt_version,
        "has_context": rag_result.has_context,
        "llm_called": rag_result.llm_called,
        "llm_generation_attempts": rag_result.generation_attempts,
        "context_evaluation_llm_calls": int(retrieval_diag.get("context_evaluation_llm_calls", 0)),
        "query_refinement_llm_calls": int(retrieval_diag.get("query_refinement_llm_calls", 0)),
        "validation_performed": validation_performed,
        "evidence_status": state.get("evidence_status"),
        "retrieval_refinement_count": state.get("retrieval_refinement_count", 0),
        "included_chunk_count": rag_result.context_result.included_chunk_count,
        "excluded_due_to_budget_count": rag_result.context_result.excluded_due_to_budget_count,
        "estimated_context_tokens": rag_result.context_result.estimated_context_tokens,
        "context_token_budget": rag_result.context_result.context_token_budget,
    }

    telemetry = _record_node_telemetry(
        state,
        "generation",
        start,
        detail=(
            f"node_attempt={node_attempt}, llm_attempts={rag_result.generation_attempts}, "
            f"status={status.value}, resolution={resolution_status}, citations={len(rag_result.cited_sources)}"
        ),
    )

    return {
        "answer": final_answer,
        "citation_ids": rag_result.citation_ids,
        "citations": rag_result.cited_sources,
        "answerability_status": status,
        "unanswered_aspects": rag_result.unanswered_aspects,
        "clarification_question": rag_result.clarification_question,
        "escalation_recommended": final_escalation,
        "escalation_reason": escalation_reason,
        "generation_attempts": node_attempt,
        "llm_generation_attempts": rag_result.generation_attempts,
        "validation_passed": validation_passed,
        "validation_errors": validation_errors,
        "resolution_status": resolution_status,
        "generation_diagnostics": generation_diagnostics,
        "llm_usage": updated_usage,
        **telemetry,
    }


def finalize_output_node(
    state: SupportIQGraphState,
    runtime: Runtime[SupportIQRuntimeContext],
) -> Dict[str, Any]:
    start = time.perf_counter()
    telemetry = _record_node_telemetry(
        state,
        "finalize_output",
        start,
        detail=f"resolution_status={state.get('resolution_status')}",
    )

    diagnostics_out = _get_external_diagnostics(runtime)
    if diagnostics_out is not None:
        merged_trace = list(state.get("execution_trace") or [])
        if telemetry.get("execution_trace"):
            merged_trace.extend(telemetry["execution_trace"])

        merged_timings = dict(telemetry.get("node_timings_ms") or state.get("node_timings_ms") or {})
        retrieval_diag = dict(state.get("retrieval_diagnostics") or {})
        generation_diag = dict(state.get("generation_diagnostics") or {})
        state_llm_usage = dict(state.get("llm_usage") or {})

        diagnostics_out["orchestration"] = {
            "execution_trace": merged_trace,
            "node_timings_ms": merged_timings,
            "retrieval_diagnostics": retrieval_diag,
            "generation_diagnostics": generation_diag,
            "evidence_status_history": list(retrieval_diag.get("evidence_status_history") or []),
            "evidence_assessments": list(retrieval_diag.get("evidence_assessments") or []),
            "retrieval_refinement_count": int(state.get("retrieval_refinement_count", 0)),
            "retrieval_attempts": int(state.get("retrieval_attempts", 0)),
            "generation_attempts": int(state.get("generation_attempts", 0)),
            "llm_generation_attempts": int(state.get("llm_generation_attempts", 0)),
            "validation_passed": bool(state.get("validation_passed", False)),
            "validation_errors": list(state.get("validation_errors") or []),
            "resolution_status": state.get("resolution_status", "pending"),
            "escalation_reason": state.get("escalation_reason"),
            "llm_usage": state_llm_usage,
        }
        diagnostics_out["llm_usage"] = state_llm_usage

    answer = (state.get("answer") or "").strip() or INSUFFICIENT_CONTEXT_RESPONSE
    final_payload: Dict[str, Any] = {
        "conversation_id": state["conversation_id"],
        "turn_id": state.get("turn_id"),
        "answer": answer,
        "intents": [intent.value for intent in (state.get("intents") or [])],
        "entities": dict(state.get("entities") or {}),
        "resolved_query": state.get("resolved_query") or state["customer_message"],
        "answerability_status": state["answerability_status"].value,
        "citations": [c.model_dump(mode="json") for c in (state.get("citations") or [])],
        "unanswered_aspects": list(state.get("unanswered_aspects") or []),
        "clarification_question": state.get("clarification_question"),
        "escalation_recommended": bool(state.get("escalation_recommended", False)),
        "escalation_reason": state.get("escalation_reason"),
        "resolution_status": state.get("resolution_status", "pending"),
    }

    return {
        "final_response": final_payload,
        **telemetry,
    }