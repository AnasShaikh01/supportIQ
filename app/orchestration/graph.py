import logging
from typing import Any, Dict, List, Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.orm import Session

from app.core.config import settings
from app.orchestration.context import SupportIQRuntimeContext
from app.orchestration.nodes import (
    context_evaluation_node,
    direct_response_node,
    finalize_output_node,
    generation_node,
    intelligence_node,
    query_refinement_node,
    retrieval_node,
)
from app.orchestration.routing import (
    route_after_context_evaluation,
    route_after_intelligence,
    route_after_query_refinement,
)
from app.orchestration.state import (
    HistoryTurn,
    SupportIQGraphState,
    create_initial_graph_state,
)

logger = logging.getLogger(__name__)


class CheckpointNotFoundError(RuntimeError):
    """Raised when attempting to resume a thread with no persisted checkpoint."""


class CheckpointAlreadyExistsError(RuntimeError):
    """Raised when attempting a fresh execution for a thread that already has a checkpoint."""


class CheckpointConfigurationError(RuntimeError):
    """Raised when checkpointing is enabled in settings but no checkpointer is initialized."""


def build_thread_id(conversation_id: str, customer_message_id: int) -> str:
    return f"{conversation_id}:{customer_message_id}"


def build_supportiq_graph(
    checkpointer: Optional[BaseCheckpointSaver] = None,
) -> CompiledStateGraph:
    workflow = StateGraph(
        SupportIQGraphState,
        context_schema=SupportIQRuntimeContext,
    )

    workflow.add_node("intelligence", intelligence_node)
    workflow.add_node("direct_response", direct_response_node)
    workflow.add_node("retrieval", retrieval_node)
    workflow.add_node("context_evaluation", context_evaluation_node)
    workflow.add_node("query_refinement", query_refinement_node)
    workflow.add_node("generation", generation_node)
    workflow.add_node("finalize_output", finalize_output_node)

    workflow.add_edge(START, "intelligence")

    workflow.add_conditional_edges(
        "intelligence",
        route_after_intelligence,
        {
            "direct_response": "direct_response",
            "retrieval": "retrieval",
        },
    )

    workflow.add_edge("direct_response", "finalize_output")
    workflow.add_edge("retrieval", "context_evaluation")

    workflow.add_conditional_edges(
        "context_evaluation",
        route_after_context_evaluation,
        {
            "generation": "generation",
            "query_refinement": "query_refinement",
            "direct_response": "direct_response",
        },
    )

    workflow.add_conditional_edges(
        "query_refinement",
        route_after_query_refinement,
        {
            "retrieval": "retrieval",
            "generation": "generation",
        },
    )

    workflow.add_edge("generation", "finalize_output")
    workflow.add_edge("finalize_output", END)

    return workflow.compile(checkpointer=checkpointer)


# Uncheckpointed default graph retained for unit tests and stateless evaluation scripts
supportiq_graph: CompiledStateGraph = build_supportiq_graph()
_checkpointed_graph: Optional[CompiledStateGraph] = None


def configure_graph_checkpointer(
    checkpointer: Optional[BaseCheckpointSaver],
) -> CompiledStateGraph:
    global _checkpointed_graph
    if checkpointer is not None:
        _checkpointed_graph = build_supportiq_graph(checkpointer=checkpointer)
        return _checkpointed_graph
    _checkpointed_graph = None
    return supportiq_graph


def get_active_graph(graph: Optional[CompiledStateGraph] = None) -> CompiledStateGraph:
    if graph is not None:
        return graph
    if settings.GRAPH_CHECKPOINT_ENABLED:
        if _checkpointed_graph is None:
            raise CheckpointConfigurationError(
                "GRAPH_CHECKPOINT_ENABLED is True, but the checkpointed graph has not been initialized."
            )
        return _checkpointed_graph
    return supportiq_graph


def _build_invoke_config(thread_id: Optional[str]) -> Dict[str, Any]:
    config: Dict[str, Any] = {"recursion_limit": settings.GRAPH_RECURSION_LIMIT}
    if thread_id:
        config["configurable"] = {"thread_id": thread_id}
    return config


def _checkpoint_exists(compiled: CompiledStateGraph, config: Dict[str, Any]) -> bool:
    snapshot = compiled.get_state(config)
    return bool(snapshot is not None and getattr(snapshot, "values", None))


def invoke_supportiq_graph(
    *,
    conversation_id: str,
    customer_message: str,
    db: Optional[Session] = None,
    turn_id: Optional[int] = None,
    metadata_filters: Optional[Dict[str, Any]] = None,
    conversation_history: Optional[List[HistoryTurn]] = None,
    formatted_history: Optional[str] = None,
    timings_out: Optional[Dict[str, float]] = None,
    diagnostics_out: Optional[Dict[str, Any]] = None,
    pipeline_start_time: Optional[float] = None,
    graph: Optional[CompiledStateGraph] = None,
) -> SupportIQGraphState:
    compiled = get_active_graph(graph)
    has_checkpointer = compiled.checkpointer is not None

    if has_checkpointer and turn_id is None:
        raise ValueError("turn_id (customer_message_id) is required when graph checkpointing is active.")

    thread_id = build_thread_id(conversation_id, turn_id) if (has_checkpointer and turn_id is not None) else None
    config = _build_invoke_config(thread_id)

    if has_checkpointer and thread_id is not None and _checkpoint_exists(compiled, config):
        raise CheckpointAlreadyExistsError(
            f"Checkpoint already exists for thread '{thread_id}'. Use recovery instead of fresh invocation."
        )

    initial_state = create_initial_graph_state(
        conversation_id=conversation_id,
        customer_message=customer_message,
        turn_id=turn_id,
        metadata_filters=metadata_filters,
        conversation_history=conversation_history,
        formatted_history=formatted_history,
    )

    runtime_context = SupportIQRuntimeContext(
        db=db,
        timings_out=timings_out,
        diagnostics_out=diagnostics_out,
        pipeline_start_time=pipeline_start_time,
    )

    if diagnostics_out is not None and thread_id is not None:
        diagnostics_out["thread_id"] = thread_id

    result: SupportIQGraphState = compiled.invoke(
        initial_state,
        context=runtime_context,
        config=config,
    )
    return result


def resume_supportiq_graph(
    *,
    conversation_id: str,
    customer_message_id: int,
    db: Optional[Session] = None,
    timings_out: Optional[Dict[str, float]] = None,
    diagnostics_out: Optional[Dict[str, Any]] = None,
    pipeline_start_time: Optional[float] = None,
    graph: Optional[CompiledStateGraph] = None,
) -> SupportIQGraphState:
    compiled = get_active_graph(graph)
    if compiled.checkpointer is None:
        raise CheckpointNotFoundError(
            "Cannot resume execution: graph checkpointer is not configured."
        )

    thread_id = build_thread_id(conversation_id, customer_message_id)
    config = _build_invoke_config(thread_id)
    snapshot = compiled.get_state(config)

    if snapshot is None or not getattr(snapshot, "values", None):
        raise CheckpointNotFoundError(
            f"No checkpoint found for thread '{thread_id}'. Execution cannot be resumed."
        )

    existing_values: SupportIQGraphState = snapshot.values
    pending_nodes = tuple(getattr(snapshot, "next", ()) or ())

    if diagnostics_out is not None:
        diagnostics_out["thread_id"] = thread_id
        diagnostics_out["pending_nodes_before_resume"] = list(pending_nodes)

    # Graph already completed all nodes (e.g., failure happened during post-graph DB persistence)
    if not pending_nodes and isinstance(existing_values.get("final_response"), dict):
        if diagnostics_out is not None:
            diagnostics_out["recovery_status"] = "reused_completed_checkpoint"
        logger.info(
            "Checkpoint already completed for thread '%s'; reusing final_response without rerunning nodes.",
            thread_id,
        )
        return existing_values

    if diagnostics_out is not None:
        diagnostics_out["recovery_status"] = "resumed_from_checkpoint"

    runtime_context = SupportIQRuntimeContext(
        db=db,
        timings_out=timings_out,
        diagnostics_out=diagnostics_out,
        pipeline_start_time=pipeline_start_time,
    )

    resumed_state: SupportIQGraphState = compiled.invoke(
        None,
        context=runtime_context,
        config=config,
    )
    return resumed_state