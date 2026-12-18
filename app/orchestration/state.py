import copy
import operator
from typing import Annotated, Any, Dict, List, Literal, Optional
from typing_extensions import TypedDict

from app.conversation.schemas import IntentType, RetrievalQueryItem
from app.generation.schemas import AnswerabilityStatus, CitedSource
from app.retrieval.schemas import ChunkResult

EvidenceStatus = Literal[
    "pending",
    "sufficient",
    "partially_sufficient",
    "insufficient",
    "potential_conflict",
]

ResolutionStatus = Literal[
    "pending",
    "resolved",
    "partially_resolved",
    "clarification_needed",
    "escalation_required",
    "out_of_domain",
    "not_applicable",
    "unresolved",
    "technical_failure",
]

NodeExecutionStatus = Literal["ok", "skipped", "error"]


class HistoryTurn(TypedDict):
    role: Literal["customer", "assistant"]
    content: str
    metadata: Dict[str, Any]
    created_at: Optional[str]


class NodeTraceEntry(TypedDict):
    node: str
    status: NodeExecutionStatus
    duration_ms: float
    detail: Optional[str]


class SupportIQGraphState(TypedDict):
    # Request
    conversation_id: str
    turn_id: Optional[int]
    customer_message: str
    metadata_filters: Optional[Dict[str, Any]]

    # Memory
    conversation_history: List[HistoryTurn]
    formatted_history: Optional[str]

    # Intelligence
    resolved_query: str
    intents: List[IntentType]
    entities: Dict[str, str]
    rewritten_queries: List[RetrievalQueryItem]
    requires_clarification: bool
    clarification_question: Optional[str]

    # Retrieval
    active_queries: List[RetrievalQueryItem]
    retrieved_chunks: List[ChunkResult]
    queries_without_evidence: List[str]
    retrieval_diagnostics: Dict[str, Any]

    # Context evaluation & refinement
    evidence_status: EvidenceStatus
    evidence_assessment_reason: Optional[str]
    missing_information: List[str]
    uncovered_requests: List[str]
    retrieval_refinement_count: int
    refinement_queries: List[RetrievalQueryItem]

    # Generation
    answer: str
    citation_ids: List[str]
    citations: List[CitedSource]
    answerability_status: AnswerabilityStatus
    unanswered_aspects: List[str]
    llm_generation_attempts: int
    generation_diagnostics: Dict[str, Any]

    # Validation
    validation_passed: bool
    validation_errors: List[str]

    # Retry control
    retrieval_attempts: int
    generation_attempts: int
    previous_queries: Annotated[List[str], operator.add]

    # Resolution & escalation
    resolution_status: ResolutionStatus
    escalation_recommended: bool
    escalation_reason: Optional[str]

    # Diagnostics
    execution_trace: Annotated[List[NodeTraceEntry], operator.add]
    node_timings_ms: Dict[str, float]
    llm_usage: Dict[str, Any]
    errors: Annotated[List[str], operator.add]

    # Output
    final_response: Optional[Dict[str, Any]]


def create_initial_graph_state(
    *,
    conversation_id: str,
    customer_message: str,
    turn_id: Optional[int] = None,
    metadata_filters: Optional[Dict[str, Any]] = None,
    conversation_history: Optional[List[HistoryTurn]] = None,
    formatted_history: Optional[str] = None,
) -> SupportIQGraphState:
    cleaned_message = customer_message.strip()
    return SupportIQGraphState(
        conversation_id=conversation_id,
        turn_id=turn_id,
        customer_message=cleaned_message,
        metadata_filters=copy.deepcopy(metadata_filters) if metadata_filters is not None else None,
        conversation_history=copy.deepcopy(conversation_history) if conversation_history else [],
        formatted_history=formatted_history,
        resolved_query=cleaned_message,
        intents=[],
        entities={},
        rewritten_queries=[],
        requires_clarification=False,
        clarification_question=None,
        active_queries=[],
        retrieved_chunks=[],
        queries_without_evidence=[],
        retrieval_diagnostics={},
        evidence_status="pending",
        evidence_assessment_reason=None,
        missing_information=[],
        uncovered_requests=[],
        retrieval_refinement_count=0,
        refinement_queries=[],
        answer="",
        citation_ids=[],
        citations=[],
        answerability_status=AnswerabilityStatus.INSUFFICIENT_CONTEXT,
        unanswered_aspects=[],
        llm_generation_attempts=0,
        generation_diagnostics={},
        validation_passed=False,
        validation_errors=[],
        retrieval_attempts=0,
        generation_attempts=0,
        previous_queries=[],
        resolution_status="pending",
        escalation_recommended=False,
        escalation_reason=None,
        execution_trace=[],
        node_timings_ms={},
        llm_usage={},
        errors=[],
        final_response=None,
    )