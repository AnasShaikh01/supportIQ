from typing import Literal

from app.conversation.schemas import NON_RETRIEVAL_INTENTS
from app.core.config import settings
from app.orchestration.state import SupportIQGraphState

PostIntelligenceRoute = Literal["direct_response", "retrieval"]
PostContextEvaluationRoute = Literal["generation", "query_refinement", "direct_response"]
PostQueryRefinementRoute = Literal["retrieval", "generation"]


def route_after_intelligence(state: SupportIQGraphState) -> PostIntelligenceRoute:
    if state.get("requires_clarification", False):
        return "direct_response"

    intents = state.get("intents") or []
    actionable_intents = [intent for intent in intents if intent not in NON_RETRIEVAL_INTENTS]

    if not actionable_intents:
        return "direct_response"

    return "retrieval"


def route_after_context_evaluation(state: SupportIQGraphState) -> PostContextEvaluationRoute:
    if state.get("requires_clarification", False):
        return "direct_response"

    evidence_status = state.get("evidence_status", "pending")
    if evidence_status == "sufficient":
        return "generation"

    refinements_used = state.get("retrieval_refinement_count", 0)
    can_refine = refinements_used < settings.MAX_RETRIEVAL_REFINEMENTS

    if can_refine and evidence_status in {"partially_sufficient", "insufficient", "potential_conflict"}:
        return "query_refinement"

    return "generation"


def route_after_query_refinement(state: SupportIQGraphState) -> PostQueryRefinementRoute:
    refinement_queries = state.get("refinement_queries") or []
    if refinement_queries:
        return "retrieval"
    return "generation"