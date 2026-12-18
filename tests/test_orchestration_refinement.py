from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from app.conversation.pipeline import process_conversational_message
from app.conversation.schemas import (
    ConversationIntelligenceResponse,
    ConversationalMessageRequest,
    IntentType,
    RetrievalQueryItem,
)
from app.core.config import settings
from app.generation.context_builder import build_context
from app.generation.exceptions import LLMProviderUnavailableError
from app.generation.schemas import (
    AnswerabilityStatus,
    CitedSource,
    ContextBuildResult,
    RAGGenerationResult,
    ResponseValidationResult,
)
from app.orchestration import build_supportiq_graph, invoke_supportiq_graph
from app.orchestration.context_evaluator import StructuredContextEvaluationOutput
from app.orchestration.query_refiner import (
    StructuredQueryRefinementOutput,
    refine_retrieval_queries,
)
from app.retrieval.schemas import ChunkResult, RetrievalResponse


def _make_chunk(
    chunk_id: str,
    doc_id: int = 1,
    content: str = "Standard refund window is 30 days from delivery.",
) -> ChunkResult:
    return ChunkResult(
        chunk_id=chunk_id,
        document_id=doc_id,
        content=content,
        metadata={"filename": "returns.md", "page_number": 1},
        rerank_score=0.92,
    )


def _make_cited(citation_id: str, chunk_id: str, doc_id: int = 1) -> CitedSource:
    return CitedSource(
        citation_id=citation_id,
        filename="returns.md",
        document_id=doc_id,
        chunk_id=chunk_id,
        page_number=1,
        heading_path=["Returns"],
    )


def _make_rag_result(
    *,
    query: str,
    answer: str = "Refunds are accepted within 30 days [S1].",
    status: AnswerabilityStatus = AnswerabilityStatus.ANSWERABLE,
    citations: list[CitedSource] | None = None,
    unanswered: list[str] | None = None,
    escalation: bool = False,
    attempts: int = 1,
    has_context: bool = True,
) -> RAGGenerationResult:
    cited = (
        citations
        if citations is not None
        else ([_make_cited("S1", "c1")] if has_context else [])
    )
    return RAGGenerationResult(
        query=query,
        answer=answer,
        citation_ids=[c.citation_id for c in cited],
        cited_sources=cited,
        answerability_status=status,
        unanswered_aspects=unanswered or [],
        clarification_question=None,
        escalation_recommended=escalation,
        prompt_version="v3.3",
        has_context=has_context,
        llm_called=has_context,
        generation_attempts=attempts,
        validation_result=ResponseValidationResult(is_valid=True, errors=[]) if has_context else None,
        citation_map={},
        retrieval_response=RetrievalResponse(
            query=query,
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[],
            execution_time_ms=5.0,
        ),
        context_result=ContextBuildResult(
            formatted_context="[S1] Standard refund window is 30 days." if has_context else "",
            citation_map={},
            original_chunk_count=len(cited),
            included_chunk_count=len(cited),
            removed_duplicate_count=0,
            excluded_due_to_budget_count=0,
            context_token_budget=settings.MAX_CONTEXT_TOKENS,
            estimated_context_tokens=20 * len(cited),
            execution_time_ms=1.0,
        ),
        execution_time_ms=20.0,
    )


def _schema_side_effect(eval_outputs: list, refine_outputs: list):
    eval_iter = iter(eval_outputs)
    refine_iter = iter(refine_outputs)

    def _dispatch(*, messages, schema_cls, timings_out=None, operation_name=""):
        if operation_name == "context_evaluation":
            out = next(eval_iter)
            return out, out.model_dump_json(), 50, 20, 70, "stop", 12.0
        if operation_name == "query_refinement":
            out = next(refine_iter)
            return out, out.model_dump_json(), 40, 15, 55, "stop", 10.0
        raise AssertionError(f"Unexpected operation_name: {operation_name}")

    return _dispatch


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_sufficient_initial_evidence_skips_refinement(
    mock_schema, mock_analyze, mock_retrieve, mock_generate
):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="What is the refund window?",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund window policy")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="refund window policy",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk("c1")],
        execution_time_ms=5.0,
    )
    mock_schema.side_effect = _schema_side_effect(
        eval_outputs=[
            StructuredContextEvaluationOutput(
                evidence_status="sufficient",
                reason="Retrieved excerpt states the 30-day refund window.",
            )
        ],
        refine_outputs=[],
    )
    mock_generate.return_value = _make_rag_result(query="What is the refund window?")

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="What is the refund window?",
        db=MagicMock(),
    )

    assert [t["node"] for t in state["execution_trace"]] == [
        "intelligence",
        "retrieval",
        "context_evaluation",
        "generation",
        "finalize_output",
    ]
    assert state["evidence_status"] == "sufficient"
    assert state["retrieval_refinement_count"] == 0
    assert state["retrieval_attempts"] == 1
    assert state["generation_diagnostics"]["context_evaluation_llm_calls"] == 1
    assert state["generation_diagnostics"]["query_refinement_llm_calls"] == 0
    assert state["resolution_status"] == "resolved"


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_failed_query_with_sufficient_combined_evidence_skips_refinement(
    mock_schema, mock_analyze, mock_retrieve, mock_generate
):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Refund window and return process",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund window"),
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="nonexistent alias query"),
        ],
    )
    mock_retrieve.side_effect = [
        RetrievalResponse(
            query="refund window",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[_make_chunk("c1", content="Refunds within 30 days via self-service portal.")],
            execution_time_ms=4.0,
        ),
        RetrievalResponse(
            query="nonexistent alias query",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[],
            execution_time_ms=3.0,
        ),
    ]
    mock_schema.side_effect = _schema_side_effect(
        eval_outputs=[
            StructuredContextEvaluationOutput(
                evidence_status="sufficient",
                reason="First query retrieved complete refund window and portal process.",
            )
        ],
        refine_outputs=[],
    )
    mock_generate.return_value = _make_rag_result(query="Refund window and return process")

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Refund window and return process?",
        db=MagicMock(),
    )

    assert state["queries_without_evidence"] == ["refund_return: nonexistent alias query"]
    assert state["evidence_status"] == "sufficient"
    assert state["missing_information"] == []
    assert state["uncovered_requests"] == []
    assert state["retrieval_refinement_count"] == 0
    assert mock_retrieve.call_count == 2


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_empty_initial_retrieval_triggers_one_refinement_and_retains_history(
    mock_schema, mock_analyze, mock_retrieve, mock_generate
):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Restocking fee for opened electronics",
        intents=[IntentType.REFUND_RETURN],
        entities={"product_category": "electronics"},
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="opened electronics restocking fee")
        ],
    )
    mock_retrieve.side_effect = [
        RetrievalResponse(
            query="opened electronics restocking fee",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[],
            execution_time_ms=4.0,
        ),
        RetrievalResponse(
            query="return deduction fee open box items",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[_make_chunk("c2", content="Open-box electronics carry a 15% return fee.")],
            execution_time_ms=6.0,
        ),
    ]
    mock_schema.side_effect = _schema_side_effect(
        eval_outputs=[
            StructuredContextEvaluationOutput(
                evidence_status="sufficient",
                reason="Open-box return fee policy found after refinement.",
            )
        ],
        refine_outputs=[
            StructuredQueryRefinementOutput(
                refined_queries=[
                    RetrievalQueryItem(
                        intent=IntentType.REFUND_RETURN,
                        query="return deduction fee open box items",
                    )
                ]
            )
        ],
    )
    mock_generate.return_value = _make_rag_result(
        query="Restocking fee for opened electronics",
        answer="Open-box electronics have a 15% return fee [S1].",
        citations=[_make_cited("S1", "c2")],
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Restocking fee for opened electronics?",
        db=MagicMock(),
    )

    assert [t["node"] for t in state["execution_trace"]] == [
        "intelligence",
        "retrieval",
        "context_evaluation",
        "query_refinement",
        "retrieval",
        "context_evaluation",
        "generation",
        "finalize_output",
    ]
    assert state["retrieval_attempts"] == 2
    assert state["retrieval_refinement_count"] == 1
    assert state["previous_queries"] == [
        "opened electronics restocking fee",
        "return deduction fee open box items",
    ]
    assert state["retrieval_diagnostics"]["evidence_status_history"] == [
        "insufficient",
        "sufficient",
    ]
    assert state["retrieval_diagnostics"]["refinement_count"] == 1
    assert state["retrieval_diagnostics"]["generated_refinement_queries"] == [
        "return deduction fee open box items"
    ]
    assert state["generation_diagnostics"]["context_evaluation_llm_calls"] == 1
    assert state["generation_diagnostics"]["query_refinement_llm_calls"] == 1
    assert state["resolution_status"] == "resolved"


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_partial_multi_intent_coverage_refines_missing_intent(
    mock_schema, mock_analyze, mock_retrieve, mock_generate
):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Refund window and subscription cancellation policy",
        intents=[IntentType.REFUND_RETURN, IntentType.SUBSCRIPTION_BILLING],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund window"),
            RetrievalQueryItem(intent=IntentType.SUBSCRIPTION_BILLING, query="cancel subscription"),
        ],
    )
    mock_retrieve.side_effect = [
        RetrievalResponse(
            query="refund window",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[_make_chunk("c1", content="Refunds are allowed within 30 days.")],
            execution_time_ms=4.0,
        ),
        RetrievalResponse(
            query="cancel subscription",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[],
            execution_time_ms=3.0,
        ),
        RetrievalResponse(
            query="recurring plan termination billing cycle",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[_make_chunk("c2", doc_id=2, content="Subscriptions cancel at period end.")],
            execution_time_ms=5.0,
        ),
    ]
    mock_schema.side_effect = _schema_side_effect(
        eval_outputs=[
            StructuredContextEvaluationOutput(
                evidence_status="partially_sufficient",
                missing_information=["subscription cancellation policy"],
                reason="Refund window is covered, but subscription cancellation terms are missing.",
            ),
            StructuredContextEvaluationOutput(
                evidence_status="sufficient",
                reason="Both refund and subscription cancellation policies are now covered.",
            ),
        ],
        refine_outputs=[
            StructuredQueryRefinementOutput(
                refined_queries=[
                    RetrievalQueryItem(
                        intent=IntentType.SUBSCRIPTION_BILLING,
                        query="recurring plan termination billing cycle",
                    )
                ]
            )
        ],
    )
    mock_generate.return_value = _make_rag_result(
        query="Refund window and subscription cancellation policy",
        answer="Refunds are allowed within 30 days [S1], and subscriptions cancel at period end [S2].",
        citations=[_make_cited("S1", "c1", doc_id=1), _make_cited("S2", "c2", doc_id=2)],
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Refund window and subscription cancellation policy?",
        db=MagicMock(),
    )

    assert state["retrieval_refinement_count"] == 1
    assert state["retrieval_diagnostics"]["evidence_status_history"] == [
        "partially_sufficient",
        "sufficient",
    ]
    assert [c.chunk_id for c in state["retrieved_chunks"]] == ["c1", "c2"]
    assert state["uncovered_requests"] == []
    assert state["resolution_status"] == "resolved"


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_interleaved_refinement_chunks_reach_tight_context_budget(
    mock_schema, mock_analyze, mock_retrieve, mock_generate, monkeypatch: pytest.MonkeyPatch
):
    # Budget tight enough to fit only 2 short chunks (c1 from initial pass and c_new from refined pass)
    monkeypatch.setattr(settings, "MAX_CONTEXT_TOKENS", 65)

    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Refund window and exchange fee",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund window")
        ],
    )
    mock_retrieve.side_effect = [
        RetrievalResponse(
            query="refund window",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[
                _make_chunk("c1", content="Refunds within 30 days."),
                _make_chunk("c2", content="Additional general terms for returns."),
            ],
            execution_time_ms=4.0,
        ),
        RetrievalResponse(
            query="exchange shipping fee",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[_make_chunk("c_new", content="Exchanges have zero shipping fee.")],
            execution_time_ms=4.0,
        ),
    ]
    mock_schema.side_effect = _schema_side_effect(
        eval_outputs=[
            StructuredContextEvaluationOutput(
                evidence_status="partially_sufficient",
                missing_information=["exchange shipping fee"],
                reason="Missing exchange shipping fee.",
            ),
            StructuredContextEvaluationOutput(
                evidence_status="sufficient",
                reason="Both refund and exchange fee are present.",
            ),
        ],
        refine_outputs=[
            StructuredQueryRefinementOutput(
                refined_queries=[
                    RetrievalQueryItem(
                        intent=IntentType.REFUND_RETURN,
                        query="exchange shipping fee",
                    )
                ]
            )
        ],
    )
    mock_generate.return_value = _make_rag_result(
        query="Refund window and exchange fee",
        answer="Refunds are within 30 days [S1] and exchanges have zero shipping fee [S2].",
        citations=[_make_cited("S1", "c1"), _make_cited("S2", "c_new")],
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Refund window and exchange fee?",
        db=MagicMock(),
    )

    # Interleaving puts c_new at index 1 ahead of c2
    assert [c.chunk_id for c in state["retrieved_chunks"]] == ["c1", "c_new", "c2"]

    preview = build_context(
        retrieval_response=RetrievalResponse(
            query="Refund window and exchange fee",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=state["retrieved_chunks"],
            execution_time_ms=0.0,
        ),
        query="Refund window and exchange fee?",
    )
    included_chunk_ids = [entry.chunk_id for entry in preview.citation_map.values()]
    assert "c_new" in included_chunk_ids


@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_unauthorized_refinement_intent_is_rejected(mock_schema):
    mock_schema.return_value = (
        StructuredQueryRefinementOutput(
            refined_queries=[
                RetrievalQueryItem(
                    intent=IntentType.ACCOUNT_ACCESS,
                    query="password reset steps",
                ),
                RetrievalQueryItem(
                    intent=IntentType.REFUND_RETURN,
                    query="return shipping label policy",
                ),
            ]
        ),
        "{}",
        30,
        20,
        50,
        "stop",
        8.0,
    )

    accepted = refine_retrieval_queries(
        resolved_query="Return shipping label",
        intents=[IntentType.REFUND_RETURN],
        entities={},
        missing_information=["return shipping label policy"],
        previous_queries=["refund policy"],
    )

    assert len(accepted) == 1
    assert accepted[0].intent == IntentType.REFUND_RETURN
    assert accepted[0].query == "return shipping label policy"


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_refinement_remains_unsuccessful_produces_bounded_partial_response(
    mock_schema, mock_analyze, mock_retrieve, mock_generate
):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Refund window and custom engraving returns",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund window")
        ],
    )
    mock_retrieve.side_effect = [
        RetrievalResponse(
            query="refund window",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[_make_chunk("c1")],
            execution_time_ms=4.0,
        ),
        RetrievalResponse(
            query="custom engraved item return eligibility",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[],
            execution_time_ms=3.0,
        ),
    ]
    mock_schema.side_effect = _schema_side_effect(
        eval_outputs=[
            StructuredContextEvaluationOutput(
                evidence_status="partially_sufficient",
                missing_information=["custom engraved item return policy"],
                reason="Engraved item return policy not found.",
            ),
            StructuredContextEvaluationOutput(
                evidence_status="partially_sufficient",
                missing_information=["custom engraved item return policy"],
                reason="Still missing engraved item return policy after refinement.",
            ),
        ],
        refine_outputs=[
            StructuredQueryRefinementOutput(
                refined_queries=[
                    RetrievalQueryItem(
                        intent=IntentType.REFUND_RETURN,
                        query="custom engraved item return eligibility",
                    )
                ]
            )
        ],
    )
    mock_generate.return_value = _make_rag_result(
        query="Refund window and custom engraving returns",
        answer="Standard refunds are allowed within 30 days [S1], though engraved item terms are not documented.",
        status=AnswerabilityStatus.PARTIALLY_ANSWERABLE,
        citations=[_make_cited("S1", "c1")],
        unanswered=["custom engraved item return policy"],
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Refund window and custom engraving returns?",
        db=MagicMock(),
    )

    assert state["retrieval_attempts"] == 2
    assert state["retrieval_refinement_count"] == 1
    assert state["resolution_status"] == "partially_resolved"


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_duplicate_or_empty_refinement_queries_skip_second_retrieval(
    mock_schema, mock_analyze, mock_retrieve, mock_generate
):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Enterprise SLA terms",
        intents=[IntentType.TECHNICAL_SUPPORT],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.TECHNICAL_SUPPORT, query="enterprise SLA terms")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="enterprise SLA terms",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[],
        execution_time_ms=3.0,
    )
    mock_schema.side_effect = _schema_side_effect(
        eval_outputs=[],
        refine_outputs=[
            StructuredQueryRefinementOutput(
                refined_queries=[
                    RetrievalQueryItem(
                        intent=IntentType.TECHNICAL_SUPPORT,
                        query="  ENTERPRISE   sla terms ",
                    )
                ]
            )
        ],
    )
    mock_generate.return_value = _make_rag_result(
        query="Enterprise SLA terms",
        answer="I'm sorry, I couldn't find enough information in our support documentation to answer your question.",
        status=AnswerabilityStatus.INSUFFICIENT_CONTEXT,
        has_context=False,
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Enterprise SLA terms",
        db=MagicMock(),
    )

    assert mock_retrieve.call_count == 1
    assert state["refinement_queries"] == []
    assert state["retrieval_refinement_count"] == 1
    assert state["resolution_status"] == "unresolved"


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_missing_customer_information_routes_to_clarification_instead_of_refinement(
    mock_schema, mock_analyze, mock_retrieve, mock_generate
):
    clarification = "Which subscription tier are you currently on (Basic, Pro, or Enterprise)?"
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="What is my cancellation fee?",
        intents=[IntentType.SUBSCRIPTION_BILLING],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.SUBSCRIPTION_BILLING, query="subscription cancellation fee")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="subscription cancellation fee",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk("c1", content="Pro has no fee; Enterprise has a 10% early exit fee.")],
        execution_time_ms=4.0,
    )
    mock_schema.side_effect = _schema_side_effect(
        eval_outputs=[
            StructuredContextEvaluationOutput(
                evidence_status="partially_sufficient",
                requires_customer_clarification=True,
                clarification_question=clarification,
                reason="Applicable cancellation fee depends on the customer's subscription tier.",
            )
        ],
        refine_outputs=[],
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="What is my cancellation fee?",
        db=MagicMock(),
    )

    assert [t["node"] for t in state["execution_trace"]] == [
        "intelligence",
        "retrieval",
        "context_evaluation",
        "direct_response",
        "finalize_output",
    ]
    assert state["answer"] == clarification
    assert state["resolution_status"] == "clarification_needed"
    assert state["retrieval_refinement_count"] == 0
    mock_generate.assert_not_called()


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_unresolved_policy_conflict_escalates_safely(
    mock_schema, mock_analyze, mock_retrieve, mock_generate
):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Refund period for digital downloads",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="digital download refund period")
        ],
    )
    mock_retrieve.side_effect = [
        RetrievalResponse(
            query="digital download refund period",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[
                _make_chunk("c1", content="Digital downloads are non-refundable."),
                _make_chunk("c2", content="All purchases can be refunded within 14 days."),
            ],
            execution_time_ms=5.0,
        ),
        RetrievalResponse(
            query="digital software refund exception policy",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[_make_chunk("c2", content="All purchases can be refunded within 14 days.")],
            execution_time_ms=4.0,
        ),
    ]
    mock_schema.side_effect = _schema_side_effect(
        eval_outputs=[
            StructuredContextEvaluationOutput(
                evidence_status="potential_conflict",
                missing_information=["reconciled digital download refund exception"],
                reason="One document says digital downloads are non-refundable while another allows 14 days.",
            ),
            StructuredContextEvaluationOutput(
                evidence_status="potential_conflict",
                reason="Policy conflict between digital non-refundable rule and 14-day window persists.",
            ),
        ],
        refine_outputs=[
            StructuredQueryRefinementOutput(
                refined_queries=[
                    RetrievalQueryItem(
                        intent=IntentType.REFUND_RETURN,
                        query="digital software refund exception policy",
                    )
                ]
            )
        ],
    )
    mock_generate.return_value = _make_rag_result(
        query="Refund period for digital downloads",
        answer="Our documentation contains conflicting statements on digital download refunds [S1] [S2].",
        status=AnswerabilityStatus.CONFLICTING_INFORMATION,
        citations=[_make_cited("S1", "c1"), _make_cited("S2", "c2")],
        escalation=True,
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Refund period for digital downloads?",
        db=MagicMock(),
    )

    assert len(state["retrieved_chunks"]) == 2
    assert state["escalation_recommended"] is True
    assert state["resolution_status"] == "escalation_required"


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_reconciled_policy_conflict_avoids_unnecessary_escalation(
    mock_schema, mock_analyze, mock_retrieve, mock_generate
):
    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Refund window for sale items",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="sale items refund window")
        ],
    )
    mock_retrieve.side_effect = [
        RetrievalResponse(
            query="sale items refund window",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[
                _make_chunk("c1", content="Standard items have a 30-day return window."),
                _make_chunk("c2", content="Clearance items are final sale."),
            ],
            execution_time_ms=4.0,
        ),
        RetrievalResponse(
            query="promotional sale vs clearance return exception",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[
                _make_chunk("c3", content="Regular promotional sale items follow the 30-day rule; only clearance items are final.")
            ],
            execution_time_ms=4.0,
        ),
    ]
    mock_schema.side_effect = _schema_side_effect(
        eval_outputs=[
            StructuredContextEvaluationOutput(
                evidence_status="potential_conflict",
                missing_information=["distinction between promotional sale and clearance items"],
                reason="Unclear whether sale items fall under 30-day standard policy or clearance final sale.",
            ),
            StructuredContextEvaluationOutput(
                evidence_status="potential_conflict",
                reason="Evaluator still flags potential overlap between sale and clearance clauses.",
            ),
        ],
        refine_outputs=[
            StructuredQueryRefinementOutput(
                refined_queries=[
                    RetrievalQueryItem(
                        intent=IntentType.REFUND_RETURN,
                        query="promotional sale vs clearance return exception",
                    )
                ]
            )
        ],
    )
    # Generation reconciles the scope/exception cleanly and marks ANSWERABLE with escalation=False
    mock_generate.return_value = _make_rag_result(
        query="Refund window for sale items",
        answer="Promotional sale items qualify for the 30-day return window [S1], whereas clearance items are final sale [S2].",
        status=AnswerabilityStatus.ANSWERABLE,
        citations=[_make_cited("S1", "c3"), _make_cited("S2", "c2")],
        escalation=False,
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="What is the refund window for sale items?",
        db=MagicMock(),
    )

    assert state["escalation_recommended"] is False
    assert state["resolution_status"] == "resolved"


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_refinement_limit_zero_disables_refinement(
    mock_schema, mock_analyze, mock_retrieve, mock_generate, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(settings, "MAX_RETRIEVAL_REFINEMENTS", 0)

    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Unlisted policy",
        intents=[IntentType.GENERAL_SUPPORT],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.GENERAL_SUPPORT, query="unlisted policy")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="unlisted policy",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[],
        execution_time_ms=3.0,
    )
    mock_generate.return_value = _make_rag_result(
        query="Unlisted policy",
        answer="I'm sorry, I couldn't find enough information in our support documentation to answer your question.",
        status=AnswerabilityStatus.INSUFFICIENT_CONTEXT,
        has_context=False,
    )

    state = invoke_supportiq_graph(
        conversation_id=str(uuid4()),
        customer_message="Unlisted policy",
        db=MagicMock(),
    )

    assert mock_retrieve.call_count == 1
    assert state["retrieval_refinement_count"] == 0
    assert "query_refinement" not in [t["node"] for t in state["execution_trace"]]
    mock_schema.assert_not_called()


@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_provider_failure_preserves_exception_and_commits_customer_message(
    mock_schema, mock_analyze, mock_retrieve
):
    cid = uuid4()
    db = MagicMock()
    saved_messages: list[SimpleNamespace] = []

    def save_side_effect(*, db, conversation_id, role, content, metadata=None):
        msg = SimpleNamespace(
            id=len(saved_messages) + 1,
            conversation_id=conversation_id,
            role=role,
            content=content,
            metadata_=metadata or {},
            created_at=datetime.now(timezone.utc),
        )
        saved_messages.append(msg)
        return msg

    mock_analyze.return_value = ConversationIntelligenceResponse(
        resolved_query="Refund rules",
        intents=[IntentType.REFUND_RETURN],
        retrieval_queries=[
            RetrievalQueryItem(intent=IntentType.REFUND_RETURN, query="refund rules")
        ],
    )
    mock_retrieve.return_value = RetrievalResponse(
        query="refund rules",
        strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
        results=[_make_chunk("c1")],
        execution_time_ms=4.0,
    )
    mock_schema.side_effect = LLMProviderUnavailableError("Groq 503 service unavailable")

    with (
        patch("app.conversation.pipeline.conversation_service.get_recent_messages", return_value=[]),
        patch("app.conversation.pipeline.conversation_service.save_message", side_effect=save_side_effect),
        pytest.raises(LLMProviderUnavailableError, match="Groq 503 service unavailable"),
    ):
        process_conversational_message(
            db=db,
            conversation_id=cid,
            request=ConversationalMessageRequest(message="Refund rules"),
        )

    assert len(saved_messages) == 1
    assert saved_messages[0].role == "customer"
    assert db.commit.call_count >= 1


@patch("app.orchestration.nodes.generate_from_retrieval")
@patch("app.orchestration.nodes.retrieve_chunks")
@patch("app.orchestration.nodes.conversation_intelligence_service.analyze")
@patch("app.generation.llm_service.llm_service.invoke_structured_schema")
def test_greeting_and_consecutive_turns_reset_refinement_state(
    mock_schema, mock_analyze, mock_retrieve, mock_generate
):
    graph = build_supportiq_graph()
    cid = str(uuid4())

    mock_analyze.side_effect = [
        ConversationIntelligenceResponse(
            resolved_query="Missing detail query",
            intents=[IntentType.GENERAL_SUPPORT],
            retrieval_queries=[
                RetrievalQueryItem(intent=IntentType.GENERAL_SUPPORT, query="missing detail")
            ],
        ),
        ConversationIntelligenceResponse(
            resolved_query="Hello!",
            intents=[IntentType.GREETING],
        ),
    ]
    mock_retrieve.side_effect = [
        RetrievalResponse(
            query="missing detail",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[],
            execution_time_ms=3.0,
        ),
        RetrievalResponse(
            query="refined detail",
            strategy=settings.DEFAULT_RETRIEVAL_STRATEGY,
            results=[_make_chunk("c1")],
            execution_time_ms=4.0,
        ),
    ]
    mock_schema.side_effect = _schema_side_effect(
        eval_outputs=[
            StructuredContextEvaluationOutput(
                evidence_status="sufficient",
                reason="Found after refinement.",
            )
        ],
        refine_outputs=[
            StructuredQueryRefinementOutput(
                refined_queries=[
                    RetrievalQueryItem(intent=IntentType.GENERAL_SUPPORT, query="refined detail")
                ]
            )
        ],
    )
    mock_generate.return_value = _make_rag_result(query="Missing detail query")

    turn_1 = invoke_supportiq_graph(
        conversation_id=cid,
        customer_message="Missing detail query",
        db=MagicMock(),
        graph=graph,
    )
    turn_2 = invoke_supportiq_graph(
        conversation_id=cid,
        customer_message="Hello!",
        db=MagicMock(),
        graph=graph,
    )

    assert turn_1["retrieval_refinement_count"] == 1
    assert turn_1["retrieval_attempts"] == 2

    assert [t["node"] for t in turn_2["execution_trace"]] == [
        "intelligence",
        "direct_response",
        "finalize_output",
    ]
    assert turn_2["retrieval_refinement_count"] == 0
    assert turn_2["refinement_queries"] == []
    assert turn_2["evidence_status"] == "pending"