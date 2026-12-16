import logging
import time
from typing import Dict, List, Optional, Sequence
from pydantic import ValidationError
from app.conversation.prompts import (
    INTELLIGENCE_PROMPT_VERSION,
    build_intelligence_messages,
)
from app.conversation.schemas import (
    ConversationIntelligenceResponse,
    NON_RETRIEVAL_INTENTS,
    StructuredIntelligenceOutput,
)
from app.core.config import settings
from app.db.models import Message
from app.generation.exceptions import LLMGenerationError
from app.generation.llm_service import llm_service

logger = logging.getLogger(__name__)


class ConversationIntelligenceService:
    def analyze(
        self,
        query: str,
        history: Optional[Sequence[Message]] = None,
        timings_out: Optional[Dict[str, float]] = None,
    ) -> ConversationIntelligenceResponse:
        if not query or not query.strip():
            raise ValueError("Customer query cannot be empty.")

        start_time = time.perf_counter()
        timings: Dict[str, float] = timings_out if timings_out is not None else {}

        bounded_history: List[Message] = list(history) if history else []

        messages = build_intelligence_messages(
            query=query,
            history=bounded_history,
            timings_out=timings,
        )

        llm_timings: Dict[str, float] = {}
        (
            parsed_obj,
            _raw_content,
            input_tokens,
            output_tokens,
            total_tokens,
            finish_reason,
            llm_ms,
        ) = llm_service.invoke_structured_schema(
            messages=messages,
            schema_cls=StructuredIntelligenceOutput,
            timings_out=llm_timings,
            operation_name="conversation_intelligence",
        )
        timings["intelligence_llm_ms"] = llm_ms

        if isinstance(parsed_obj, StructuredIntelligenceOutput):
            validated = parsed_obj
        else:
            try:
                validated = StructuredIntelligenceOutput.model_validate(parsed_obj)
            except ValidationError as exc:
                logger.error(
                    "Conversation intelligence schema validation failed (model=%s, latency=%.2f ms, finish_reason=%s)",
                    settings.LLM_MODEL_NAME,
                    llm_ms,
                    finish_reason,
                    exc_info=True,
                )
                raise LLMGenerationError(
                    "LLM intelligence output failed schema validation."
                ) from exc

        has_actionable_intent = any(
            intent not in NON_RETRIEVAL_INTENTS for intent in validated.intents
        )

        if validated.requires_clarification:
            retrieval_queries = []
        elif not has_actionable_intent:
            retrieval_queries = []
        else:
            if not validated.retrieval_queries:
                logger.error(
                    "Intelligence output missing retrieval queries for actionable intents (model=%s, intents=%s)",
                    settings.LLM_MODEL_NAME,
                    [i.value for i in validated.intents],
                )
                raise LLMGenerationError(
                    "Conversation intelligence returned no retrieval queries for actionable support intents."
                )
            retrieval_queries = validated.retrieval_queries

        entities_dict: Dict[str, str] = {}
        for item in validated.entities:
            entities_dict[item.name] = item.value

        total_ms = round((time.perf_counter() - start_time) * 1000, 2)
        timings["intelligence_total_ms"] = total_ms

        logger.info(
            "Conversation intelligence completed (prompt_version=%s, model=%s, intents=%s, entities=%d, retrieval_queries=%d, requires_clarification=%s, input_tokens=%s, output_tokens=%s, total_tokens=%s, total_ms=%.2f)",
            INTELLIGENCE_PROMPT_VERSION,
            settings.LLM_MODEL_NAME,
            [i.value for i in validated.intents],
            len(entities_dict),
            len(retrieval_queries),
            validated.requires_clarification,
            input_tokens,
            output_tokens,
            total_tokens,
            total_ms,
        )

        return ConversationIntelligenceResponse(
            resolved_query=validated.resolved_query,
            intents=validated.intents,
            entities=entities_dict,
            retrieval_queries=retrieval_queries,
            requires_clarification=validated.requires_clarification,
            clarification_question=validated.clarification_question,
        )


conversation_intelligence_service = ConversationIntelligenceService()