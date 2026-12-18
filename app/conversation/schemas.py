from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from app.generation.schemas import AnswerabilityStatus, CitedSource


class ConversationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Optional[str] = Field(
        default=None,
        max_length=255,
        description="Optional human-readable title for the conversation",
    )

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None


class ConversationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    conversation_id: UUID
    role: Literal["customer", "assistant"]
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict, validation_alias="metadata_")
    created_at: datetime


class ConversationalMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., description="Customer message content")
    metadata_filters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional knowledge-base metadata filters",
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Message cannot be empty or contain only whitespace.")
        return value


class ConversationalMessageResponse(BaseModel):
    conversation_id: UUID = Field(..., description="Conversation identifier")
    message_id: int = Field(..., description="Persisted assistant message identifier")
    answer: str = Field(..., description="Customer-facing support response")
    intents: List["IntentType"] = Field(
        default_factory=list,
        description="Identified customer intents for this turn",
    )
    answerability_status: AnswerabilityStatus = Field(
        ...,
        description="Answerability classification for the response",
    )
    citations: List[CitedSource] = Field(
        default_factory=list,
        description="Supporting knowledge-base source citations",
    )
    unanswered_aspects: List[str] = Field(
        default_factory=list,
        description="Unanswered parts of the customer's request",
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="Clarifying question when additional information is needed",
    )
    escalation_recommended: bool = Field(
        default=False,
        description="Whether human support escalation is recommended",
    )
    execution_time_ms: float = Field(..., ge=0.0, description="End-to-end processing latency in ms")


class IntentType(str, Enum):
    REFUND_RETURN = "refund_return"
    ORDER_SHIPPING = "order_shipping"
    SUBSCRIPTION_BILLING = "subscription_billing"
    ACCOUNT_ACCESS = "account_access"
    TECHNICAL_SUPPORT = "technical_support"
    DATA_PRIVACY = "data_privacy"
    HUMAN_SUPPORT = "human_support"
    GENERAL_SUPPORT = "general_support"
    CONTEXT_ONLY = "context_only"
    GREETING = "greeting"
    OUT_OF_DOMAIN = "out_of_domain"
    UNKNOWN = "unknown"


NON_RETRIEVAL_INTENTS = frozenset(
    {
        IntentType.CONTEXT_ONLY,
        IntentType.GREETING,
        IntentType.OUT_OF_DOMAIN,
        IntentType.HUMAN_SUPPORT,
        IntentType.UNKNOWN,
    }
)


class ExtractedEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        ...,
        description="Normalized snake_case entity name (e.g., order_id, payment_method, subscription_plan)",
    )
    value: str = Field(
        ...,
        description="Entity value explicitly provided by the customer",
    )

    @field_validator("name", "value")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Entity name and value cannot be empty.")
        return cleaned


class RetrievalQueryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: IntentType = Field(..., description="Customer intent associated with this retrieval query")
    query: str = Field(
        ...,
        description="Standalone, context-resolved search query for knowledge base retrieval",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Retrieval query cannot be empty.")
        return cleaned


class StructuredIntelligenceOutput(BaseModel):
    """Strict JSON-schema-compatible output structure returned by the intelligence LLM call."""

    model_config = ConfigDict(extra="forbid")

    resolved_query: str = Field(
        ...,
        description="Customer query with contextual references resolved, or original query if already clear",
    )
    intents: List[IntentType] = Field(
        ...,
        description="One or more identified customer intents in order of appearance",
    )
    entities: List[ExtractedEntity] = Field(
        ...,
        description="Relevant customer-provided entities; pass [] if none",
    )
    retrieval_queries: List[RetrievalQueryItem] = Field(
        ...,
        description="Standalone retrieval queries (max 3) mapped to intents; pass [] when retrieval is unnecessary",
    )
    requires_clarification: bool = Field(
        ...,
        description="True only when an ambiguous reference or unclear intent prevents safe retrieval",
    )
    clarification_question: Optional[str] = Field(
        ...,
        description="Single concise clarifying question when requires_clarification is true; null otherwise",
    )

    @model_validator(mode="before")
    @classmethod
    def strip_non_retrieval_intent_queries(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        raw_queries = data.get("retrieval_queries")
        if not isinstance(raw_queries, list):
            return data

        non_retrieval_values = {intent.value for intent in NON_RETRIEVAL_INTENTS}
        filtered_queries = []
        for item in raw_queries:
            intent_val = item.get("intent") if isinstance(item, dict) else getattr(item, "intent", None)
            if isinstance(intent_val, IntentType):
                is_non_retrieval = intent_val in NON_RETRIEVAL_INTENTS
            elif isinstance(intent_val, str):
                is_non_retrieval = intent_val in non_retrieval_values
            else:
                is_non_retrieval = False

            if not is_non_retrieval:
                filtered_queries.append(item)

        normalized = dict(data)
        normalized["retrieval_queries"] = filtered_queries
        return normalized

    @field_validator("resolved_query")
    @classmethod
    def validate_resolved_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("resolved_query cannot be empty.")
        return cleaned

    @model_validator(mode="after")
    def validate_consistency(self):
        if not self.intents:
            raise ValueError("At least one intent must be identified.")

        deduped_intents: List[IntentType] = []
        for intent in self.intents:
            if intent not in deduped_intents:
                deduped_intents.append(intent)
        self.intents = deduped_intents

        if len(self.retrieval_queries) > 3:
            raise ValueError("retrieval_queries cannot exceed 3 items.")

        identified_set = set(self.intents)
        for item in self.retrieval_queries:
            if item.intent not in identified_set:
                raise ValueError(
                    f"Retrieval query intent '{item.intent.value}' is not present in identified intents."
                )
            if item.intent in NON_RETRIEVAL_INTENTS:
                raise ValueError(
                    f"Non-retrieval intent '{item.intent.value}' cannot have a retrieval query."
                )

        if self.requires_clarification:
            if not self.clarification_question or not self.clarification_question.strip():
                raise ValueError(
                    "clarification_question is required when requires_clarification is True."
                )
            self.clarification_question = self.clarification_question.strip()
            if self.retrieval_queries:
                raise ValueError(
                    "retrieval_queries must be empty when requires_clarification is True."
                )
        else:
            self.clarification_question = None

        return self


class ConversationIntelligenceResponse(BaseModel):
    """Normalized conversation intelligence output consumed by downstream orchestration."""

    resolved_query: str
    intents: List[IntentType]
    entities: Dict[str, str] = Field(default_factory=dict)
    retrieval_queries: List[RetrievalQueryItem] = Field(default_factory=list)
    requires_clarification: bool = False
    clarification_question: Optional[str] = None