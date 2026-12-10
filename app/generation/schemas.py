from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator
from app.retrieval.schemas import RetrievalResponse

class AnswerabilityStatus(str, Enum):
    """Predefined answerability classifications for single-turn RAG generation."""

    ANSWERABLE = "answerable"
    PARTIALLY_ANSWERABLE = "partially_answerable"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    OUT_OF_DOMAIN = "out_of_domain"
    CONFLICTING_INFORMATION = "conflicting_information"
    CLARIFICATION_REQUIRED = "clarification_required"

class StructuredGenerationOutput(BaseModel):
    """Schema enforced on the LLM's structured JSON response."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(
        ...,
        description="Customer-facing grounded answer using canonical inline citations such as [S1]",
    )
    citation_ids: List[str] = Field(
        ...,
        description="Required list of source citation IDs (e.g., ['S1', 'S2']) used in the answer; pass [] if none used",
    )
    answerability_status: AnswerabilityStatus = Field(
        ...,
        description="Classification of how reliably the retrieved context answers the customer's question",
    )
    unanswered_aspects: List[str] = Field(
        ...,
        description="Specific parts of the customer's question not covered by the retrieved context; pass [] if fully answered or not applicable",
    )
    clarification_question: Optional[str] = Field(
        ...,
        description="Focused follow-up question when answerability_status is clarification_required; null otherwise",
    )
    escalation_recommended: bool = Field(
        ...,
        description="Whether human support escalation is recommended (e.g., unresolved policy conflicts or missing critical support info)",
    )

    @field_validator("answer")
    @classmethod
    def validate_answer_non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Structured generation answer cannot be empty.")
        return value.strip()

class ResponseValidationResult(BaseModel):
    """Internal validation outcome for a structured generation output."""

    is_valid: bool = Field(..., description="Whether the response passed runtime validation")
    errors: List[str] = Field(
        default_factory=list,
        description="Specific validation failure descriptions when is_valid is False",
    )

class LLMResponse(BaseModel):
    content: str = Field(..., description="Generated text returned by the LLM")
    model_name: str = Field(..., description="Model identifier used for generation")
    provider: str = Field(default="groq", description="LLM provider name")
    input_tokens: Optional[int] = Field(default=None, description="Prompt tokens sent to the model")
    output_tokens: Optional[int] = Field(default=None, description="Completion tokens generated")
    total_tokens: Optional[int] = Field(default=None, description="Total tokens consumed")
    execution_time_ms: float = Field(..., description="End-to-end inference latency including retries")
    finish_reason: Optional[str] = Field(default=None, description="Stop/finish reason reported by provider")

class StructuredLLMResponse(BaseModel):
    """Internal inference result pairing parsed structured output with raw LLM metadata."""

    parsed_output: StructuredGenerationOutput = Field(
        ...,
        description="Validated structured response object parsed from LLM output",
    )
    raw_content: str = Field(
        default="",
        description="Raw serialized content returned by the provider for debugging/evaluation",
    )
    model_name: str = Field(..., description="Model identifier used for generation")
    provider: str = Field(default="groq", description="LLM provider name")
    input_tokens: Optional[int] = Field(default=None, description="Prompt tokens sent to the model")
    output_tokens: Optional[int] = Field(default=None, description="Completion tokens generated")
    total_tokens: Optional[int] = Field(default=None, description="Total tokens consumed")
    execution_time_ms: float = Field(..., description="End-to-end inference latency including retries")
    finish_reason: Optional[str] = Field(default=None, description="Stop/finish reason reported by provider")

class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., description="Original customer question")
    metadata_filters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional metadata filters to scope knowledge retrieval",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query cannot be empty or contain only whitespace.")
        return value

class RetrievalScores(BaseModel):
    similarity_score: Optional[float] = None
    keyword_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None

class DuplicateSourceReference(BaseModel):
    chunk_id: str
    document_id: int
    filename: Optional[str] = None
    page_number: Optional[int] = None
    chunk_index: Optional[int] = None
    heading_path: List[str] = Field(default_factory=list)
    retrieval_scores: RetrievalScores

class SourceMappingEntry(BaseModel):
    citation_id: str = Field(..., description="Request-scoped citation identifier (e.g., S1, S2)")
    chunk_id: str = Field(..., description="Database chunk identifier")
    document_id: int = Field(..., description="Database parent document identifier")
    filename: Optional[str] = Field(default=None, description="Human-readable source filename")
    page_number: Optional[int] = Field(default=None, description="Source page number if available")
    chunk_index: Optional[int] = Field(default=None, description="Original sequential index in document")
    heading_path: List[str] = Field(default_factory=list, description="Hierarchical section headings")
    retrieval_scores: RetrievalScores = Field(..., description="Internal retrieval and reranking scores")
    duplicate_sources: List[DuplicateSourceReference] = Field(
        default_factory=list,
        description="Provenance records for deduplicated identical chunks",
    )

class ContextBuildResult(BaseModel):
    formatted_context: str = Field(
        default="",
        description="Structured, citation-tagged evidence block ready for prompt injection",
    )
    citation_map: Dict[str, SourceMappingEntry] = Field(
        default_factory=dict,
        description="Mapping from citation ID (S1, S2, ...) to internal source metadata",
    )
    original_chunk_count: int = Field(..., ge=0, description="Total chunks received from retrieval")
    included_chunk_count: int = Field(..., ge=0, description="Unique non-empty chunks retained in context")
    removed_duplicate_count: int = Field(..., ge=0, description="Exact duplicate chunks deduplicated")
    excluded_due_to_budget_count: int = Field(
        default=0,
        ge=0,
        description="Unique non-empty chunks skipped because they exceeded the remaining token budget",
    )
    context_token_budget: int = Field(
        default=0,
        ge=0,
        description="Maximum permitted estimated tokens for retrieved evidence in this request",
    )
    estimated_context_tokens: int = Field(
        default=0,
        ge=0,
        description="Estimated o200k_base tokens in the final escaped formatted context",
    )
    execution_time_ms: float = Field(..., ge=0.0, description="Context construction latency in milliseconds")

    @computed_field
    @property
    def has_context(self) -> bool:
        return self.included_chunk_count > 0

class GenerationRetrievalResult(BaseModel):
    retrieval_response: RetrievalResponse = Field(
        ...,
        description="Complete, unmodified output from the Phase 2 retrieval pipeline",
    )
    context_result: ContextBuildResult = Field(
        ...,
        description="Structured, deduplicated context and citation mapping built from retrieved chunks",
    )

    @computed_field
    @property
    def has_context(self) -> bool:
        return self.context_result.has_context

# ---------------------------------------------------------------------------
# Public API Response Schemas
# ---------------------------------------------------------------------------

class CitedSource(BaseModel):
    citation_id: str = Field(..., description="Citation identifier referenced in the answer (e.g., S1)")
    filename: Optional[str] = Field(default=None, description="Human-readable source document name")
    document_id: int = Field(..., description="Parent document identifier")
    chunk_id: str = Field(..., description="Source chunk identifier")
    page_number: Optional[int] = Field(default=None, description="Source page number if available")
    heading_path: List[str] = Field(default_factory=list, description="Section heading path if available")

class RAGGenerationResult(BaseModel):
    query: str = Field(..., description="Original customer question")
    answer: str = Field(..., description="Customer-facing grounded response or safe fallback")
    citation_ids: List[str] = Field(
        default_factory=list,
        description="Deduplicated structured citation IDs returned by the LLM",
    )
    cited_sources: List[CitedSource] = Field(
        default_factory=list,
        description="Resolved source references matching the structured citation IDs",
    )
    answerability_status: AnswerabilityStatus = Field(
        ...,
        description="Answerability classification for the customer query given the retrieved context",
    )
    unanswered_aspects: List[str] = Field(
        default_factory=list,
        description="Specific sub-questions or aspects not covered in the retrieved evidence",
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="Focused clarifying question when additional customer details are required",
    )
    escalation_recommended: bool = Field(
        default=False,
        description="Advisory flag indicating whether human agent escalation is recommended",
    )
    prompt_version: str = Field(..., description="Prompt template version used for generation")
    has_context: bool = Field(..., description="Whether usable context chunks were available")
    llm_called: bool = Field(..., description="Whether the generation LLM was invoked")
    generation_attempts: int = Field(
        default=0,
        ge=0,
        description="Number of logical LLM generation calls executed (0 when bypassed, 1 normal, max 2 with corrective retry)",
    )
    validation_result: Optional[ResponseValidationResult] = Field(
        default=None,
        description="Internal validation result for the accepted generation output",
    )
    citation_map: Dict[str, SourceMappingEntry] = Field(
        default_factory=dict,
        description="Internal citation ID to source metadata mapping",
    )
    retrieval_response: RetrievalResponse = Field(
        ...,
        description="Preserved Phase 2 retrieval output",
    )
    context_result: ContextBuildResult = Field(
        ...,
        description="Preserved structured context build output",
    )
    llm_response: Optional[StructuredLLMResponse] = Field(
        default=None,
        description="Internal structured LLM inference metadata when LLM was invoked",
    )
    execution_time_ms: float = Field(..., ge=0.0, description="Total end-to-end RAG latency in milliseconds")

class RAGQueryResponse(BaseModel):
    request_id: str = Field(..., description="Unique request tracking identifier")
    query: str = Field(..., description="Original customer question")
    answer: str = Field(..., description="Generated answer or safe fallback response")
    has_context: bool = Field(..., description="Whether usable knowledge base evidence was found")
    citations: List[CitedSource] = Field(
        default_factory=list,
        description="Source references extracted from the generated answer and resolved against the citation map.",
    )
    answerability_status: AnswerabilityStatus = Field(
        ...,
        description="Classification indicating whether the question was answered, partially answered, or abstained",
    )
    unanswered_aspects: List[str] = Field(
        default_factory=list,
        description="Unanswered parts of the query when evidence is incomplete",
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="Clarifying question when customer details are required to determine the applicable rule",
    )
    escalation_recommended: bool = Field(
        default=False,
        description="Advisory flag indicating whether human support escalation is recommended",
    )
    model_name: Optional[str] = Field(
        default=None,
        description="Generation model used, or null if LLM invocation was bypassed",
    )
    prompt_version: str = Field(..., description="Prompt template version used")
    execution_time_ms: float = Field(..., ge=0.0, description="Total end-to-end RAG latency in milliseconds")