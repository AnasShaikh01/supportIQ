from pydantic import BaseModel, Field, ConfigDict, field_validator
from typing import List, Dict, Any, Optional, Literal
from app.core.config import settings

RetrievalStrategy = Literal["dense_vector", "hybrid", "hybrid_rerank"]

class RetrievalQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    query: str = Field(..., description="The user's search query")
    strategy: RetrievalStrategy = Field(
        default=settings.DEFAULT_RETRIEVAL_STRATEGY,
        description="Retrieval strategy to execute"
    )
    top_k: int = Field(default=settings.FINAL_TOP_K, ge=1, le=settings.FUSION_CANDIDATE_LIMIT)
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    reranker_threshold: Optional[float] = Field(default=None, description="Provisional logit cutoff; calibrate via evaluation")
    metadata_filters: Optional[Dict[str, Any]] = Field(default=None)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query cannot be empty or contain only whitespace.")
        return value

class ChunkResult(BaseModel):
    chunk_id: str
    document_id: int
    content: str
    metadata: Dict[str, Any]
    similarity_score: Optional[float] = Field(default=None, description="Dense cosine similarity score")
    keyword_score: Optional[float] = Field(default=None, description="PostgreSQL FTS rank score")
    rrf_score: Optional[float] = Field(default=None, description="Reciprocal Rank Fusion score")
    rerank_score: Optional[float] = Field(default=None, description="Cross-Encoder logit relevance score")

class RetrievalResponse(BaseModel):
    query: str
    strategy: RetrievalStrategy
    results: List[ChunkResult]
    execution_time_ms: float = Field(..., ge=0.0)