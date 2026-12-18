from typing import Literal, Optional, Set
from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "SupportIQ Knowledge Base"
    API_V1_STR: str = "/api/v1"
    DATABASE_URL: str = "postgresql+psycopg://postgres:password@localhost:5432/supportiq"

    SUPPORTED_EXTENSIONS: Set[str] = {".pdf", ".md", ".txt"}
    MAX_FILE_SIZE_MB: int = 15

    CHUNK_SIZE: int = 400
    CHUNK_OVERLAP: int = 60

    EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIMENSION: int = 384
    EMBEDDING_BATCH_SIZE: int = 32

    DENSE_CANDIDATE_THRESHOLD: float = 0.60
    DENSE_CANDIDATE_LIMIT: int = 15
    KEYWORD_CANDIDATE_LIMIT: int = 15
    FUSION_CANDIDATE_LIMIT: int = 15
    RRF_K: int = 60

    RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANKER_THRESHOLD: float = -8.0
    RERANKER_FALLBACK_DENSE_THRESHOLD: Optional[float] = None
    FINAL_TOP_K: int = 5
    DEFAULT_RETRIEVAL_STRATEGY: Literal["dense_vector", "hybrid", "hybrid_rerank"] = "hybrid_rerank"

    GROQ_API_KEY: Optional[SecretStr] = None
    LLM_MODEL_NAME: str = "openai/gpt-oss-120b"
    LLM_TEMPERATURE: float = 0.1
    LLM_MAX_TOKENS: int = 1024
    LLM_TIMEOUT: float = 30.0
    LLM_MAX_RETRIES: int = 2
    LLM_CONTEXT_WINDOW: int = 131_072
    MAX_CONTEXT_TOKENS: int = 3_000
    TOKEN_SAFETY_MARGIN: int = 256

    MAX_RECENT_MESSAGES: int = 10
    CONVERSATION_HISTORY_TOKEN_BUDGET: int = 1500

    # Phase 5: LangGraph Agentic Orchestration & Checkpointing Settings
    MAX_RETRIEVAL_REFINEMENTS: int = 1
    MAX_GENERATION_CORRECTIONS: int = 1  # Matches Phase 4 MAX_GENERATION_ATTEMPTS = 2 (1 initial + 1 retry)
    GRAPH_RECURSION_LIMIT: int = 40
    ORCHESTRATION_DIAGNOSTICS_ENABLED: bool = True
    ORCHESTRATION_DEBUG_LOGGING: bool = False
    GRAPH_CHECKPOINT_ENABLED: bool = True
    GRAPH_CHECKPOINT_DB_URL: Optional[str] = None

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        extra="ignore"
    )

    @property
    def MAX_FILE_BYTES(self) -> int:
        return self.MAX_FILE_SIZE_MB * 1024 * 1024

    @property
    def resolved_checkpoint_db_url(self) -> str:
        raw_url = (
            self.GRAPH_CHECKPOINT_DB_URL.strip()
            if isinstance(self.GRAPH_CHECKPOINT_DB_URL, str) and self.GRAPH_CHECKPOINT_DB_URL.strip()
            else self.DATABASE_URL.strip()
        )
        if raw_url.startswith("postgresql+psycopg://"):
            return "postgresql://" + raw_url[len("postgresql+psycopg://"):]
        if raw_url.startswith("postgres://"):
            return "postgresql://" + raw_url[len("postgres://"):]
        return raw_url

    @model_validator(mode="after")
    def validate_chunking(self):
        if self.CHUNK_OVERLAP < 0:
            raise ValueError("CHUNK_OVERLAP must be >= 0")
        if self.CHUNK_SIZE <= self.CHUNK_OVERLAP:
            raise ValueError("CHUNK_SIZE must be strictly greater than CHUNK_OVERLAP")
        return self

    @model_validator(mode="after")
    def validate_llm_settings(self):
        if not self.LLM_MODEL_NAME or not self.LLM_MODEL_NAME.strip():
            raise ValueError("LLM_MODEL_NAME cannot be empty")
        if not (0.0 <= self.LLM_TEMPERATURE <= 2.0):
            raise ValueError("LLM_TEMPERATURE must be between 0.0 and 2.0")
        if self.LLM_MAX_TOKENS <= 0:
            raise ValueError("LLM_MAX_TOKENS must be strictly greater than 0")
        if self.LLM_TIMEOUT <= 0:
            raise ValueError("LLM_TIMEOUT must be strictly greater than 0")
        if self.LLM_MAX_RETRIES < 0:
            raise ValueError("LLM_MAX_RETRIES must be >= 0")
        if self.LLM_CONTEXT_WINDOW <= 0:
            raise ValueError("LLM_CONTEXT_WINDOW must be strictly greater than 0")
        if self.MAX_CONTEXT_TOKENS <= 0:
            raise ValueError("MAX_CONTEXT_TOKENS must be strictly greater than 0")
        if self.TOKEN_SAFETY_MARGIN < 0:
            raise ValueError("TOKEN_SAFETY_MARGIN must be >= 0")
        if self.MAX_CONTEXT_TOKENS > self.LLM_CONTEXT_WINDOW:
            raise ValueError("MAX_CONTEXT_TOKENS cannot exceed LLM_CONTEXT_WINDOW")
        if (self.LLM_MAX_TOKENS + self.TOKEN_SAFETY_MARGIN) >= self.LLM_CONTEXT_WINDOW:
            raise ValueError(
                "LLM_MAX_TOKENS + TOKEN_SAFETY_MARGIN must be strictly less than LLM_CONTEXT_WINDOW"
            )
        return self

    @model_validator(mode="after")
    def validate_conversation_settings(self):
        if self.MAX_RECENT_MESSAGES <= 0:
            raise ValueError("MAX_RECENT_MESSAGES must be strictly greater than 0")
        if self.CONVERSATION_HISTORY_TOKEN_BUDGET <= 0:
            raise ValueError("CONVERSATION_HISTORY_TOKEN_BUDGET must be strictly greater than 0")
        if self.CONVERSATION_HISTORY_TOKEN_BUDGET > self.LLM_CONTEXT_WINDOW:
            raise ValueError("CONVERSATION_HISTORY_TOKEN_BUDGET cannot exceed LLM_CONTEXT_WINDOW")
        return self

    @model_validator(mode="after")
    def validate_orchestration_settings(self):
        if self.MAX_RETRIEVAL_REFINEMENTS < 0:
            raise ValueError("MAX_RETRIEVAL_REFINEMENTS must be >= 0")
        if self.MAX_GENERATION_CORRECTIONS < 0:
            raise ValueError("MAX_GENERATION_CORRECTIONS must be >= 0")
        if self.GRAPH_RECURSION_LIMIT < 5:
            raise ValueError("GRAPH_RECURSION_LIMIT must be >= 5")
        return self


settings = Settings()