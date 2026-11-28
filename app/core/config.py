from typing import Set, Literal, Optional
from pydantic import model_validator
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
    RERANKER_FALLBACK_DENSE_THRESHOLD = None
    FINAL_TOP_K: int = 5
    DEFAULT_RETRIEVAL_STRATEGY: Literal["dense_vector", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        extra="ignore"
    )

    @property
    def MAX_FILE_BYTES(self) -> int:
        return self.MAX_FILE_SIZE_MB * 1024 * 1024

    @model_validator(mode='after')
    def validate_chunking(self):
        if self.CHUNK_OVERLAP < 0:
            raise ValueError("CHUNK_OVERLAP must be >= 0")
        if self.CHUNK_SIZE <= self.CHUNK_OVERLAP:
            raise ValueError("CHUNK_SIZE must be strictly greater than CHUNK_OVERLAP")
        return self

settings = Settings()