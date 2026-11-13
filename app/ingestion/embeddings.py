from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from app.core.config import settings

class EmbeddingService:
    _instance = None
    _model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(EmbeddingService, cls).__new__(cls)
        return cls._instance

    def _get_model(self):
        if self._model is None:
            self._model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
        return self._model

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        model = self._get_model()
        embeddings = model.encode(
            texts,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True
        )

        if isinstance(embeddings, np.ndarray):
            embeddings = embeddings.tolist()

        if len(embeddings) != len(texts):
            raise ValueError(f"Generated {len(embeddings)} embeddings for {len(texts)} chunks.")

        for i, emb in enumerate(embeddings):
            if len(emb) != settings.EMBEDDING_DIMENSION:
                raise ValueError(
                    f"Dimension mismatch at index {i}: expected {settings.EMBEDDING_DIMENSION}, got {len(emb)}"
                )

        return embeddings

embedding_service = EmbeddingService()