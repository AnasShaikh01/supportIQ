import time
from typing import List, Dict, Any, Optional
import torch
from sentence_transformers import CrossEncoder
from app.core.config import settings


class RerankerService:
    _instance = None
    _model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(RerankerService, cls).__new__(cls)
        return cls._instance

    def _get_model(self) -> CrossEncoder:
        if self._model is None:
            self._model = CrossEncoder(
                settings.RERANKER_MODEL_NAME,
                activation_fn=torch.nn.Identity(),
            )
        return self._model

    def warm_up(self) -> None:
        model = self._get_model()
        model.predict([("warm up query", "warm up document")], show_progress_bar=False, apply_softmax=False)

    def score_candidates(
        self,
        query_text: str,
        candidates: List[Dict[str, Any]],
        timings_out: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        t0 = time.perf_counter()

        if not candidates:
            if timings_out is not None:
                timings_out["reranking_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return []

        model = self._get_model()
        pairs = [(query_text, c["content"]) for c in candidates]
        scores = model.predict(pairs, show_progress_bar=False, apply_softmax=False)

        scored = []
        for candidate, score in zip(candidates, scores):
            updated = dict(candidate)
            updated["rerank_score"] = float(score)
            scored.append(updated)

        scored.sort(key=lambda x: x["rerank_score"], reverse=True)

        if timings_out is not None:
            timings_out["reranking_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        return scored

    def filter_candidates(
        self,
        scored_candidates: List[Dict[str, Any]],
        top_k: int = settings.FINAL_TOP_K,
        relevance_threshold: float = settings.RERANKER_THRESHOLD,
        fallback_dense_threshold: Optional[float] = settings.RERANKER_FALLBACK_DENSE_THRESHOLD,
        timings_out: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        t0 = time.perf_counter()

        retained = []
        for candidate in scored_candidates:
            rerank_score = candidate.get("rerank_score")
            if rerank_score is not None and rerank_score >= relevance_threshold:
                retained.append(candidate)
            elif (
                fallback_dense_threshold is not None
                and candidate.get("similarity_score") is not None
                and candidate["similarity_score"] >= fallback_dense_threshold
            ):
                retained.append(candidate)

        final_results = retained[:top_k]

        if timings_out is not None:
            timings_out["filtering_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        return final_results

    def rerank_and_filter(
        self,
        query_text: str,
        candidates: List[Dict[str, Any]],
        top_k: int = settings.FINAL_TOP_K,
        relevance_threshold: float = settings.RERANKER_THRESHOLD,
        fallback_dense_threshold: Optional[float] = settings.RERANKER_FALLBACK_DENSE_THRESHOLD,
        timings_out: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        scored = self.score_candidates(
            query_text=query_text,
            candidates=candidates,
            timings_out=timings_out,
        )
        return self.filter_candidates(
            scored_candidates=scored,
            top_k=top_k,
            relevance_threshold=relevance_threshold,
            fallback_dense_threshold=fallback_dense_threshold,
            timings_out=timings_out,
        )


reranker_service = RerankerService()