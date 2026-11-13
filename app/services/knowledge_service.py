from typing import Dict, Any
from sqlalchemy.orm import Session
from app.ingestion.pipeline import run_ingestion_pipeline

class KnowledgeService:
    @staticmethod
    def ingest_document(db: Session, filename: str, file_bytes: bytes) -> Dict[str, Any]:
        result = run_ingestion_pipeline(db, filename, file_bytes)
        return {
            "document_id": result["document_id"],
            "filename": result["filename"],
            "status": result["status"],
            "chunks_ingested": result["chunks_ingested"],
            "is_duplicate": result["is_duplicate"]
        }

knowledge_service = KnowledgeService()