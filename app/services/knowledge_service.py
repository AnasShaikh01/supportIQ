from typing import Dict, Any
from sqlalchemy.orm import Session
from app.ingestion.pipeline import run_ingestion_pipeline
from app.retrieval.retriever import retrieve_chunks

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
    
    @staticmethod
    def retrieve_knowledge(db: Session, request):
        return retrieve_chunks(db, request)

knowledge_service = KnowledgeService()