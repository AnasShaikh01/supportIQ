import logging
from typing import Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from app.ingestion.loader import extract_text
from app.ingestion.processor import process_extracted_document
from app.ingestion.embeddings import embedding_service
from app.ingestion.vector_store import vector_store

logger = logging.getLogger(__name__)

class IngestionError(Exception):
    pass

def run_ingestion_pipeline(db: Session, filename: str, file_bytes: bytes) -> Dict[str, Any]:
    doc_data = extract_text(filename, file_bytes)
    doc_id = doc_data["file_hash"]

    if vector_store.document_exists(db, doc_id):
        return {
            "document_id": doc_id,
            "filename": filename,
            "status": "already_exists",
            "chunks_ingested": vector_store.get_document_chunk_count(db, doc_id),
            "is_duplicate": True
        }

    chunks = process_extracted_document(doc_data)
    if not chunks:
        raise IngestionError(f"Document '{filename}' produced zero valid chunks.")

    texts = [c["text"] for c in chunks]
    embeddings = embedding_service.generate_embeddings(texts)

    try:
        vector_store.insert_document_with_chunks(
            db=db, doc_data=doc_data, chunks=chunks, embeddings=embeddings
        )
        db.commit()
        return {
            "document_id": doc_id,
            "filename": filename,
            "status": "success",
            "chunks_ingested": len(chunks),
            "is_duplicate": False
        }
    except IntegrityError:
        # Revert the failed insert to clear the transaction state
        db.rollback()
        # Querying chunk count naturally executes in a fresh, clean transaction
        return {
            "document_id": doc_id,
            "filename": filename,
            "status": "already_exists",
            "chunks_ingested": vector_store.get_document_chunk_count(db, doc_id),
            "is_duplicate": True
        }
    except Exception as e:
        db.rollback()
        logger.error(f"Ingestion transaction failed for {filename}: {str(e)}")
        raise IngestionError(f"Pipeline failed: {str(e)}") from e