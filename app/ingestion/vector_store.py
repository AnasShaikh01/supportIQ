from typing import List, Dict, Any
from sqlalchemy import select, func, delete
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from app.db.models import Document, DocumentChunk

class DuplicateDocumentError(Exception):
    pass

class PostgresVectorStore:
    def document_exists(self, db: Session, file_hash: str) -> bool:
        result = db.execute(select(Document.id).where(Document.file_hash == file_hash))
        return result.first() is not None
        
    def get_document_chunk_count(self, db: Session, file_hash: str) -> int:
        result = db.execute(
            select(func.count(DocumentChunk.id))
            .join(Document)
            .where(Document.file_hash == file_hash)
        )
        return result.scalar() or 0

    def insert_document_with_chunks(
        self, 
        db: Session, 
        doc_data: Dict[str, Any], 
        chunks: List[Dict[str, Any]], 
        embeddings: List[List[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"Length mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings.")

        db_doc = Document(
            filename=doc_data["filename"],
            file_hash=doc_data["file_hash"],
            file_ext=doc_data["file_ext"],
            status="completed"
        )
        db.add(db_doc)
        
        try:
            db.flush()
        except IntegrityError as e:
            raise DuplicateDocumentError("Document already exists.") from e

        db_chunks = []
        for chunk, emb in zip(chunks, embeddings):
            db_chunks.append(DocumentChunk(
                id=chunk["chunk_id"],
                document_id=db_doc.id,
                chunk_index=chunk["metadata"]["chunk_index"],
                content=chunk["text"],
                embedding=emb,
                metadata_=chunk["metadata"],
                chunk_hash=chunk["metadata"]["chunk_hash"]
            ))
            
        db.add_all(db_chunks)
        db.flush()

    def delete_document_chunks(self, db: Session, document_id: str) -> None:
        """Deletes a document and its chunks through ON DELETE CASCADE."""
        db.execute(delete(Document).where(Document.file_hash == document_id))
        db.commit()

vector_store = PostgresVectorStore()