import logging
from fastapi import FastAPI, UploadFile, File, HTTPException, status, Depends
from sqlalchemy.orm import Session
from sqlalchemy import text
from pydantic import BaseModel
from app.core.config import settings
from app.db.session import get_db
from app.services.knowledge_service import knowledge_service
from app.ingestion.loader import DocumentExtractionError
from app.retrieval.schemas import RetrievalQuery, RetrievalResponse

logger = logging.getLogger(__name__)
app = FastAPI(title=settings.PROJECT_NAME)

class IngestionResponse(BaseModel):
    document_id: str
    filename: str
    status: str
    chunks_ingested: int
    is_duplicate: bool

@app.get("/health", status_code=status.HTTP_200_OK)
def health_check(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
    except Exception as e:
        logger.error(f"Health check database failure: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection unavailable"
        )
    return {"status": "healthy", "service": settings.PROJECT_NAME, "database": "connected"}

@app.post(
    f"{settings.API_V1_STR}/ingest",
    response_model=IngestionResponse,
    status_code=status.HTTP_201_CREATED
)
def ingest_file(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename missing from upload."
        )

    file_bytes = bytearray()
    max_bytes = settings.MAX_FILE_BYTES
    
    try:
        for chunk in file.file:
            file_bytes.extend(chunk)
            if len(file_bytes) > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File exceeds maximum size of {settings.MAX_FILE_SIZE_MB}MB."
                )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File reading error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="Could not read uploaded file."
        )
    finally:
        file.file.close()

    try:
        return knowledge_service.ingest_document(db, file.filename, bytes(file_bytes))
    except ValueError as ve:
        # For ingestion, keeping ValueError as 400 since it mostly comes from validation
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except DocumentExtractionError as de:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(de))
    except Exception as e:
        logger.error(f"Ingestion API failure for {file.filename}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal ingestion failure. Please try again later."
        )

@app.post(
    f"{settings.API_V1_STR}/retrieve",
    response_model=RetrievalResponse,
    status_code=status.HTTP_200_OK
)
def retrieve_context(request: RetrievalQuery, db: Session = Depends(get_db)):
    try:
        return knowledge_service.retrieve_knowledge(db, request)
    except ValueError as ve:
        error_msg = str(ve).lower()
        # Distinguish client validation errors from internal ValueErrors
        if "query cannot be empty" in error_msg:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
        else:
            logger.error(f"Internal retrieval ValueError: {str(ve)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
                detail="Internal server error during retrieval processing."
            )
    except RuntimeError as re:
        logger.error(f"Retrieval system error: {str(re)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
            detail="Internal server error during retrieval."
        )
    except Exception as e:
        logger.error(f"Unexpected error during retrieval: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
            detail="An unexpected error occurred."
        )