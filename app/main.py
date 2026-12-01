import logging
from uuid import uuid4
from fastapi import FastAPI, UploadFile, File, HTTPException, status, Depends
from sqlalchemy.orm import Session
from sqlalchemy import text
from pydantic import BaseModel
from app.core.config import settings
from app.db.session import get_db
from app.services.knowledge_service import knowledge_service
from app.ingestion.loader import DocumentExtractionError
from app.retrieval.schemas import RetrievalQuery, RetrievalResponse
from app.generation import (
    GenerationRequest,
    RAGQueryResponse,
    generate_rag_response,
    resolve_and_clean_citations,
    LLMConfigurationError,
    LLMGenerationError,
    LLMInvalidRequestError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMTimeoutError,
)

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


@app.post(
    f"{settings.API_V1_STR}/rag/query",
    response_model=RAGQueryResponse,
    status_code=status.HTTP_200_OK
)
def rag_query(request: GenerationRequest, db: Session = Depends(get_db)):
    request_id = str(uuid4())
    timings: dict[str, float] = {}

    try:
        result = generate_rag_response(
            db=db,
            request=request,
            timings_out=timings,
        )
    except LLMRateLimitError:
        logger.warning("RAG request rate limited (request_id=%s, timings=%s)", request_id, timings)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Service is temporarily rate limited. Please retry shortly."
        )
    except LLMProviderUnavailableError:
        logger.error("RAG LLM provider unavailable (request_id=%s, timings=%s)", request_id, timings)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Generation service is temporarily unavailable."
        )
    except LLMTimeoutError:
        logger.error("RAG LLM request timed out (request_id=%s, timings=%s)", request_id, timings)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Response generation timed out. Please try again."
        )
    except (LLMGenerationError, LLMInvalidRequestError):
        logger.error("RAG invalid provider response (request_id=%s, timings=%s)", request_id, timings)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to generate a valid response from the language model."
        )
    except LLMConfigurationError:
        logger.error("RAG LLM configuration failure (request_id=%s)", request_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal generation service configuration error."
        )
    except Exception:
        logger.error(
            "Unexpected RAG pipeline failure (request_id=%s, timings=%s)",
            request_id,
            timings,
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing your request."
        )

    cleaned_answer, cited_sources = resolve_and_clean_citations(result.answer, result.citation_map)
    model_name = result.llm_response.model_name if result.llm_response is not None else None
    token_usage = (
        {
            "input_tokens": result.llm_response.input_tokens,
            "output_tokens": result.llm_response.output_tokens,
            "total_tokens": result.llm_response.total_tokens,
        }
        if result.llm_response is not None
        else None
    )

    logger.info(
        "RAG query completed (request_id=%s, has_context=%s, llm_called=%s, citations=%d, tokens=%s, timings=%s)",
        request_id,
        result.has_context,
        result.llm_called,
        len(cited_sources),
        token_usage,
        timings,
    )

    return RAGQueryResponse(
        request_id=request_id,
        query=result.query,
        answer=cleaned_answer,
        has_context=result.has_context,
        citations=cited_sources,
        model_name=model_name,
        prompt_version=result.prompt_version,
        execution_time_ms=result.execution_time_ms,
    )