import logging
from contextlib import asynccontextmanager
from uuid import uuid4
from fastapi import FastAPI, UploadFile, File, HTTPException, status, Depends
from sqlalchemy.orm import Session
from sqlalchemy import text
from pydantic import BaseModel
from app.core.config import settings
from app.db.database import engine
from app.db.models import Base
from app.db.session import get_db
from app.conversation.routes import router as conversation_router
from app.orchestration.checkpoint import checkpoint_manager
from app.orchestration.graph import configure_graph_checkpointer
from app.services.knowledge_service import knowledge_service
from app.ingestion.loader import DocumentExtractionError
from app.retrieval.schemas import RetrievalQuery, RetrievalResponse
from app.generation import (
    GenerationRequest,
    RAGQueryResponse,
    generate_rag_response,
    LLMConfigurationError,
    LLMGenerationError,
    LLMInvalidRequestError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMTimeoutError,
)


def _configure_application_logging() -> None:
    """
    Ensure application loggers under the 'app' namespace emit INFO logs cleanly
    without duplicating handlers when running under Uvicorn.
    """
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    logging.getLogger("app").setLevel(logging.INFO)


_configure_application_logging()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        # Creates only missing tables without altering or dropping existing ones
        Base.metadata.create_all(bind=engine)
        saver = checkpoint_manager.startup()
        configure_graph_checkpointer(saver)
        yield
    finally:
        configure_graph_checkpointer(None)
        checkpoint_manager.shutdown()


app = FastAPI(title=settings.PROJECT_NAME, lifespan=lifespan)
app.include_router(conversation_router, prefix=settings.API_V1_STR)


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
        logger.error("Health check database failure: %s", type(e).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection unavailable",
        )
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "database": "connected",
        "checkpointing": "enabled" if checkpoint_manager.is_initialized else "disabled",
    }


@app.post(
    f"{settings.API_V1_STR}/ingest",
    response_model=IngestionResponse,
    status_code=status.HTTP_201_CREATED,
)
def ingest_file(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename missing from upload.",
        )

    file_bytes = bytearray()
    max_bytes = settings.MAX_FILE_BYTES

    try:
        for chunk in file.file:
            file_bytes.extend(chunk)
            if len(file_bytes) > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File exceeds maximum size of {settings.MAX_FILE_SIZE_MB}MB.",
                )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("File reading error: %s", type(e).__name__)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not read uploaded file.",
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
        logger.error("Ingestion API failure for %s: %s", file.filename, type(e).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal ingestion failure. Please try again later.",
        )


@app.post(
    f"{settings.API_V1_STR}/retrieve",
    response_model=RetrievalResponse,
    status_code=status.HTTP_200_OK,
)
def retrieve_context(request: RetrievalQuery, db: Session = Depends(get_db)):
    try:
        return knowledge_service.retrieve_knowledge(db, request)
    except ValueError as ve:
        error_msg = str(ve).lower()
        if "query cannot be empty" in error_msg:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
        logger.error("Internal retrieval ValueError: %s", type(ve).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during retrieval processing.",
        )
    except RuntimeError as re:
        logger.error("Retrieval system error: %s", type(re).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during retrieval.",
        )
    except Exception as e:
        logger.error("Unexpected error during retrieval: %s", type(e).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred.",
        )


@app.post(
    f"{settings.API_V1_STR}/rag/query",
    response_model=RAGQueryResponse,
    status_code=status.HTTP_200_OK,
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
        logger.warning(
            "RAG API error (request_id=%s, status=429, error=LLMRateLimitError, timings=%s)",
            request_id,
            timings,
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Service is temporarily rate limited. Please retry shortly.",
        )
    except LLMProviderUnavailableError:
        logger.error(
            "RAG API error (request_id=%s, status=503, error=LLMProviderUnavailableError, timings=%s)",
            request_id,
            timings,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Generation service is temporarily unavailable.",
        )
    except LLMTimeoutError:
        logger.error(
            "RAG API error (request_id=%s, status=504, error=LLMTimeoutError, timings=%s)",
            request_id,
            timings,
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Response generation timed out. Please try again.",
        )
    except (LLMGenerationError, LLMInvalidRequestError) as exc:
        logger.error(
            "RAG API error (request_id=%s, status=502, error=%s, timings=%s)",
            request_id,
            type(exc).__name__,
            timings,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to generate a valid response from the language model.",
        )
    except LLMConfigurationError:
        logger.error(
            "RAG API error (request_id=%s, status=500, error=LLMConfigurationError)",
            request_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal generation service configuration error.",
        )
    except Exception as exc:
        logger.error(
            "RAG API error (request_id=%s, status=500, error=%s, timings=%s)",
            request_id,
            type(exc).__name__,
            timings,
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing your request.",
        )

    model_name = result.llm_response.model_name if result.llm_response is not None else None

    logger.info(
        "RAG API completed (request_id=%s, status=200, answerability=%s, escalation=%s, has_context=%s, llm_called=%s, citations=%d, rag_total_ms=%.2f)",
        request_id,
        result.answerability_status.value,
        result.escalation_recommended,
        result.has_context,
        result.llm_called,
        len(result.cited_sources),
        result.execution_time_ms,
    )

    return RAGQueryResponse(
        request_id=request_id,
        query=result.query,
        answer=result.answer,
        has_context=result.has_context,
        citations=result.cited_sources,
        answerability_status=result.answerability_status,
        unanswered_aspects=result.unanswered_aspects,
        clarification_question=result.clarification_question,
        escalation_recommended=result.escalation_recommended,
        model_name=model_name,
        prompt_version=result.prompt_version,
        execution_time_ms=result.execution_time_ms,
    )