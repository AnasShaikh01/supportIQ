import logging
from typing import List
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from app.conversation.pipeline import process_conversational_message
from app.conversation.schemas import (
    ConversationCreate,
    ConversationResponse,
    ConversationalMessageRequest,
    ConversationalMessageResponse,
    MessageResponse,
)
from app.conversation.service import (
    ConversationNotFoundError,
    conversation_service,
)
from app.db.session import get_db
from app.generation.exceptions import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMInvalidRequestError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_conversation(
    request: ConversationCreate = ConversationCreate(),
    db: Session = Depends(get_db),
):
    try:
        return conversation_service.create_conversation(db=db, title=request.title)
    except Exception as exc:
        logger.error("Failed to create conversation: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create conversation.",
        )


@router.get(
    "",
    response_model=List[ConversationResponse],
    status_code=status.HTTP_200_OK,
)
def list_conversations(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    try:
        return conversation_service.list_conversations(db=db, limit=limit, offset=offset)
    except Exception as exc:
        logger.error("Failed to list conversations: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list conversations.",
        )


@router.get(
    "/{conversation_id}",
    response_model=ConversationResponse,
    status_code=status.HTTP_200_OK,
)
def get_conversation(
    conversation_id: UUID,
    db: Session = Depends(get_db),
):
    try:
        conversation = conversation_service.get_conversation(db=db, conversation_id=conversation_id)
    except Exception as exc:
        logger.error(
            "Failed to retrieve conversation %s: %s",
            conversation_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve conversation.",
        )

    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation {conversation_id} not found.",
        )
    return conversation


@router.get(
    "/{conversation_id}/messages",
    response_model=List[MessageResponse],
    status_code=status.HTTP_200_OK,
)
def get_conversation_messages(
    conversation_id: UUID,
    db: Session = Depends(get_db),
):
    try:
        return conversation_service.get_conversation_history(
            db=db,
            conversation_id=conversation_id,
        )
    except ConversationNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation {conversation_id} not found.",
        )
    except Exception as exc:
        logger.error(
            "Failed to retrieve messages for conversation %s: %s",
            conversation_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve conversation messages.",
        )


@router.post(
    "/{conversation_id}/messages",
    response_model=ConversationalMessageResponse,
    status_code=status.HTTP_200_OK,
)
def send_conversation_message(
    conversation_id: UUID,
    request: ConversationalMessageRequest,
    db: Session = Depends(get_db),
):
    timings: dict[str, float] = {}
    try:
        return process_conversational_message(
            db=db,
            conversation_id=conversation_id,
            request=request,
            timings_out=timings,
        )
    except ConversationNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation {conversation_id} not found.",
        )
    except ValueError as ve:
        logger.warning(
            "Conversation API validation error (conversation_id=%s, error=%s)",
            conversation_id,
            ve,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid request parameters.",
        )
    except LLMRateLimitError:
        logger.warning(
            "Conversation API error (conversation_id=%s, status=429, error=LLMRateLimitError, timings=%s)",
            conversation_id,
            timings,
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Service is temporarily rate limited. Please retry shortly.",
        )
    except LLMProviderUnavailableError:
        logger.error(
            "Conversation API error (conversation_id=%s, status=503, error=LLMProviderUnavailableError, timings=%s)",
            conversation_id,
            timings,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Generation service is temporarily unavailable.",
        )
    except LLMTimeoutError:
        logger.error(
            "Conversation API error (conversation_id=%s, status=504, error=LLMTimeoutError, timings=%s)",
            conversation_id,
            timings,
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Response generation timed out. Please try again.",
        )
    except (LLMGenerationError, LLMInvalidRequestError) as exc:
        logger.error(
            "Conversation API error (conversation_id=%s, status=502, error=%s, timings=%s)",
            conversation_id,
            type(exc).__name__,
            timings,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to generate a valid response from the language model.",
        )
    except LLMConfigurationError:
        logger.error(
            "Conversation API error (conversation_id=%s, status=500, error=LLMConfigurationError)",
            conversation_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal generation service configuration error.",
        )
    except Exception as exc:
        logger.error(
            "Conversation API error (conversation_id=%s, status=500, error=%s, timings=%s)",
            conversation_id,
            type(exc).__name__,
            timings,
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing your message.",
        )