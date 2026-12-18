from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from sqlalchemy import desc, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
import tiktoken

from app.core.config import settings
from app.db.models import Conversation, Message


class ConversationNotFoundError(Exception):
    """Raised when a referenced conversation does not exist."""


class MessageNotFoundError(Exception):
    """Raised when a referenced message does not exist in the conversation."""


class InvalidParentMessageError(ValueError):
    """Raised when reply_to_message_id does not reference a customer message in the same conversation."""


@lru_cache(maxsize=1)
def _get_tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_base")


def estimate_message_tokens(role: str, content: str) -> int:
    """Estimate token consumption for a single conversation message including framing overhead."""
    tokenizer = _get_tokenizer()
    return len(tokenizer.encode(f"{role}: {content}", disallowed_special=())) + 4


class ConversationService:
    def create_conversation(
        self,
        db: Session,
        title: Optional[str] = None,
    ) -> Conversation:
        now = datetime.now(timezone.utc)
        cleaned_title = title.strip() if isinstance(title, str) and title.strip() else None
        conversation = Conversation(
            title=cleaned_title,
            created_at=now,
            updated_at=now,
        )
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
        return conversation

    def get_conversation(
        self,
        db: Session,
        conversation_id: UUID,
    ) -> Optional[Conversation]:
        stmt = select(Conversation).where(Conversation.id == conversation_id)
        return db.execute(stmt).scalar_one_or_none()

    def list_conversations(
        self,
        db: Session,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Conversation]:
        stmt = (
            select(Conversation)
            .order_by(
                desc(Conversation.updated_at),
                desc(Conversation.created_at),
                desc(Conversation.id),
            )
            .offset(offset)
            .limit(limit)
        )
        return list(db.execute(stmt).scalars().all())

    def get_message_by_id(
        self,
        db: Session,
        conversation_id: UUID,
        message_id: int,
    ) -> Optional[Message]:
        stmt = select(Message).where(
            Message.id == message_id,
            Message.conversation_id == conversation_id,
        )
        return db.execute(stmt).scalar_one_or_none()

    def get_assistant_reply_for_message(
        self,
        db: Session,
        conversation_id: UUID,
        customer_message_id: int,
    ) -> Optional[Message]:
        stmt = select(Message).where(
            Message.conversation_id == conversation_id,
            Message.role == "assistant",
            Message.reply_to_message_id == customer_message_id,
        )
        return db.execute(stmt).scalar_one_or_none()

    def save_message(
        self,
        db: Session,
        conversation_id: UUID,
        role: Literal["customer", "assistant"],
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        reply_to_message_id: Optional[int] = None,
    ) -> Message:
        if role not in {"customer", "assistant"}:
            raise ValueError(f"Invalid message role: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content cannot be empty.")
        if reply_to_message_id is not None and role != "assistant":
            raise InvalidParentMessageError("reply_to_message_id is only valid for assistant messages.")

        conversation = self.get_conversation(db, conversation_id)
        if conversation is None:
            raise ConversationNotFoundError(f"Conversation {conversation_id} not found.")

        if reply_to_message_id is not None:
            parent_msg = self.get_message_by_id(
                db=db,
                conversation_id=conversation_id,
                message_id=reply_to_message_id,
            )
            if parent_msg is None:
                raise InvalidParentMessageError(
                    f"Parent message {reply_to_message_id} does not exist in conversation {conversation_id}."
                )
            if parent_msg.role != "customer":
                raise InvalidParentMessageError(
                    f"Parent message {reply_to_message_id} must have role 'customer', got {parent_msg.role!r}."
                )

        now = datetime.now(timezone.utc)
        message = Message(
            conversation_id=conversation_id,
            reply_to_message_id=reply_to_message_id,
            role=role,
            content=content,
            metadata_=dict(metadata) if metadata else {},
            created_at=now,
        )
        conversation.updated_at = now

        db.add(message)
        db.commit()
        db.refresh(message)
        return message

    def save_assistant_message_idempotent(
        self,
        db: Session,
        conversation_id: UUID,
        reply_to_message_id: int,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Message:
        """
        Persist an assistant reply linked to `reply_to_message_id` idempotently.
        If an assistant reply already exists or a concurrent writer hits the unique
        constraint, roll back cleanly and return the existing assistant message.
        """
        existing = self.get_assistant_reply_for_message(
            db=db,
            conversation_id=conversation_id,
            customer_message_id=reply_to_message_id,
        )
        if existing is not None:
            return existing

        try:
            return self.save_message(
                db=db,
                conversation_id=conversation_id,
                role="assistant",
                content=content,
                metadata=metadata,
                reply_to_message_id=reply_to_message_id,
            )
        except IntegrityError:
            db.rollback()
            existing_after_conflict = self.get_assistant_reply_for_message(
                db=db,
                conversation_id=conversation_id,
                customer_message_id=reply_to_message_id,
            )
            if existing_after_conflict is not None:
                return existing_after_conflict
            raise

    def get_conversation_history(
        self,
        db: Session,
        conversation_id: UUID,
    ) -> List[Message]:
        if self.get_conversation(db, conversation_id) is None:
            raise ConversationNotFoundError(f"Conversation {conversation_id} not found.")

        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.asc(), Message.id.asc())
        )
        return list(db.execute(stmt).scalars().all())

    def get_recent_messages(
        self,
        db: Session,
        conversation_id: UUID,
        max_messages: Optional[int] = None,
        token_budget: Optional[int] = None,
    ) -> List[Message]:
        """
        Return the most recent messages in chronological order that fit within
        both max_messages and token_budget. Complete history remains untouched in PostgreSQL.
        """
        if self.get_conversation(db, conversation_id) is None:
            raise ConversationNotFoundError(f"Conversation {conversation_id} not found.")

        effective_max = max_messages if max_messages is not None else settings.MAX_RECENT_MESSAGES
        effective_budget = (
            token_budget
            if token_budget is not None
            else settings.CONVERSATION_HISTORY_TOKEN_BUDGET
        )

        if effective_max <= 0 or effective_budget <= 0:
            return []

        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(effective_max)
        )
        candidates_newest_first = list(db.execute(stmt).scalars().all())

        selected_reversed: List[Message] = []
        used_tokens = 0
        for msg in candidates_newest_first:
            msg_tokens = estimate_message_tokens(msg.role, msg.content)
            if used_tokens + msg_tokens > effective_budget:
                break
            selected_reversed.append(msg)
            used_tokens += msg_tokens

        selected_reversed.reverse()
        return selected_reversed


conversation_service = ConversationService()