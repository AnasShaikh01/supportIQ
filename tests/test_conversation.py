from datetime import datetime, timezone
from uuid import UUID, uuid4
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect
from app.conversation.service import (
    ConversationNotFoundError,
    conversation_service,
    estimate_message_tokens,
)
from app.db.database import engine
from app.db.models import Base, Conversation, Message
from app.db.session import SessionLocal
from app.main import app


@pytest.fixture(scope="module", autouse=True)
def ensure_conversation_tables():
    Base.metadata.create_all(bind=engine)
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert "conversations" in tables
    assert "messages" in tables


@pytest.fixture
def db_session():
    session = SessionLocal()
    created_ids = []
    original_create = conversation_service.create_conversation

    def tracked_create(db, title=None):
        conv = original_create(db, title=title)
        created_ids.append(conv.id)
        return conv

    conversation_service.create_conversation = tracked_create
    try:
        yield session
    finally:
        conversation_service.create_conversation = original_create
        if created_ids:
            session.query(Conversation).filter(Conversation.id.in_(created_ids)).delete(
                synchronize_session=False
            )
            session.commit()
        session.close()


def test_persistence_across_sessions_and_ordering(db_session):
    conv = conversation_service.create_conversation(db_session, title="Refund inquiry")
    conv_id = conv.id
    initial_updated_at = conv.updated_at

    shared_ts = datetime.now(timezone.utc)
    m1 = Message(
        conversation_id=conv_id,
        role="customer",
        content="First message",
        metadata_={},
        created_at=shared_ts,
    )
    m2 = Message(
        conversation_id=conv_id,
        role="assistant",
        content="Second message",
        metadata_={"answerability_status": "answerable"},
        created_at=shared_ts,
    )
    db_session.add_all([m1, m2])
    db_session.commit()

    raw_content = "  Third message with <|endoftext|> and padding  "
    m3 = conversation_service.save_message(
        db_session,
        conversation_id=conv_id,
        role="customer",
        content=raw_content,
        metadata={"intent": "refund_return"},
    )
    m3_id = m3.id
    assert m3.content == raw_content
    assert estimate_message_tokens("customer", raw_content) > 4
    db_session.close()

    fresh_session = SessionLocal()
    try:
        reloaded = conversation_service.get_conversation(fresh_session, conv_id)
        assert reloaded is not None
        assert reloaded.title == "Refund inquiry"
        assert reloaded.updated_at >= initial_updated_at

        history = conversation_service.get_conversation_history(fresh_session, conv_id)
        assert [m.content for m in history] == [
            "First message",
            "Second message",
            raw_content,
        ]
        assert [m.content for m in reloaded.messages] == [
            "First message",
            "Second message",
            raw_content,
        ]
        assert history[1].metadata_ == {"answerability_status": "answerable"}
        assert history[2].id == m3_id
    finally:
        fresh_session.close()


def test_sliding_window_limits_and_oversized_message(db_session):
    conv = conversation_service.create_conversation(db_session, title="Window limits test")

    for i in range(6):
        conversation_service.save_message(
            db_session,
            conversation_id=conv.id,
            role="customer" if i % 2 == 0 else "assistant",
            content=f"Turn {i}: " + ("policy details " * 15),
        )

    full_history = conversation_service.get_conversation_history(db_session, conv.id)
    assert len(full_history) == 6

    single_msg_tokens = estimate_message_tokens(full_history[-1].role, full_history[-1].content)
    budget = single_msg_tokens * 2 + 2
    recent_by_budget = conversation_service.get_recent_messages(
        db_session,
        conversation_id=conv.id,
        max_messages=10,
        token_budget=budget,
    )
    assert [m.content for m in recent_by_budget] == [
        full_history[-2].content,
        full_history[-1].content,
    ]

    recent_by_count = conversation_service.get_recent_messages(
        db_session,
        conversation_id=conv.id,
        max_messages=3,
        token_budget=10_000,
    )
    assert len(recent_by_count) == 3
    assert [m.content for m in recent_by_count] == [m.content for m in full_history[-3:]]

    oversized_msg = conversation_service.save_message(
        db_session,
        conversation_id=conv.id,
        role="customer",
        content="Huge payload " * 200,
    )
    oversized_tokens = estimate_message_tokens(oversized_msg.role, oversized_msg.content)
    recent_oversized = conversation_service.get_recent_messages(
        db_session,
        conversation_id=conv.id,
        max_messages=10,
        token_budget=oversized_tokens - 1,
    )
    assert recent_oversized == []

    assert len(conversation_service.get_conversation_history(db_session, conv.id)) == 7


def test_message_validation_errors(db_session):
    conv = conversation_service.create_conversation(db_session, title="Validation test")

    with pytest.raises(ValueError, match="Invalid message role"):
        conversation_service.save_message(
            db_session,
            conversation_id=conv.id,
            role="system",  # type: ignore[arg-type]
            content="Hello",
        )

    for bad_content in ["", "   \n\t  "]:
        with pytest.raises(ValueError, match="Message content cannot be empty"):
            conversation_service.save_message(
                db_session,
                conversation_id=conv.id,
                role="customer",
                content=bad_content,
            )


def test_conversation_endpoints_and_error_responses(db_session):
    client = TestClient(app)

    create_resp = client.post("/api/v1/conversations", json={"title": "Billing support"})
    assert create_resp.status_code == 201
    created = create_resp.json()
    conv_id = created["id"]
    assert created["title"] == "Billing support"

    db_session.expire_all()
    try:
        list_resp = client.get("/api/v1/conversations")
        assert list_resp.status_code == 200
        assert any(item["id"] == conv_id for item in list_resp.json())

        get_resp = client.get(f"/api/v1/conversations/{conv_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["id"] == conv_id

        conversation_service.save_message(
            db_session,
            conversation_id=UUID(conv_id),
            role="customer",
            content="How do I cancel my annual plan?",
        )

        msgs_resp = client.get(f"/api/v1/conversations/{conv_id}/messages")
        assert msgs_resp.status_code == 200
        msgs = msgs_resp.json()
        assert len(msgs) == 1
        assert msgs[0]["role"] == "customer"
        assert msgs[0]["content"] == "How do I cancel my annual plan?"
        assert msgs[0]["metadata"] == {}

        missing_id = uuid4()
        assert client.get(f"/api/v1/conversations/{missing_id}").status_code == 404
        assert client.get(f"/api/v1/conversations/{missing_id}/messages").status_code == 404
        with pytest.raises(ConversationNotFoundError):
            conversation_service.save_message(db_session, missing_id, "customer", "Hello")

        assert client.get("/api/v1/conversations/not-a-valid-uuid").status_code == 422
        assert client.get("/api/v1/conversations/not-a-valid-uuid/messages").status_code == 422
    finally:
        db_session.query(Conversation).filter(Conversation.id == UUID(conv_id)).delete(
            synchronize_session=False
        )
        db_session.commit()