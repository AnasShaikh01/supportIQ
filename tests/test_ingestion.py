import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.core.config import settings
from app.ingestion.vector_store import vector_store
from app.db.session import get_db

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_ingest_valid_txt():
    # 2nd Fix: Unique content so it doesn't clash with older DB records
    content = b"SupportIQ test run 2026-11-09: refund policy allows 30 days."
    response = client.post(
        f"{settings.API_V1_STR}/ingest",
        files={"file": ("test_policy.txt", content, "text/plain")}
    )
    assert response.status_code == 201
    data = response.json()
    
    assert data["status"] == "success"
    assert data["chunks_ingested"] >= 1
    assert data["is_duplicate"] is False

    # Cleanup: Pass the DB session explicitly
    db = next(get_db())
    try:
        vector_store.delete_document_chunks(db, data["document_id"])
    finally:
        db.close()

def test_ingest_duplicate_file():
    # Unique content for the duplicate test block
    content = b"Duplicate test content 2026-11-09 for checking hash collision logic."
    
    # First upload
    res1 = client.post(
        f"{settings.API_V1_STR}/ingest",
        files={"file": ("dup_doc.txt", content, "text/plain")}
    )
    assert res1.status_code == 201

    # Second upload of the exact same content
    res2 = client.post(
        f"{settings.API_V1_STR}/ingest",
        files={"file": ("dup_doc.txt", content, "text/plain")}
    )
    assert res2.status_code == 201
    data2 = res2.json()
    
    assert data2["status"] == "already_exists"
    assert data2["is_duplicate"] is True

    # Cleanup
    db = next(get_db())
    try:
        vector_store.delete_document_chunks(db, res1.json()["document_id"])
    finally:
        db.close()

def test_unsupported_extension():
    content = b"print('hello')"
    response = client.post(
        f"{settings.API_V1_STR}/ingest",
        files={"file": ("code.py", content, "text/plain")}
    )
    assert response.status_code == 400
    assert "Unsupported format" in response.json()["detail"]