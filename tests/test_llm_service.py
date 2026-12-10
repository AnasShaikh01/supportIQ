import logging
from unittest.mock import MagicMock, patch
import groq
import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import SecretStr

from app.core.config import settings
from app.generation.exceptions import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.generation.llm_service import LLMService
from app.generation.schemas import (
    AnswerabilityStatus,
    LLMResponse,
    StructuredGenerationOutput,
    StructuredLLMResponse,
)


@pytest.fixture(autouse=True)
def reset_llm_service_singleton():
    """Reset singleton state between tests so client initialization is isolated."""
    LLMService._instance = None
    LLMService._client = None
    yield
    LLMService._instance = None
    LLMService._client = None


def _make_httpx_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def _make_httpx_response(status_code: int) -> httpx.Response:
    return httpx.Response(status_code=status_code, request=_make_httpx_request())


# ---------------------------------------------------------------------------
# 1. Unit Tests (Mocked LLM — Zero External API Calls)
# ---------------------------------------------------------------------------


def test_generate_valid_messages_returns_llm_response(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_dummy_key"))

    mock_client = MagicMock()
    mock_client.invoke.return_value = AIMessage(
        content="Returns are accepted within 14 days of delivery.",
        usage_metadata={"input_tokens": 24, "output_tokens": 11, "total_tokens": 35},
        response_metadata={"finish_reason": "stop"},
    )

    with patch("app.generation.llm_service.ChatGroq", return_value=mock_client):
        service = LLMService()
        timings: dict[str, float] = {}
        result = service.generate(
            [
                SystemMessage(content="You are a support assistant."),
                HumanMessage(content="What is the return policy?"),
            ],
            timings_out=timings,
        )

    assert isinstance(result, LLMResponse)
    assert result.content == "Returns are accepted within 14 days of delivery."
    assert result.model_name == settings.LLM_MODEL_NAME
    assert result.provider == "groq"
    assert result.finish_reason == "stop"
    assert result.execution_time_ms >= 0.0
    assert "llm_generation_ms" in timings
    mock_client.invoke.assert_called_once()


def test_generate_empty_messages_raises_value_error():
    service = LLMService()
    with pytest.raises(ValueError, match="Messages sequence cannot be empty"):
        service.generate([])


def test_generate_missing_api_key_raises_configuration_error(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", None)

    service = LLMService()
    timings: dict[str, float] = {}

    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        service.generate([HumanMessage(content="Hello")], timings_out=timings)

    assert "llm_generation_ms" in timings
    assert timings["llm_generation_ms"] >= 0.0


def test_generate_whitespace_api_key_raises_configuration_error(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("   "))

    service = LLMService()
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        service.generate([HumanMessage(content="Hello")])


def test_generate_provider_timeout_raises_llm_timeout_error(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_dummy_key"))

    mock_client = MagicMock()
    mock_client.invoke.side_effect = groq.APITimeoutError(request=_make_httpx_request())

    with patch("app.generation.llm_service.ChatGroq", return_value=mock_client):
        service = LLMService()
        with pytest.raises(LLMTimeoutError):
            service.generate([HumanMessage(content="Hello")])


def test_generate_rate_limit_exceeded_raises_llm_rate_limit_error(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_dummy_key"))

    mock_client = MagicMock()
    mock_client.invoke.side_effect = groq.RateLimitError(
        message="Rate limit exceeded",
        response=_make_httpx_response(429),
        body=None,
    )

    with patch("app.generation.llm_service.ChatGroq", return_value=mock_client):
        service = LLMService()
        with pytest.raises(LLMRateLimitError):
            service.generate([HumanMessage(content="Hello")])


def test_generate_server_error_raises_provider_unavailable_error(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_dummy_key"))

    mock_client = MagicMock()
    mock_client.invoke.side_effect = groq.InternalServerError(
        message="Groq internal server error",
        response=_make_httpx_response(503),
        body=None,
    )

    with patch("app.generation.llm_service.ChatGroq", return_value=mock_client):
        service = LLMService()
        with pytest.raises(LLMProviderUnavailableError):
            service.generate([HumanMessage(content="Hello")])

def test_generate_structured_valid_output_returns_structured_response(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_dummy_key"))

    parsed = StructuredGenerationOutput(
        answer="You can return items within 14 days [S1].",
        citation_ids=["S1"],
        answerability_status=AnswerabilityStatus.ANSWERABLE,
        unanswered_aspects=[],
        clarification_question=None,
        escalation_recommended=False,
    )
    raw_msg = AIMessage(
        content='{"answer": "You can return items within 14 days [S1].", "citation_ids": ["S1"]}',
        usage_metadata={"input_tokens": 45, "output_tokens": 22, "total_tokens": 67},
        response_metadata={"finish_reason": "stop"},
    )

    mock_structured_runnable = MagicMock()
    mock_structured_runnable.invoke.return_value = {
        "raw": raw_msg,
        "parsed": parsed,
        "parsing_error": None,
    }

    mock_client = MagicMock()
    mock_client.with_structured_output.return_value = mock_structured_runnable

    with patch("app.generation.llm_service.ChatGroq", return_value=mock_client):
        service = LLMService()
        timings: dict[str, float] = {}
        result = service.generate_structured(
            [
                SystemMessage(content="System rules"),
                HumanMessage(content="Return window?"),
            ],
            timings_out=timings,
        )

    assert isinstance(result, StructuredLLMResponse)
    assert result.parsed_output == parsed
    assert result.input_tokens == 45
    assert result.output_tokens == 22
    assert result.total_tokens == 67
    assert result.finish_reason == "stop"
    assert "llm_generation_ms" in timings
    mock_client.with_structured_output.assert_called_once_with(
        StructuredGenerationOutput,
        method="json_schema",
        include_raw=True,
    )


def test_generate_structured_truncated_response_raises_generation_error(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_dummy_key"))
    parsed = StructuredGenerationOutput(
        answer="Partial truncated answer [S1]",
        citation_ids=["S1"],
        answerability_status=AnswerabilityStatus.ANSWERABLE,
        unanswered_aspects=[],
        clarification_question=None,
        escalation_recommended=False,
    )
    raw_msg = AIMessage(
        content='{"answer": "Partial truncated answer [S1]", "citation_ids": ["S1"]}',
        usage_metadata={"input_tokens": 50, "output_tokens": 1024, "total_tokens": 1074},
        response_metadata={"finish_reason": "length"},
    )

    mock_structured_runnable = MagicMock()
    mock_structured_runnable.invoke.return_value = {
        "raw": raw_msg,
        "parsed": parsed,
        "parsing_error": None,
    }

    mock_client = MagicMock()
    mock_client.with_structured_output.return_value = mock_structured_runnable

    with patch("app.generation.llm_service.ChatGroq", return_value=mock_client):
        service = LLMService()
        with pytest.raises(LLMGenerationError, match="truncated before completion"):
            service.generate_structured([HumanMessage(content="Explain everything")])

@pytest.mark.parametrize("empty_content", ["", "   \n\t  ", []])
def test_generate_empty_content_raises_generation_error(monkeypatch, empty_content):
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_dummy_key"))

    mock_client = MagicMock()
    mock_client.invoke.return_value = AIMessage(content=empty_content)

    with patch("app.generation.llm_service.ChatGroq", return_value=mock_client):
        service = LLMService()
        with pytest.raises(LLMGenerationError, match="empty or unusable"):
            service.generate([HumanMessage(content="Hello")])


def test_generate_structured_content_blocks_extracts_only_text(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_dummy_key"))

    mock_client = MagicMock()
    mock_client.invoke.return_value = AIMessage(
        content=[
            {"type": "text", "text": "Refunds take "},
            {"type": "metadata", "ignored": 123},
            {"type": "text", "text": "5-7 business days."},
        ]
    )

    with patch("app.generation.llm_service.ChatGroq", return_value=mock_client):
        service = LLMService()
        result = service.generate([HumanMessage(content="Refund timeline?")])

    assert result.content == "Refunds take 5-7 business days."


def test_generate_truncated_response_logs_warning_and_preserves_finish_reason(monkeypatch, caplog):
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_dummy_key"))

    mock_client = MagicMock()
    mock_client.invoke.return_value = AIMessage(
        content="Partial answer that hit the max token limit...",
        usage_metadata={"input_tokens": 50, "output_tokens": 1024, "total_tokens": 1074},
        response_metadata={"finish_reason": "length"},
    )

    with patch("app.generation.llm_service.ChatGroq", return_value=mock_client):
        service = LLMService()
        with caplog.at_level(logging.WARNING, logger="app.generation.llm_service"):
            result = service.generate([HumanMessage(content="Explain everything")])

    assert result.finish_reason == "length"
    assert any("truncated due to max token limit" in record.message for record in caplog.records)


def test_generate_token_usage_extraction_from_usage_metadata_and_fallback(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_dummy_key"))

    mock_client = MagicMock()
    # Case A: Standard LangChain usage_metadata
    mock_client.invoke.return_value = AIMessage(
        content="Answer A",
        usage_metadata={"input_tokens": 18, "output_tokens": 7, "total_tokens": 25},
        response_metadata={"finish_reason": "stop"},
    )

    with patch("app.generation.llm_service.ChatGroq", return_value=mock_client):
        service = LLMService()
        res_a = service.generate([HumanMessage(content="Query A")])

        assert res_a.input_tokens == 18
        assert res_a.output_tokens == 7
        assert res_a.total_tokens == 25

        # Case B: Fallback to response_metadata["token_usage"]
        mock_client.invoke.return_value = AIMessage(
            content="Answer B",
            response_metadata={
                "finish_reason": "stop",
                "token_usage": {
                    "prompt_tokens": 30,
                    "completion_tokens": 12,
                    "total_tokens": 42,
                },
            },
        )
        res_b = service.generate([HumanMessage(content="Query B")])

        assert res_b.input_tokens == 30
        assert res_b.output_tokens == 12
        assert res_b.total_tokens == 42


def test_generate_failed_invocation_still_records_latency(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_dummy_key"))

    mock_client = MagicMock()
    mock_client.invoke.side_effect = RuntimeError("Socket dropped")

    with patch("app.generation.llm_service.ChatGroq", return_value=mock_client):
        service = LLMService()
        timings: dict[str, float] = {}

        with pytest.raises(LLMGenerationError):
            service.generate([HumanMessage(content="Hello")], timings_out=timings)

    assert "llm_generation_ms" in timings
    assert isinstance(timings["llm_generation_ms"], float)
    assert timings["llm_generation_ms"] >= 0.0


def test_generate_repeated_requests_reuse_initialized_client(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_dummy_key"))

    mock_client = MagicMock()
    mock_client.invoke.return_value = AIMessage(
        content="Reusable client response.",
        response_metadata={"finish_reason": "stop"},
    )

    with patch("app.generation.llm_service.ChatGroq", return_value=mock_client) as mock_chat_groq_cls:
        service_1 = LLMService()
        service_2 = LLMService()

        assert service_1 is service_2

        service_1.generate([HumanMessage(content="First call")])
        service_2.generate([HumanMessage(content="Second call")])

    mock_chat_groq_cls.assert_called_once()
    assert mock_client.invoke.call_count == 2


# ---------------------------------------------------------------------------
# 2. Integration Test (Actual Groq API — Minimal Quota Usage)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_groq_live_integration():
    """
    Makes a single minimal real API call to verify live Groq connectivity,
    response structure, token extraction, and latency profiling.
    Run explicitly with: pytest -m integration
    """
    if settings.GROQ_API_KEY is None or not settings.GROQ_API_KEY.get_secret_value().strip():
        pytest.skip("GROQ_API_KEY not configured in environment/.env; skipping live Groq integration test.")

    service = LLMService()
    timings: dict[str, float] = {}

    response = service.generate(
        [
            SystemMessage(content="Reply in 5 words or fewer."),
            HumanMessage(content="Say hello."),
        ],
        timings_out=timings,
    )

    assert isinstance(response, LLMResponse)
    assert len(response.content.strip()) > 0
    assert response.provider == "groq"
    assert response.model_name == settings.LLM_MODEL_NAME
    assert response.execution_time_ms > 0.0
    assert timings["llm_generation_ms"] == response.execution_time_ms
    assert response.input_tokens is not None and response.input_tokens > 0
    assert response.output_tokens is not None and response.output_tokens > 0
    assert response.total_tokens is not None and response.total_tokens > 0
    assert response.finish_reason == "stop"