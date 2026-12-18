import logging
import time
from typing import Any, Callable, Dict, Optional, Sequence, Type, TypeVar
import groq
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError
from app.core.config import settings
from app.generation.exceptions import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMInvalidRequestError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.generation.schemas import (
    LLMResponse,
    StructuredGenerationOutput,
    StructuredLLMResponse,
)

logger = logging.getLogger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class _RecoverableStructuredJSONError(LLMGenerationError):
    """Internal marker for transient provider/client JSON-schema validation failures."""


def _is_json_validate_failed_error(exc: groq.BadRequestError) -> bool:
    """Detect Groq's recoverable `json_validate_failed` HTTP 400 error."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err_obj = body.get("error")
        if isinstance(err_obj, dict) and err_obj.get("code") == "json_validate_failed":
            return True
    err_str = str(exc).lower()
    return "json_validate_failed" in err_str


class LLMService:
    _instance = None
    _client: Optional[ChatGroq] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(LLMService, cls).__new__(cls)
        return cls._instance

    def _get_client(self) -> ChatGroq:
        if self._client is None:
            if settings.GROQ_API_KEY is None or not settings.GROQ_API_KEY.get_secret_value().strip():
                raise LLMConfigurationError(
                    "GROQ_API_KEY is missing or empty. Set it in your environment or .env file."
                )

            self._client = ChatGroq(
                api_key=settings.GROQ_API_KEY.get_secret_value(),
                model=settings.LLM_MODEL_NAME,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.LLM_MAX_TOKENS,
                timeout=settings.LLM_TIMEOUT,
                max_retries=settings.LLM_MAX_RETRIES,
            )
            logger.info(
                "Initialized ChatGroq client (model=%s, temperature=%s, max_tokens=%s, timeout=%ss, max_retries=%s)",
                settings.LLM_MODEL_NAME,
                settings.LLM_TEMPERATURE,
                settings.LLM_MAX_TOKENS,
                settings.LLM_TIMEOUT,
                settings.LLM_MAX_RETRIES,
            )
        return self._client

    @staticmethod
    def _extract_text_content(raw_content: Any) -> str:
        if isinstance(raw_content, str):
            return raw_content

        if isinstance(raw_content, list):
            text_parts: list[str] = []
            for block in raw_content:
                if isinstance(block, str):
                    text_parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    text_val = block.get("text")
                    if isinstance(text_val, str):
                        text_parts.append(text_val)
            return "".join(text_parts)

        return ""

    @staticmethod
    def _extract_usage_and_metadata(
        response: Optional[BaseMessage],
    ) -> tuple[Optional[int], Optional[int], Optional[int], Optional[str]]:
        if response is None:
            return None, None, None, None

        input_tokens: Optional[int] = None
        output_tokens: Optional[int] = None
        total_tokens: Optional[int] = None
        finish_reason: Optional[str] = None

        usage_meta = getattr(response, "usage_metadata", None)
        if isinstance(usage_meta, dict):
            input_tokens = usage_meta.get("input_tokens")
            output_tokens = usage_meta.get("output_tokens")
            total_tokens = usage_meta.get("total_tokens")

        resp_meta: Dict[str, Any] = getattr(response, "response_metadata", None) or {}
        if isinstance(resp_meta, dict):
            finish_reason = resp_meta.get("finish_reason")
            token_usage = resp_meta.get("token_usage") or {}
            if isinstance(token_usage, dict):
                if input_tokens is None:
                    input_tokens = token_usage.get("prompt_tokens")
                if output_tokens is None:
                    output_tokens = token_usage.get("completion_tokens")
                if total_tokens is None:
                    total_tokens = token_usage.get("total_tokens")

        return input_tokens, output_tokens, total_tokens, finish_reason

    def _execute_groq_call(
        self,
        call_fn: Callable[[ChatGroq], Any],
        timings_out: Optional[Dict[str, float]] = None,
    ) -> tuple[Any, float]:
        start_time = time.perf_counter()
        execution_time_ms: float = 0.0

        try:
            client = self._get_client()
            raw_result = call_fn(client)
        except LLMConfigurationError:
            raise
        except groq.APITimeoutError as exc:
            logger.error(
                "Groq LLM request timed out (model=%s, timeout=%ss)",
                settings.LLM_MODEL_NAME,
                settings.LLM_TIMEOUT,
                exc_info=True,
            )
            raise LLMTimeoutError("LLM request timed out.") from exc
        except groq.RateLimitError as exc:
            logger.warning(
                "Groq LLM rate limit exceeded (model=%s)",
                settings.LLM_MODEL_NAME,
                exc_info=True,
            )
            raise LLMRateLimitError("LLM rate limit exceeded.") from exc
        except (groq.AuthenticationError, groq.PermissionDeniedError) as exc:
            logger.error(
                "Groq LLM authentication or permission failure (model=%s)",
                settings.LLM_MODEL_NAME,
                exc_info=True,
            )
            raise LLMConfigurationError("LLM provider authentication failed.") from exc
        except (groq.APIConnectionError, groq.InternalServerError) as exc:
            logger.error(
                "Groq LLM provider unavailable (model=%s, error_type=%s)",
                settings.LLM_MODEL_NAME,
                type(exc).__name__,
                exc_info=True,
            )
            raise LLMProviderUnavailableError("LLM provider is temporarily unavailable.") from exc
        except groq.BadRequestError as exc:
            if _is_json_validate_failed_error(exc):
                logger.warning(
                    "Groq structured JSON schema validation failed on provider side (model=%s)",
                    settings.LLM_MODEL_NAME,
                    exc_info=True,
                )
                raise _RecoverableStructuredJSONError(
                    "LLM provider reported json_validate_failed for structured output."
                ) from exc
            logger.error(
                "Groq LLM rejected request (model=%s)",
                settings.LLM_MODEL_NAME,
                exc_info=True,
            )
            raise LLMInvalidRequestError("LLM provider rejected the request or model.") from exc
        except groq.NotFoundError as exc:
            logger.error(
                "Groq LLM model not found (model=%s)",
                settings.LLM_MODEL_NAME,
                exc_info=True,
            )
            raise LLMInvalidRequestError("LLM provider rejected the request or model.") from exc
        except groq.APIStatusError as exc:
            status_code = getattr(exc, "status_code", None)
            logger.error(
                "Groq LLM API status error (model=%s, status_code=%s)",
                settings.LLM_MODEL_NAME,
                status_code,
                exc_info=True,
            )
            if status_code is not None and status_code >= 500:
                raise LLMProviderUnavailableError("LLM provider returned a server error.") from exc
            raise LLMGenerationError("LLM provider returned an API error.") from exc
        except Exception as exc:
            logger.error(
                "Unexpected error during Groq LLM invocation (model=%s, error_type=%s)",
                settings.LLM_MODEL_NAME,
                type(exc).__name__,
                exc_info=True,
            )
            raise LLMGenerationError("Unexpected error during LLM generation.") from exc
        finally:
            execution_time_ms = round((time.perf_counter() - start_time) * 1000, 2)
            if timings_out is not None:
                timings_out["llm_generation_ms"] = execution_time_ms

        return raw_result, execution_time_ms

    @staticmethod
    def _is_truncated(finish_reason: Optional[str]) -> bool:
        return finish_reason in {"length", "max_tokens"}

    @staticmethod
    def _warn_if_truncated(
        finish_reason: Optional[str],
        output_tokens: Optional[int],
    ) -> None:
        if LLMService._is_truncated(finish_reason):
            logger.warning(
                "LLM generation truncated due to max token limit (model=%s, max_tokens=%s, output_tokens=%s, finish_reason=%s)",
                settings.LLM_MODEL_NAME,
                settings.LLM_MAX_TOKENS,
                output_tokens,
                finish_reason,
            )

    def generate(
        self,
        messages: Sequence[BaseMessage],
        timings_out: Optional[Dict[str, float]] = None,
    ) -> LLMResponse:
        if not messages:
            raise ValueError("Messages sequence cannot be empty.")

        msg_list = list(messages)
        raw_response, execution_time_ms = self._execute_groq_call(
            lambda client: client.invoke(msg_list),
            timings_out=timings_out,
        )

        content = self._extract_text_content(getattr(raw_response, "content", None))
        if not content.strip():
            logger.error(
                "Groq LLM returned empty or non-text content (model=%s, latency=%.2f ms)",
                settings.LLM_MODEL_NAME,
                execution_time_ms,
            )
            raise LLMGenerationError("LLM returned an empty or unusable response.")

        input_tokens, output_tokens, total_tokens, finish_reason = self._extract_usage_and_metadata(raw_response)
        self._warn_if_truncated(finish_reason, output_tokens)

        logger.info(
            "LLM generation completed (provider=groq, model=%s, latency=%.2f ms, input_tokens=%s, output_tokens=%s, total_tokens=%s, finish_reason=%s)",
            settings.LLM_MODEL_NAME,
            execution_time_ms,
            input_tokens,
            output_tokens,
            total_tokens,
            finish_reason,
        )

        return LLMResponse(
            content=content,
            model_name=settings.LLM_MODEL_NAME,
            provider="groq",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            execution_time_ms=execution_time_ms,
            finish_reason=finish_reason,
        )

    def invoke_structured_schema(
        self,
        messages: Sequence[BaseMessage],
        schema_cls: Type[SchemaT],
        timings_out: Optional[Dict[str, float]] = None,
        operation_name: str = "structured_generation",
    ) -> tuple[SchemaT, str, Optional[int], Optional[int], Optional[int], Optional[str], float]:
        """
        Invoke Groq with native `json_schema` enforcement and allow at most ONE
        bounded recovery attempt if Groq returns `json_validate_failed` or client-side
        JSON schema parsing fails.
        """
        if not messages:
            raise ValueError("Messages sequence cannot be empty.")

        base_messages = list(messages)
        total_latency_ms = 0.0
        last_error: Optional[BaseException] = None
        acc_input_tokens: Optional[int] = None
        acc_output_tokens: Optional[int] = None
        acc_total_tokens: Optional[int] = None
        usage_complete = True
        structured_invocation_attempts = 0

        for attempt in range(2):
            attempt_messages = list(base_messages)
            if attempt == 1:
                attempt_messages.append(
                    HumanMessage(
                        content=(
                            "Your previous output failed strict JSON schema validation. "
                            "Emit ONLY a single valid JSON object matching every required field, "
                            "allowed enum value, and type constraint in the schema."
                        )
                    )
                )
            structured_invocation_attempts += 1
            try:
                structured_result, call_ms = self._execute_groq_call(
                    lambda client: client.with_structured_output(
                        schema_cls,
                        method="json_schema",
                        include_raw=True,
                    ).invoke(attempt_messages),
                    timings_out=None,
                )
                total_latency_ms = round(total_latency_ms + call_ms, 2)

                if not isinstance(structured_result, dict):
                    usage_complete = False
                    raise _RecoverableStructuredJSONError(
                        "LLM returned an invalid structured response envelope."
                    )

                raw_message: Optional[BaseMessage] = structured_result.get("raw")
                parsed_obj = structured_result.get("parsed")
                parsing_error = structured_result.get("parsing_error")

                input_tokens, output_tokens, total_tokens, finish_reason = (
                    self._extract_usage_and_metadata(raw_message)
                )
                
                if (
                    input_tokens is None
                    or output_tokens is None
                    or total_tokens is None
                ):
                    usage_complete = False

                if input_tokens is not None:
                    acc_input_tokens = (acc_input_tokens or 0) + input_tokens
                if output_tokens is not None:
                    acc_output_tokens = (acc_output_tokens or 0) + output_tokens
                if total_tokens is not None:
                    acc_total_tokens = (acc_total_tokens or 0) + total_tokens

                if self._is_truncated(finish_reason):
                    self._warn_if_truncated(finish_reason, output_tokens)
                    if timings_out is not None:
                        timings_out["llm_generation_ms"] = total_latency_ms
                        timings_out["structured_invocation_attempts"] = float(
                            structured_invocation_attempts
                        )
                        timings_out["usage_complete"] = 1.0 if usage_complete else 0.0
                    raise LLMGenerationError(
                        "LLM structured response was truncated before completion."
                    )

                raw_content = (
                    self._extract_text_content(getattr(raw_message, "content", None))
                    if raw_message is not None
                    else ""
                )

                if parsing_error is not None or parsed_obj is None:
                    raise _RecoverableStructuredJSONError(
                        f"Structured output parsing failed: {parsing_error}"
                    ) from (parsing_error if isinstance(parsing_error, BaseException) else None)

                if isinstance(parsed_obj, schema_cls):
                    validated_output = parsed_obj
                else:
                    try:
                        validated_output = schema_cls.model_validate(parsed_obj)
                    except ValidationError as exc:
                        raise _RecoverableStructuredJSONError(
                            "Structured output failed Pydantic schema validation."
                        ) from exc

                if timings_out is not None:
                    timings_out["llm_generation_ms"] = total_latency_ms
                    timings_out["structured_invocation_attempts"] = float(
                        structured_invocation_attempts
                    )
                    timings_out["usage_complete"] = 1.0 if usage_complete else 0.0
                    if attempt == 1:
                        timings_out["structured_schema_recovered"] = 1.0

                if attempt == 1:
                    logger.info(
                        "Structured schema recovery succeeded on retry (%s, model=%s, total_latency=%.2f ms)",
                        operation_name,
                        settings.LLM_MODEL_NAME,
                        total_latency_ms,
                    )

                return (
                    validated_output,
                    raw_content,
                    acc_input_tokens,
                    acc_output_tokens,
                    acc_total_tokens,
                    finish_reason,
                    total_latency_ms,
                )
                
            except _RecoverableStructuredJSONError as rec_exc:
                last_error = rec_exc
                if "json_validate_failed" in str(rec_exc):
                    usage_complete = False
                if attempt == 0:
                    logger.warning(
                        "Recoverable structured JSON failure in %s; retrying once (model=%s, error=%s)",
                        operation_name,
                        settings.LLM_MODEL_NAME,
                        rec_exc,
                    )
                    continue
                if timings_out is not None:
                    timings_out["llm_generation_ms"] = total_latency_ms
                    timings_out["structured_invocation_attempts"] = float(
                        structured_invocation_attempts
                    )
                    timings_out["usage_complete"] = 1.0 if usage_complete else 0.0
                logger.error(
                    "Structured output failed after bounded recovery retry (%s, model=%s, latency=%.2f ms)",
                    operation_name,
                    settings.LLM_MODEL_NAME,
                    total_latency_ms,
                    exc_info=True,
                )
                failure_msg = (
                    "LLM failed to produce a valid structured conversation intelligence response."
                    if operation_name == "conversation_intelligence"
                    else "LLM failed to produce a valid structured response."
                )
                raise LLMGenerationError(failure_msg) from rec_exc
            except Exception:
                if timings_out is not None:
                    timings_out["llm_generation_ms"] = total_latency_ms
                    timings_out["structured_invocation_attempts"] = float(
                        structured_invocation_attempts
                    )
                    timings_out["usage_complete"] = 1.0 if usage_complete else 0.0
                raise

        fallback_msg = (
            "LLM failed to produce a valid structured conversation intelligence response."
            if operation_name == "conversation_intelligence"
            else "LLM failed to produce a valid structured response."
        )
        raise LLMGenerationError(fallback_msg) from last_error

    def generate_structured(
        self,
        messages: Sequence[BaseMessage],
        timings_out: Optional[Dict[str, float]] = None,
    ) -> StructuredLLMResponse:
        """
        Invoke Groq using explicit native JSON-schema enforcement (method='json_schema')
        and validate against StructuredGenerationOutput without silent text fallback.
        """
        (
            validated_output,
            raw_content,
            input_tokens,
            output_tokens,
            total_tokens,
            finish_reason,
            execution_time_ms,
        ) = self.invoke_structured_schema(
            messages=messages,
            schema_cls=StructuredGenerationOutput,
            timings_out=timings_out,
            operation_name="answer_generation",
        )

        logger.info(
            "Structured LLM generation completed (provider=groq, model=%s, latency=%.2f ms, input_tokens=%s, output_tokens=%s, total_tokens=%s, finish_reason=%s, citations=%d)",
            settings.LLM_MODEL_NAME,
            execution_time_ms,
            input_tokens,
            output_tokens,
            total_tokens,
            finish_reason,
            len(validated_output.citation_ids),
        )

        return StructuredLLMResponse(
            parsed_output=validated_output,
            raw_content=raw_content,
            model_name=settings.LLM_MODEL_NAME,
            provider="groq",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            execution_time_ms=execution_time_ms,
            finish_reason=finish_reason,
        )


llm_service = LLMService()