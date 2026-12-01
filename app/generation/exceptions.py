class LLMServiceError(Exception):
    """Base exception for all LLM service failures."""


class LLMConfigurationError(LLMServiceError):
    """Raised when LLM credentials or configuration are missing or invalid."""


class LLMTimeoutError(LLMServiceError):
    """Raised when the LLM provider request times out."""


class LLMRateLimitError(LLMServiceError):
    """Raised when the LLM provider rate limit is exceeded."""


class LLMProviderUnavailableError(LLMServiceError):
    """Raised when the LLM provider is unreachable or experiencing server errors."""


class LLMInvalidRequestError(LLMServiceError):
    """Raised when the request payload is rejected by the LLM provider."""


class LLMGenerationError(LLMServiceError):
    """Raised when generation fails or produces empty/unusable output."""