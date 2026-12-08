"""Domain errors. Each maps to an HTTP status; messages are safe to show to clients."""

from __future__ import annotations


class AppError(Exception):
    status_code = 400
    code = "bad_request"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class AuthenticationError(AppError):
    status_code = 401
    code = "authentication_failed"


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class PayloadTooLargeError(AppError):
    status_code = 413
    code = "payload_too_large"


class UnsupportedMediaTypeError(AppError):
    status_code = 415
    code = "unsupported_media_type"


class ValidationFailedError(AppError):
    status_code = 422
    code = "validation_failed"


class LLMUnavailableError(AppError):
    """The language-model backend is unreachable or returned an invalid response."""

    status_code = 503
    code = "llm_unavailable"


class VectorStoreError(AppError):
    status_code = 500
    code = "vector_store_error"
