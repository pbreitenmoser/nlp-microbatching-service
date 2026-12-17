"""Pydantic request/response models for the HTTP API."""

from pydantic import BaseModel, Field, field_validator

DEFAULT_MAX_COMMENT_LENGTH = 2000


class ClassifyRequest(BaseModel):
    """Body of POST /classify. Uses the default maximum comment length.

    For a different limit (Settings.MAX_COMMENT_LENGTH), build a model with
    ``make_classify_request_model(max_length)``.
    """

    comment: str = Field(min_length=1, max_length=DEFAULT_MAX_COMMENT_LENGTH)

    @field_validator("comment")
    @classmethod
    def comment_not_blank(cls, value: str) -> str:
        # Validate only; the text is returned unchanged so the response can
        # echo exactly what the client sent (Requirement 1.3).
        if not value.strip():
            raise ValueError("comment must not be blank")
        return value


def make_classify_request_model(max_length: int) -> type[ClassifyRequest]:
    """Return a ClassifyRequest subclass with a configured maximum length."""
    if max_length < 1:
        raise ValueError("max_length must be at least 1")

    class ConfiguredClassifyRequest(ClassifyRequest):
        comment: str = Field(min_length=1, max_length=max_length)

    ConfiguredClassifyRequest.__name__ = "ClassifyRequest"
    ConfiguredClassifyRequest.__qualname__ = "ClassifyRequest"
    return ConfiguredClassifyRequest


class ClassifyResponse(BaseModel):
    """Body of a successful POST /classify response."""

    comment: str
    label: str
    score: float = Field(ge=0.0, le=1.0)


class ErrorResponse(BaseModel):
    """Common error body for all non-2xx responses."""

    detail: str
