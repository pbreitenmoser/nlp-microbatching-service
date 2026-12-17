"""Service configuration read from environment variables (pydantic-settings)."""

from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_LABEL_SET: list[str] = [
    "factual criticism",
    "agreement",
    "sarcasm or irony",
    "off-topic comment",
    "outrage or rant",
    "disinformation or conspiracy",
]

MIN_LABELS = 4
MAX_LABELS = 6


class Settings(BaseSettings):
    """Validated settings. Invalid values raise ValueError (pydantic ValidationError)
    with a message that names the offending field."""

    model_config = SettingsConfigDict(case_sensitive=True, extra="ignore")

    MAX_BATCH_SIZE: int = 8
    BATCH_WINDOW_MS: float = 200
    MAX_QUEUE_SIZE: int = 64
    REQUEST_TIMEOUT_S: float = 30
    MAX_COMMENT_LENGTH: int = 2000
    # NoDecode: LABEL_SET is a comma-separated string in the environment, not JSON.
    LABEL_SET: Annotated[list[str], NoDecode] = list(DEFAULT_LABEL_SET)
    MODEL_NAME: str = "facebook/bart-large-mnli"
    HF_HOME: str = "/model-cache"

    @field_validator("LABEL_SET", mode="before")
    @classmethod
    def _parse_label_set(cls, value):
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("LABEL_SET")
    @classmethod
    def _check_label_count(cls, value: list[str]) -> list[str]:
        if not MIN_LABELS <= len(value) <= MAX_LABELS:
            raise ValueError(
                f"LABEL_SET must contain {MIN_LABELS} to {MAX_LABELS} labels, "
                f"got {len(value)}"
            )
        return value

    @field_validator("MAX_BATCH_SIZE")
    @classmethod
    def _check_max_batch_size(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"MAX_BATCH_SIZE must be >= 1, got {value}")
        return value

    @field_validator("BATCH_WINDOW_MS")
    @classmethod
    def _check_batch_window(cls, value: float) -> float:
        if value <= 0:
            raise ValueError(f"BATCH_WINDOW_MS must be > 0, got {value}")
        return value
