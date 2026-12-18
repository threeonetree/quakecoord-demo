"""Validated application configuration; importing this module has no side effects."""

import os
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    """Runtime defaults, overridable through explicitly prefixed environment variables."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    seed: int = 42
    max_ticks: int = Field(default=120, ge=1, le=100_000)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        """Read only QUAKECOORD_* settings, rejecting malformed values."""
        source = os.environ if env is None else env
        values = {
            field: source[key]
            for field in cls.model_fields
            if (key := f"QUAKECOORD_{field.upper()}") in source
        }
        return cls.model_validate(values)
