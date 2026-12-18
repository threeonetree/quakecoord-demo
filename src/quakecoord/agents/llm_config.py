"""Explicit model configuration; no ambient ChatGPT account or key discovery."""

import os
from collections.abc import Mapping
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator


class MissingModelConfiguration(ValueError):
    """Real LLM runs cannot start without explicit endpoint, model and credential."""


class LLMSettings(BaseModel):
    """Validated chat-completions endpoint and bounded generation budgets."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    provider: Literal["compatible", "bailian"] = "compatible"
    base_url: str
    model: str = Field(min_length=1)
    api_key: SecretStr = Field(exclude=True, repr=False, min_length=1)
    timeout_seconds: float = Field(default=30, gt=0, le=120)
    max_retries: int = Field(default=1, ge=0, le=3)
    max_model_calls: int = Field(default=96, ge=1, le=10000)
    max_rounds: int = Field(default=6, ge=1, le=20)
    max_tool_calls_per_turn: int = Field(default=64, ge=1, le=512)
    max_completion_tokens: int = Field(default=2048, ge=64, le=16384)
    token_limit_parameter: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    temperature: float | None = Field(default=None, ge=0, le=2)
    enable_thinking: bool | None = None

    @field_validator("base_url")
    @classmethod
    def valid_endpoint(cls, value: str) -> str:
        """Reject credentials in URLs and redirects to unspecified destinations."""
        parts = urlsplit(value)
        if (
            not parts.hostname
            or parts.username
            or parts.password
            or parts.query
            or parts.fragment
            or parts.scheme not in ("https", "http")
        ):
            raise ValueError("base_url must be an HTTP(S) origin/path without credentials or query")
        if parts.scheme == "http" and parts.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("use HTTPS for remote model endpoints")
        return value.rstrip("/")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "LLMSettings":
        """Read explicit settings; Bailian opt-in accepts existing DashScope env vars."""
        source = os.environ if env is None else env
        values = {
            field: source[f"QUAKECOORD_LLM_{field.upper()}"]
            for field in cls.model_fields
            if source.get(f"QUAKECOORD_LLM_{field.upper()}")
        }
        if values.get("provider") == "bailian":
            values.setdefault(
                "base_url",
                source.get("DASHSCOPE_BASE_URL")
                or "https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
            values.setdefault("model", "qwen3.7-flash-2026-07-15")
            values.setdefault("enable_thinking", False)
            if "api_key" not in values and source.get("DASHSCOPE_API_KEY"):
                values["api_key"] = source["DASHSCOPE_API_KEY"]
        missing = [key for key in ("BASE_URL", "MODEL", "API_KEY") if not values.get(key.lower())]
        if missing:
            raise MissingModelConfiguration(
                "Missing " + ", ".join(f"QUAKECOORD_LLM_{k}" for k in missing)
            )
        return cls.model_validate(values)
