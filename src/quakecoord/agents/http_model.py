"""Bounded OpenAI-compatible Chat Completions adapter (install quakecoord[llm])."""

import time
from typing import Any

import httpx
from pydantic import ValidationError

from quakecoord.agents.llm_config import LLMSettings
from quakecoord.agents.model import ModelError, ModelReply, RequestReceipt, ToolCall

PUBLIC_ERROR_CODES = frozenset(
    {
        "AllocationQuota.FreeTierOnly",
        "AccessDenied",
        "access_denied",
        "Workspace.AccessDenied",
        "Endpoint.AccessDenied",
        "Model.AccessDenied",
        "Arrearage",
        "InvalidApiKey",
        "invalid_api_key",
        "insufficient_quota",
        "Throttling.RateQuota",
        "Throttling.AllocationQuota",
        "Throttling.BurstRate",
        "InvalidParameter",
        "invalid_parameter_error",
    }
)


def provider_error_code(response: httpx.Response) -> str | None:
    """Retain known public error codes, never raw provider messages or arbitrary text."""
    try:
        body = response.json()
        error = body.get("error", body)
        code = error.get("code")
    except (ValueError, AttributeError):
        return None
    return code if isinstance(code, str) and code in PUBLIC_ERROR_CODES else None


class HTTPChatModel:
    """Actual API client; no heuristic fallback, hidden proxy or credential logging."""

    model_kind = "live_llm"

    def __init__(self, settings: LLMSettings, transport: httpx.BaseTransport | None = None) -> None:
        self.settings = settings
        self.terminal_error: str | None = None
        if transport is not None:
            self.model_kind = "mock"
        self.receipts: list[RequestReceipt] = []
        self.recovery_events: list[dict[str, Any]] = []
        self.client = httpx.Client(
            timeout=settings.timeout_seconds, transport=transport, follow_redirects=False
        )

    def close(self) -> None:
        """Release HTTP connections after a scenario/benchmark."""
        self.client.close()

    def metadata(self) -> dict[str, Any]:
        """Expose reproducibility settings but never the API key."""
        return {
            "model_kind": self.model_kind,
            "protocol": "chat_completions",
            "invalid_output_recoveries": sum(
                event["outcome"] == "recovered" for event in self.recovery_events
            ),
            **self.settings.model_dump(mode="json"),
        }

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelReply:
        """Make bounded attempts; preserve unknown token usage on failures/retries."""
        cfg = self.settings
        if self.terminal_error:
            raise ModelError(self.terminal_error, fatal=True)
        body = {
            "model": cfg.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            cfg.token_limit_parameter: cfg.max_completion_tokens,
            "stream": False,
        }
        if cfg.temperature is not None:
            body["temperature"] = cfg.temperature
        if cfg.enable_thinking is not None:
            body["enable_thinking"] = cfg.enable_thinking
        for attempt in range(cfg.max_retries + 1):
            if len(self.receipts) >= cfg.max_model_calls:
                raise ModelError("model_call_budget_exhausted")
            receipt = RequestReceipt(status="attempted")
            self.receipts.append(receipt)
            try:
                response = self.client.post(
                    cfg.base_url + "/chat/completions",
                    json=body,
                    headers={"Authorization": "Bearer " + cfg.api_key.get_secret_value()},
                )
            except httpx.TransportError:
                receipt.status = "transport_error"
                if attempt < cfg.max_retries:
                    time.sleep(min(0.25 * (2**attempt), 1))
                    continue
                raise ModelError("provider_transport_error") from None
            if response.status_code != 200:
                receipt.status = f"http_{response.status_code}"
                receipt.provider_error_code = provider_error_code(response)
                if response.status_code in (400, 401, 402, 403, 404, 405, 422):
                    self.terminal_error = receipt.status
                    raise ModelError(receipt.status, fatal=True)
                if response.status_code in (429, 500, 502, 503, 504) and attempt < cfg.max_retries:
                    time.sleep(min(0.25 * (2**attempt), 1))
                    continue
                raise ModelError(receipt.status)
            try:
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("expected response object")
                usage = data.get("usage")
                if isinstance(usage, dict):
                    for key, provider_key in [
                        ("input_tokens", "prompt_tokens"),
                        ("output_tokens", "completion_tokens"),
                    ]:
                        value = usage.get(provider_key)
                        if type(value) is int and value >= 0:
                            setattr(receipt, key, value)
                    details = usage.get("prompt_tokens_details") or {}
                    if isinstance(details, dict):
                        cached = details.get("cached_tokens")
                        if type(cached) is int and cached >= 0:
                            receipt.cached_tokens = cached
                if isinstance(data.get("model"), str):
                    receipt.provider_model = data["model"]
                message = data["choices"][0]["message"]
                calls = [ToolCall.model_validate(call) for call in message.get("tool_calls") or []]
                if len({call.id for call in calls}) != len(calls):
                    raise ValueError("duplicate tool call id")
                reply = ModelReply(
                    content=message.get("content"),
                    tool_calls=calls,
                    provider_model=receipt.provider_model,
                )
            except (ValueError, KeyError, IndexError, TypeError, AttributeError, ValidationError):
                receipt.status = "invalid_model_output"
                if attempt < cfg.max_retries:
                    self.recovery_events.append(
                        {
                            "type": "INVALID_MODEL_OUTPUT",
                            "attempt": attempt + 1,
                            "outcome": "retry_scheduled",
                        }
                    )
                    time.sleep(min(0.25 * (2**attempt), 1))
                    continue
                raise ModelError("invalid_model_output") from None
            receipt.status = "success"
            if self.recovery_events and self.recovery_events[-1]["outcome"] == "retry_scheduled":
                self.recovery_events[-1]["outcome"] = "recovered"
            return reply
        raise ModelError("provider_attempts_exhausted")
