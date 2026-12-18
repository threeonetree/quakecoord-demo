"""Provider-neutral typed model contract and actual usage accounting."""

from typing import Any, Literal, Protocol

from pydantic import Field

from quakecoord.simulator.base import Count, Identifier, Model


class FunctionCall(Model):
    """Function arguments remain a string until validated by the tool boundary."""

    name: Identifier
    arguments: str


class ToolCall(Model):
    """Chat Completions-compatible function call."""

    id: Identifier
    type: Literal["function"] = "function"
    function: FunctionCall
    index: Count | None = None


class ModelReply(Model):
    """A parsed assistant message; optional usage is never estimated from text."""

    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    provider_model: str | None = None

    def message(self) -> dict[str, Any]:
        """Return the provider's assistant message, suitable for the next request."""
        result: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            result["tool_calls"] = [
                call.model_dump(mode="json", exclude_none=True) for call in self.tool_calls
            ]
        return result


class RequestReceipt(Model):
    """One HTTP attempt, successful or failed; unknown usage stays null."""

    status: str
    provider_model: str | None = None
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cached_tokens: Count | None = None
    provider_error_code: str | None = None


class ModelError(RuntimeError):
    """Sanitized provider/format failure, safe to include in benchmark results."""

    def __init__(self, code: str, *, fatal: bool = False) -> None:
        super().__init__(code)
        self.fatal = fatal


class ChatModel(Protocol):
    """A real provider and a test double must expose different model_kind values."""

    model_kind: str
    receipts: list[RequestReceipt]

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelReply:
        """Request one assistant turn using the supplied schema-defined tools."""
        ...

    def metadata(self) -> dict[str, Any]:
        """Non-secret provider/model/config metadata for reproducibility."""
        ...
