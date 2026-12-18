"""Strict Phase 4 AgentMessage protocol and in-memory validated message bus."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field, JsonValue, ValidationError, model_validator

from quakecoord.agents.base import AgentRole
from quakecoord.simulator.base import Count, Identifier, Model, PositiveCount


class MessageType(StrEnum):
    """Exact Phase 4 protocol message types."""

    OBSERVATION = "OBSERVATION"
    REQUEST = "REQUEST"
    PROPOSAL = "PROPOSAL"
    BID = "BID"
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    COMMIT = "COMMIT"
    ALERT = "ALERT"
    REPLAN = "REPLAN"


MessagePriority = Annotated[int, Field(ge=1, le=5, strict=True)]


class AgentMessage(Model):
    """One immutable-by-convention, JSON-safe inter-agent protocol message."""

    schema_version: Literal["1.0"] = "1.0"
    message_id: str = Field(pattern=r"^M[0-9]{6,}$")
    sequence: PositiveCount
    sender: AgentRole
    receiver: AgentRole
    type: MessageType
    timestamp: Count
    priority: MessagePriority
    content: dict[str, JsonValue] = Field(min_length=1)
    related_task: Identifier | None = None
    in_reply_to: str | None = Field(default=None, pattern=r"^M[0-9]{6,}$")

    @model_validator(mode="after")
    def valid_protocol_semantics(self) -> "AgentMessage":
        """Reject self-messages, malformed IDs and untraceable decision replies."""
        if self.sender == self.receiver:
            raise ValueError("sender and receiver must differ")
        expected_id = f"M{self.sequence:06d}"
        if self.message_id != expected_id:
            raise ValueError("message_id must match sequence")
        if self.in_reply_to == self.message_id:
            raise ValueError("message cannot reply to itself")
        if (
            self.type
            in {
                MessageType.BID,
                MessageType.ACCEPT,
                MessageType.REJECT,
                MessageType.COMMIT,
            }
            and self.in_reply_to is None
        ):
            raise ValueError(f"{self.type} requires in_reply_to")
        if (
            self.type
            in {
                MessageType.REQUEST,
                MessageType.PROPOSAL,
                MessageType.BID,
                MessageType.ACCEPT,
                MessageType.REJECT,
                MessageType.COMMIT,
                MessageType.REPLAN,
            }
            and self.related_task is None
        ):
            raise ValueError(f"{self.type} requires related_task")
        return self


class MessageRejected(ValueError):
    """Expected bus rejection carrying a stable machine-readable code."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class StructuredMessageBus:
    """Validate identity, ordering and reply chains before accepting communication."""

    def __init__(self) -> None:
        self.__messages: list[AgentMessage] = []
        self.__by_id: dict[str, AgentMessage] = {}

    def __len__(self) -> int:
        return len(self.__messages)

    def publish(
        self,
        *,
        sender: AgentRole,
        receiver: AgentRole,
        type: MessageType,
        timestamp: int,
        priority: int,
        content: Mapping[str, Any],
        related_task: str | None = None,
        in_reply_to: str | None = None,
    ) -> AgentMessage:
        """Create and accept the next deterministic message."""
        sequence = len(self.__messages) + 1
        try:
            message = AgentMessage(
                message_id=f"M{sequence:06d}",
                sequence=sequence,
                sender=sender,
                receiver=receiver,
                type=type,
                timestamp=timestamp,
                priority=priority,
                content=dict(content),
                related_task=related_task,
                in_reply_to=in_reply_to,
            )
        except ValidationError as error:
            raise MessageRejected("invalid_message_schema") from error
        self.accept(message)
        return message.model_copy(deep=True)

    def accept(self, message: AgentMessage | Mapping[str, Any]) -> None:
        """Accept a prebuilt message, as used by deterministic timeline replay."""
        try:
            parsed = (
                message.model_copy(deep=True)
                if isinstance(message, AgentMessage)
                else AgentMessage.model_validate(message)
            )
        except ValidationError as error:
            raise MessageRejected("invalid_message_schema") from error
        expected_sequence = len(self.__messages) + 1
        if parsed.message_id in self.__by_id:
            raise MessageRejected("duplicate_message_id")
        if parsed.sequence != expected_sequence:
            raise MessageRejected("non_contiguous_sequence")
        if self.__messages and parsed.timestamp < self.__messages[-1].timestamp:
            raise MessageRejected("timestamp_regression")
        if parsed.in_reply_to is not None:
            parent = self.__by_id.get(parsed.in_reply_to)
            if parent is None:
                raise MessageRejected("unknown_reply_target")
            if parent.sender != parsed.receiver or parent.receiver != parsed.sender:
                raise MessageRejected("reply_participants_mismatch")
            if parsed.timestamp < parent.timestamp:
                raise MessageRejected("reply_precedes_parent")
            if (
                parent.related_task is not None
                and parsed.related_task is not None
                and parent.related_task != parsed.related_task
            ):
                raise MessageRejected("reply_task_mismatch")
        self.__messages.append(parsed)
        self.__by_id[parsed.message_id] = parsed

    def messages(self) -> list[AgentMessage]:
        """Return detached messages in accepted sequence order."""
        return [message.model_copy(deep=True) for message in self.__messages]

    def inbox(self, role: AgentRole) -> list[AgentMessage]:
        """Return one role's detached delivered messages."""
        return [
            message.model_copy(deep=True) for message in self.__messages if message.receiver == role
        ]

    def get(self, message_id: str) -> AgentMessage | None:
        """Return one detached message by ID."""
        message = self.__by_id.get(message_id)
        return message.model_copy(deep=True) if message else None
