"""Auditable links from important Agent decisions to structured messages."""

from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from quakecoord.agents.base import AgentRole
from quakecoord.simulator.base import Count, Identifier, Model, PositiveCount

DecisionKind = Literal[
    "PRIORITY",
    "RESOURCE_AUCTION",
    "RESCUE_DISPATCH",
    "MEDICAL_TRANSFER",
    "REPLAN",
]
MessageIdentifier = Annotated[str, Field(pattern=r"^M[0-9]{6,}$")]


class DecisionAudit(Model):
    """An important decision with its evidence messages and decision message."""

    schema_version: Literal["1.0"] = "1.0"
    decision_id: str = Field(pattern=r"^D[0-9]{6,}$")
    sequence: PositiveCount
    tick: Count
    agent: AgentRole
    kind: DecisionKind
    related_task: Identifier
    source_message_ids: tuple[MessageIdentifier, ...] = Field(min_length=1)
    decision_message_id: MessageIdentifier
    details: dict[str, JsonValue] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_identity(self) -> "DecisionAudit":
        """Keep decision IDs deterministic and exclude self-reference duplication."""
        if self.decision_id != f"D{self.sequence:06d}":
            raise ValueError("decision_id must match sequence")
        if len(set(self.source_message_ids)) != len(self.source_message_ids):
            raise ValueError("duplicate source message")
        if self.decision_message_id in self.source_message_ids:
            raise ValueError("decision message cannot be a source message")
        return self
