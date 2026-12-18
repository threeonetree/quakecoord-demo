"""Explicit runtime task lifecycle and admission reservations."""

from typing import Literal

from pydantic import Field

from quakecoord.simulator.base import Count, Identifier, Model


class Task(Model):
    """Engine-owned task; assignment survives blocking and resource breakdowns."""

    id: Identifier
    kind: Literal["rescue", "transport", "move"]
    resource_ids: list[str]
    destination: Identifier
    created_at: Count
    incident_id: str | None = None
    hospital_id: str | None = None
    patients: Count = 0
    stage: Literal["travel", "pickup", "delivery"] = "travel"
    status: Literal["ACTIVE", "COMPLETED", "CANCELLED", "EXPIRED", "STOPPED"] = "ACTIVE"
    bed_reserved: bool = False
    finished_at: int | None = Field(default=None, ge=0)

    @property
    def active(self) -> bool:
        """Whether resources are still owned by this task."""
        return self.status == "ACTIVE"
