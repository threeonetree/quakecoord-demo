"""Disjoint patient cohorts and incident work requirements."""

from enum import StrEnum

from pydantic import Field

from quakecoord.simulator.base import Count, Identifier, Model, PositiveCount
from quakecoord.simulator.resource import ResourceType


class IncidentType(StrEnum):
    """Deterministic emergency categories."""

    COLLAPSE = "COLLAPSE"
    FIRE = "FIRE"
    MEDICAL = "MEDICAL"


class IncidentStatus(StrEnum):
    """An incident is terminal once everyone is treated or deceased."""

    ACTIVE = "ACTIVE"
    RESOLVED = "RESOLVED"
    EXPIRED = "EXPIRED"


class Incident(Model):
    """Initially trapped and injured are disjoint; extracted people become injured."""

    id: Identifier
    location: Identifier
    type: IncidentType = IncidentType.COLLAPSE
    severity: int = Field(default=3, ge=1, le=5, strict=True)
    trapped_people: Count = 0
    injured_people: Count = 0
    required_resources: dict[ResourceType, PositiveCount] = Field(default_factory=dict)
    deadline: PositiveCount = 60
    work_remaining: Count = 4
    status: IncidentStatus = IncidentStatus.ACTIVE
    created_at: Count = 0
    first_response_at: int | None = Field(default=None, ge=0, strict=True)
    reserved_patients: Count = 0
    in_transit: Count = 0
    rescued_people: Count = 0
    treated_people: Count = 0
    fatalities: Count = 0
    initial_people: Count = 0
    initial_trapped: Count = 0
