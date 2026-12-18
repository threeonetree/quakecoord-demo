"""Resource types, ownership and movement state."""

from enum import StrEnum

from pydantic import Field

from quakecoord.simulator.base import Count, Identifier, Model, PositiveCount


class ResourceType(StrEnum):
    """Supported response assets."""

    RESCUE_TEAM = "RESCUE_TEAM"
    AMBULANCE = "AMBULANCE"
    FIRE_TRUCK = "FIRE_TRUCK"
    EXCAVATOR = "EXCAVATOR"


class ResourceStatus(StrEnum):
    """A resource may belong to at most one task even when immobilized."""

    AVAILABLE = "AVAILABLE"
    TRAVELLING = "TRAVELLING"
    WORKING = "WORKING"
    WAITING = "WAITING"
    BROKEN = "BROKEN"


class Resource(Model):
    """Location is the last reached node; edge_remaining describes in-edge travel."""

    id: Identifier
    type: ResourceType
    location: Identifier
    capacity: PositiveCount = 1
    status: ResourceStatus = ResourceStatus.AVAILABLE
    task_id: str | None = None
    route: list[str] = Field(default_factory=list)
    edge_remaining: Count = 0
    busy_ticks: Count = 0
    available_ticks: Count = 0
