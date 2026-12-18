"""Typed exogenous events applied after tick movement and casualty updates."""

from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from quakecoord.simulator.base import Count, Identifier, Model, PositiveCount
from quakecoord.simulator.city_map import RoadStatus
from quakecoord.simulator.hospital import FacilityStatus
from quakecoord.simulator.incident import Incident


class EventBase(Model):
    """All events have a stable identity and an absolute execution tick."""

    id: Identifier
    tick: PositiveCount


class RoadEvent(EventBase):
    """Change one undirected road's state."""

    kind: Literal["road"] = "road"
    source: Identifier
    target: Identifier
    status: RoadStatus


class HospitalEvent(EventBase):
    """Change usable hospital capacity/status without inventing patient deaths."""

    kind: Literal["hospital"] = "hospital"
    hospital_id: Identifier
    capacity: Count
    status: FacilityStatus = FacilityStatus.OPEN


class ResourceEvent(EventBase):
    """Break or repair a resource; immobilized tasks retain ownership."""

    kind: Literal["resource"] = "resource"
    resource_id: Identifier
    broken: bool = True


class NewIncidentEvent(EventBase):
    """Introduce a validated incident and add its population to metric denominators."""

    kind: Literal["new_incident"] = "new_incident"
    incident: Incident


class AftershockEvent(EventBase):
    """Apply a declared compound set of road/hospital/resource changes atomically."""

    kind: Literal["aftershock"] = "aftershock"
    blocked_roads: list[tuple[str, str]] = Field(default_factory=list)
    hospital_capacities: dict[str, Count] = Field(default_factory=dict)
    broken_resources: list[str] = Field(default_factory=list)


Event = Annotated[
    RoadEvent | HospitalEvent | ResourceEvent | NewIncidentEvent | AftershockEvent,
    Field(discriminator="kind"),
]
EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)
