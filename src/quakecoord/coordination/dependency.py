"""Typed Phase 3 domain payloads retained inside Phase 4 AgentMessage content.

`DependencyTraceEntry` remains only for historical artifact compatibility. New
runtime communication uses `coordination.message.AgentMessage` and its replay
contract; RouteRequest, SupportGrant and related models remain business schemas.
"""

from enum import StrEnum
from typing import Any, Literal

from pydantic import Field

from quakecoord.agents.base import AgentRole
from quakecoord.agents.observations import CoordinatorReportView
from quakecoord.simulator.base import Count, Identifier, Model, PositiveCount
from quakecoord.simulator.resource import ResourceType


class DependencyKind(StrEnum):
    """Observable cross-role exchanges required by the Phase 3 workflow."""

    REPORT = "REPORT"
    PRIORITY = "PRIORITY"
    ROUTE_REQUEST = "ROUTE_REQUEST"
    ROUTE_OFFER = "ROUTE_OFFER"
    SUPPORT_REQUEST = "SUPPORT_REQUEST"
    SUPPORT_GRANT = "SUPPORT_GRANT"


class SituationReport(CoordinatorReportView):
    """Professional-agent report actively sent to Coordinator."""


class RouteRequest(Model):
    """A requester reveals only endpoints and the purpose to Traffic."""

    id: Identifier
    requester: Literal[AgentRole.RESCUE, AgentRole.MEDICAL]
    source: Identifier
    target: Identifier
    purpose: Literal["rescue", "pickup", "delivery"]
    related_incident: Identifier


class RouteOffer(Model):
    """Traffic's current-tick route capability token."""

    id: Identifier
    request_id: Identifier
    requester: Literal[AgentRole.RESCUE, AgentRole.MEDICAL]
    source: Identifier
    target: Identifier
    purpose: Literal["rescue", "pickup", "delivery"]
    related_incident: Identifier
    nodes: tuple[Identifier, ...]
    travel_time: Count
    issued_at: Count


class SupportRequest(Model):
    """Rescue asks Logistics for a resource type without reading its inventory."""

    id: Identifier
    incident_id: Identifier
    resource_type: Literal[ResourceType.EXCAVATOR, ResourceType.FIRE_TRUCK]
    count: PositiveCount


class GrantedResource(Model):
    """Only explicitly granted resource facts cross from Logistics to Rescue."""

    id: Identifier
    type: Literal[ResourceType.EXCAVATOR, ResourceType.FIRE_TRUCK]
    location: Identifier
    capacity: PositiveCount


class SupportGrant(Model):
    """A current-tick, single-use authorization for support resources."""

    id: Identifier
    request_id: Identifier
    incident_id: Identifier
    resources: tuple[GrantedResource, ...]
    issued_at: Count


class RescueIntent(Model):
    """Rescue's local plan before support and route dependencies are resolved."""

    incident_id: Identifier
    destination: Identifier
    rescue_team_ids: tuple[Identifier, ...]
    support_requests: tuple[SupportRequest, ...]


class MedicalIntent(Model):
    """Medical candidates selected without access to road topology."""

    incident_id: Identifier
    incident_location: Identifier
    deadline: PositiveCount
    patients: PositiveCount
    ambulance_ids: tuple[Identifier, ...]
    hospital_ids: tuple[Identifier, ...]


class DependencyTraceEntry(Model):
    """Legacy Phase 3 trace row; new runs use AgentMessage."""

    sequence: PositiveCount
    tick: Count
    sender: AgentRole
    receiver: AgentRole
    kind: DependencyKind
    related_incident: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
