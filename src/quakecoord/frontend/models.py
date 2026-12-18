"""Strict, detached view models consumed by the Phase 11 dashboard."""

from typing import Any, Literal

from pydantic import JsonValue

from quakecoord.agents.base import AgentRole
from quakecoord.simulator.base import Model
from quakecoord.simulator.city_map import RoadStatus
from quakecoord.simulator.incident import IncidentStatus, IncidentType
from quakecoord.simulator.metrics import Metrics
from quakecoord.simulator.resource import ResourceStatus, ResourceType


class NodeView(Model):
    """One display node with deterministic grid coordinates and entity counts."""

    id: str
    x: float
    y: float
    active_incidents: int
    resources: int
    hospitals: int
    shelters: int


class RoadView(Model):
    """One display edge whose status determines its visual encoding."""

    source: str
    target: str
    status: RoadStatus
    travel_time: int


class IncidentView(Model):
    """Current public incident state for operator inspection."""

    id: str
    location: str
    type: IncidentType
    severity: int
    status: IncidentStatus
    trapped: int
    injured: int
    in_transit: int
    treated: int
    fatalities: int
    deadline: int


class ResourceView(Model):
    """Current resource position, ownership and route."""

    id: str
    type: ResourceType
    location: str
    status: ResourceStatus
    task_id: str | None
    route: tuple[str, ...]


class FacilityView(Model):
    """Hospital or shelter capacity shown without mutable simulator references."""

    id: str
    kind: Literal["HOSPITAL", "SHELTER"]
    location: str
    status: str
    capacity: int
    occupied: int
    reserved: int
    available: int


class TaskView(Model):
    """Current or historical resource allocation."""

    id: str
    kind: str
    status: str
    incident_id: str | None
    resource_ids: tuple[str, ...]
    destination: str
    hospital_id: str | None
    patients: int
    stage: str


class AgentView(Model):
    """Per-agent local counters; no simulator private state is exposed."""

    role: AgentRole
    status: Literal["IDLE", "ACTIVE", "COMPLETED"]
    turns: int
    last_tick: int | None
    messages_sent: int
    messages_received: int
    tool_calls: int
    blackboard_writes: int
    blackboard_reads: int


class EventView(Model):
    """An event that has actually executed, tagged by its origin."""

    id: str
    tick: int
    kind: str
    source: Literal["SCENARIO", "MANUAL"]
    details: dict[str, JsonValue]


class PlanView(Model):
    """One parent-linked plan version suitable for the operator timeline."""

    plan_id: str
    version: int
    parent_plan_id: str | None
    created_at: int
    trigger: str
    replan_id: str | None
    affected_task_ids: tuple[str, ...]
    action_count: int
    status: str


class DashboardFrame(Model):
    """Immutable dashboard frame captured after each simulation tick."""

    scenario_id: str
    difficulty: str
    strategy: str
    tick: int
    done: bool
    termination_reason: str | None
    nodes: tuple[NodeView, ...]
    roads: tuple[RoadView, ...]
    incidents: tuple[IncidentView, ...]
    resources: tuple[ResourceView, ...]
    facilities: tuple[FacilityView, ...]
    tasks: tuple[TaskView, ...]
    agents: tuple[AgentView, ...]
    events: tuple[EventView, ...]
    current_plan: PlanView | None
    message_count: int
    replan_count: int
    controller_errors: int
    metrics: Metrics

    def table(self, name: str) -> list[dict[str, Any]]:
        """Return JSON-safe rows for one tabular dashboard section."""
        value = getattr(self, name)
        if not isinstance(value, tuple):
            raise ValueError("dashboard table must be a tuple field")
        return [item.model_dump(mode="json") for item in value]
