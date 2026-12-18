"""Engine-owned state and lifecycle helpers, never an Agent-facing tool payload."""

from pydantic import Field

from quakecoord.simulator.base import Model
from quakecoord.simulator.city_map import CityMap
from quakecoord.simulator.events import Event
from quakecoord.simulator.hospital import Hospital
from quakecoord.simulator.incident import Incident
from quakecoord.simulator.resource import Resource, ResourceStatus
from quakecoord.simulator.shelter import Shelter
from quakecoord.simulator.task import Task


class SimulationState(Model):
    """Serializable private state; debug/evaluation callers receive a deep copy only."""

    tick: int = 0
    city: CityMap
    incidents: dict[str, Incident]
    resources: dict[str, Resource]
    hospitals: dict[str, Hospital]
    shelters: dict[str, Shelter]
    tasks: dict[str, Task] = Field(default_factory=dict)
    events: list[Event] = Field(default_factory=list)
    accepted_actions: int = 0
    rejected_actions: int = 0
    termination_reason: str | None = None


def set_route(resource: Resource, nodes: list[str]) -> None:
    """Start a route at the resource's current node, discarding no in-edge progress."""
    if resource.edge_remaining:
        raise ValueError("cannot reroute a resource inside an edge")
    resource.route = nodes[1:]
    if resource.status != ResourceStatus.BROKEN:
        resource.status = ResourceStatus.TRAVELLING if resource.route else ResourceStatus.WORKING


def release_resource(resource: Resource) -> None:
    """Release ownership; a resource inside an edge must finish that edge before reuse."""
    resource.task_id = None
    if resource.edge_remaining:
        resource.route = resource.route[:1]
    else:
        resource.route = []
    if resource.status != ResourceStatus.BROKEN:
        resource.status = ResourceStatus.TRAVELLING if resource.route else ResourceStatus.AVAILABLE


def finish_task(state: SimulationState, task: Task, status: str = "COMPLETED") -> None:
    """Release patient/bed reservations and resources exactly once."""
    if not task.active:
        return
    if task.kind == "transport":
        incident = state.incidents[task.incident_id]
        if task.stage == "pickup":
            incident.reserved_patients -= task.patients
        if task.bed_reserved:
            state.hospitals[task.hospital_id].reserved_beds -= task.patients
            task.bed_reserved = False
    task.status = status
    task.finished_at = state.tick
    for resource_id in task.resource_ids:
        release_resource(state.resources[resource_id])
