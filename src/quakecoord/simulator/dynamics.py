"""Deterministic work, travel, casualty and infrastructure transition functions."""

from quakecoord.simulator.city_map import RoadStatus
from quakecoord.simulator.events import (
    AftershockEvent,
    Event,
    HospitalEvent,
    NewIncidentEvent,
    ResourceEvent,
    RoadEvent,
)
from quakecoord.simulator.hospital import FacilityStatus
from quakecoord.simulator.incident import Incident, IncidentStatus
from quakecoord.simulator.resource import ResourceStatus, ResourceType
from quakecoord.simulator.state import SimulationState, finish_task, set_route
from quakecoord.tools.routing import find_route


def initialize_incident(incident: Incident, tick: int = 0) -> Incident:
    """Copy an input incident and initialize non-overlapping population totals."""
    result = incident.model_copy(deep=True)
    result.created_at = tick
    result.initial_people = result.trapped_people + result.injured_people
    result.initial_trapped = result.trapped_people
    return result


def execute_work(state: SimulationState) -> None:
    """Perform work only for resources already at their destinations before movement."""
    for task in state.tasks.values():
        if not task.active:
            continue
        resources = [state.resources[rid] for rid in task.resource_ids]
        if any(r.status == ResourceStatus.BROKEN or r.route for r in resources):
            continue
        if any(r.location != task.destination for r in resources):
            continue
        if task.kind == "move":
            finish_task(state, task)
            continue
        incident = state.incidents[task.incident_id]
        if task.kind == "rescue":
            if incident.first_response_at is None:
                incident.first_response_at = state.tick
            power = sum(
                r.capacity
                for r in resources
                if r.type in (ResourceType.RESCUE_TEAM, ResourceType.FIRE_TRUCK)
            )
            incident.work_remaining = max(0, incident.work_remaining - max(1, power))
            if incident.work_remaining == 0:
                incident.rescued_people += incident.trapped_people
                incident.injured_people += incident.trapped_people
                incident.trapped_people = 0
                finish_task(state, task)
        elif task.stage == "pickup":
            hospital = state.hospitals[task.hospital_id]
            route = find_route(state.city, incident.location, hospital.location)
            if not task.bed_reserved or route is None:
                resources[0].status = ResourceStatus.WAITING
                continue
            if incident.first_response_at is None:
                incident.first_response_at = state.tick
            incident.injured_people -= task.patients
            incident.reserved_patients -= task.patients
            incident.in_transit += task.patients
            task.stage = "delivery"
            task.destination = hospital.location
            set_route(resources[0], route.nodes)
        else:
            hospital = state.hospitals[task.hospital_id]
            if not task.bed_reserved or hospital.status != FacilityStatus.OPEN:
                resources[0].status = ResourceStatus.WAITING
                continue
            hospital.reserved_beds -= task.patients
            hospital.beds += task.patients
            task.bed_reserved = False
            incident.in_transit -= task.patients
            incident.treated_people += task.patients
            finish_task(state, task)


def move_resources(state: SimulationState) -> None:
    """Advance at most one edge per tick; blocked mid-edge travel freezes in place."""
    for resource in state.resources.values():
        if resource.status == ResourceStatus.BROKEN or not resource.route:
            continue
        road = state.city.road(resource.location, resource.route[0])
        if road is None:
            raise RuntimeError("engine invariant: route contains nonexistent road")
        if road.status == RoadStatus.BLOCKED:
            resource.status = ResourceStatus.WAITING
            continue
        resource.status = ResourceStatus.TRAVELLING
        if resource.edge_remaining == 0:
            resource.edge_remaining = road.effective_time
        resource.edge_remaining -= 1
        if resource.edge_remaining == 0:
            resource.location = resource.route[0]
            resource.route = resource.route[1:]
            if not resource.route:
                resource.status = (
                    ResourceStatus.WORKING if resource.task_id else ResourceStatus.AVAILABLE
                )


def update_resources(state: SimulationState) -> None:
    """Finish pure repositioning tasks on arrival without charging an extra work tick."""
    for task in state.tasks.values():
        if task.active and task.kind == "move":
            resource = state.resources[task.resource_ids[0]]
            if not resource.route and resource.location == task.destination:
                finish_task(state, task)


def update_incidents(state: SimulationState) -> None:
    """At the deadline, all untreated patients (including onboard) expire exactly once."""
    for incident in state.incidents.values():
        if incident.status != IncidentStatus.ACTIVE:
            continue
        remaining = incident.trapped_people + incident.injured_people + incident.in_transit
        if remaining == 0:
            incident.status = IncidentStatus.RESOLVED
        elif state.tick >= incident.deadline:
            incident.fatalities += remaining
            # Close reservations before clearing the patient cohorts.
            for task in state.tasks.values():
                if task.active and task.incident_id == incident.id:
                    finish_task(state, task, "EXPIRED")
            incident.trapped_people = 0
            incident.injured_people = 0
            incident.in_transit = 0
            incident.reserved_patients = 0
            incident.status = IncidentStatus.EXPIRED


def reconcile_beds(state: SimulationState, hospital_id: str) -> None:
    """Invalidate reservations that no longer fit after damage; never admit over capacity."""
    hospital = state.hospitals[hospital_id]
    tasks = [
        t
        for t in state.tasks.values()
        if t.active and t.kind == "transport" and t.hospital_id == hospital_id
    ]
    hospital.reserved_beds = 0
    for task in tasks:
        task.bed_reserved = False
    for task in sorted(tasks, key=lambda t: (t.created_at, t.id)):
        if hospital.available_beds >= task.patients:
            hospital.reserved_beds += task.patients
            task.bed_reserved = True


def apply_event(state: SimulationState, event: Event) -> None:
    """Apply a prevalidated event without invoking a controller or hidden replanning."""
    if isinstance(event, RoadEvent):
        state.city.road(event.source, event.target).status = event.status
    elif isinstance(event, HospitalEvent):
        hospital = state.hospitals[event.hospital_id]
        hospital.capacity = event.capacity
        hospital.status = event.status
        reconcile_beds(state, hospital.id)
    elif isinstance(event, ResourceEvent):
        resource = state.resources[event.resource_id]
        if event.broken:
            resource.status = ResourceStatus.BROKEN
        elif resource.status == ResourceStatus.BROKEN:
            resource.status = (
                ResourceStatus.TRAVELLING
                if resource.route
                else ResourceStatus.WORKING
                if resource.task_id
                else ResourceStatus.AVAILABLE
            )
    elif isinstance(event, NewIncidentEvent):
        state.incidents[event.incident.id] = initialize_incident(event.incident, state.tick)
    elif isinstance(event, AftershockEvent):
        for edge in event.blocked_roads:
            state.city.road(*edge).status = RoadStatus.BLOCKED
        for hospital_id, capacity in event.hospital_capacities.items():
            state.hospitals[hospital_id].capacity = capacity
            reconcile_beds(state, hospital_id)
        for resource_id in event.broken_resources:
            state.resources[resource_id].status = ResourceStatus.BROKEN
