"""Independent Phase 6 event oracle and acceptance evidence helpers."""

from quakecoord.simulator.city_map import RoadStatus
from quakecoord.simulator.events import (
    Event,
    HospitalEvent,
    NewIncidentEvent,
    ResourceEvent,
    RoadEvent,
)
from quakecoord.simulator.hospital import FacilityStatus
from quakecoord.simulator.state import SimulationState


def _tasks_using_edge(state: SimulationState, source: str, target: str) -> set[str]:
    edge = tuple(sorted((source, target)))
    affected = set()
    for task in state.tasks.values():
        if not task.active:
            continue
        for resource_id in task.resource_ids:
            resource = state.resources[resource_id]
            path = [resource.location, *resource.route]
            if edge in {tuple(sorted(pair)) for pair in zip(path, path[1:], strict=False)}:
                affected.add(task.id)
    return affected


def expected_affected_tasks(state: SimulationState, event: Event) -> set[str]:
    """Label affected active tasks directly from the realized event and post-event state.

    This evaluator is deliberately separate from the controller's state-diff detector;
    the event object is never provided to an Agent or to the replanning algorithm.
    """
    if isinstance(event, RoadEvent):
        return (
            _tasks_using_edge(state, event.source, event.target)
            if event.status == RoadStatus.BLOCKED
            else set()
        )
    if isinstance(event, HospitalEvent):
        hospital = state.hospitals[event.hospital_id]
        return {
            task.id
            for task in state.tasks.values()
            if task.active
            and task.kind == "transport"
            and task.hospital_id == event.hospital_id
            and (hospital.status != FacilityStatus.OPEN or not task.bed_reserved)
        }
    if isinstance(event, ResourceEvent):
        task_id = state.resources[event.resource_id].task_id
        return {task_id} if event.broken and task_id else set()
    if isinstance(event, NewIncidentEvent):
        return set()
    affected = set()
    for source, target in event.blocked_roads:
        affected.update(_tasks_using_edge(state, source, target))
    for hospital_id in event.hospital_capacities:
        affected.update(
            task.id
            for task in state.tasks.values()
            if task.active
            and task.kind == "transport"
            and task.hospital_id == hospital_id
            and not task.bed_reserved
        )
    for resource_id in event.broken_resources:
        task_id = state.resources[resource_id].task_id
        if task_id:
            affected.add(task_id)
    return affected


def ground_truth_record(state: SimulationState, event: Event) -> dict[str, object]:
    """Return a portable event label after the event has actually executed."""
    incident_id = event.incident.id if isinstance(event, NewIncidentEvent) else None
    return {
        "event_id": event.id,
        "tick": event.tick,
        "kind": event.kind,
        "expected_affected_task_ids": sorted(expected_affected_tasks(state, event)),
        "new_incident_id": incident_id,
    }
