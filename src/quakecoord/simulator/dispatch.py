"""Atomic command validation and task creation, separate from tick advancement."""

from collections import Counter

from quakecoord.simulator.actions import (
    Action,
    ActionResult,
    CancelAction,
    MoveAction,
    RerouteAction,
    RescueAction,
    TransportAction,
)
from quakecoord.simulator.hospital import FacilityStatus
from quakecoord.simulator.incident import Incident, IncidentStatus
from quakecoord.simulator.resource import Resource, ResourceStatus, ResourceType
from quakecoord.simulator.state import SimulationState, finish_task, set_route
from quakecoord.simulator.task import Task
from quakecoord.tools.routing import find_route


class ActionRejected(ValueError):
    """Expected command rejection carrying a stable error code."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class Dispatcher:
    """Internal command executor; all checks precede mutation for atomic resource groups."""

    def __init__(self, state: SimulationState) -> None:
        self.state = state

    def execute(self, action: Action) -> ActionResult:
        """Validate and apply one typed action, returning rejection without crashing."""
        try:
            if isinstance(action, RescueAction):
                task = self._rescue(action)
            elif isinstance(action, TransportAction):
                task = self._transport(action)
            elif isinstance(action, MoveAction):
                task = self._move(action)
            elif isinstance(action, CancelAction):
                task = self._cancel(action)
            else:
                task = self._reroute(action)
        except ActionRejected as error:
            return ActionResult(accepted=False, code=error.code)
        return ActionResult(accepted=True, code="accepted", task_id=task.id)

    def _incident(self, incident_id: str) -> Incident:
        incident = self.state.incidents.get(incident_id)
        if incident is None:
            raise ActionRejected("unknown_incident")
        if incident.status != IncidentStatus.ACTIVE:
            raise ActionRejected("incident_not_active")
        return incident

    def _resources(self, ids: list[str]) -> list[Resource]:
        if len(set(ids)) != len(ids):
            raise ActionRejected("duplicate_resource_id")
        resources = []
        for resource_id in ids:
            resource = self.state.resources.get(resource_id)
            if resource is None:
                raise ActionRejected("unknown_resource")
            if resource.status != ResourceStatus.AVAILABLE or resource.task_id or resource.route:
                raise ActionRejected("resource_unavailable")
            resources.append(resource)
        return resources

    def _route(self, source: str, target: str) -> list[str]:
        route = find_route(self.state.city, source, target)
        if route is None:
            raise ActionRejected("no_route")
        return route.nodes

    def _start(self, task: Task, routes: dict[str, list[str]]) -> Task:
        self.state.tasks[task.id] = task
        for resource_id, route in routes.items():
            resource = self.state.resources[resource_id]
            resource.task_id = task.id
            set_route(resource, route)
        return task

    def _new_id(self) -> str:
        return f"T{len(self.state.tasks) + 1:05d}"

    def _rescue(self, action: RescueAction) -> Task:
        incident = self._incident(action.incident_id)
        if not incident.required_resources or not incident.work_remaining:
            raise ActionRejected("no_rescue_work")
        if any(
            t.active and t.kind == "rescue" and t.incident_id == incident.id
            for t in self.state.tasks.values()
        ):
            raise ActionRejected("incident_already_assigned")
        resources = self._resources(action.resource_ids)
        counts = Counter(r.type for r in resources)
        if any(counts[kind] < count for kind, count in incident.required_resources.items()):
            raise ActionRejected("insufficient_resource_group")
        if set(counts) - set(incident.required_resources):
            raise ActionRejected("wrong_resource_type")
        routes = {r.id: self._route(r.location, incident.location) for r in resources}
        task = Task(
            id=self._new_id(),
            kind="rescue",
            resource_ids=sorted(action.resource_ids),
            incident_id=incident.id,
            destination=incident.location,
            created_at=self.state.tick,
        )
        return self._start(task, routes)

    def _transport(self, action: TransportAction) -> Task:
        incident = self._incident(action.incident_id)
        resource = self._resources([action.resource_id])[0]
        if resource.type != ResourceType.AMBULANCE:
            raise ActionRejected("wrong_resource_type")
        if action.patients > resource.capacity:
            raise ActionRejected("ambulance_capacity")
        if action.patients > incident.injured_people - incident.reserved_patients:
            raise ActionRejected("insufficient_patients")
        hospital = self.state.hospitals.get(action.hospital_id)
        if hospital is None:
            raise ActionRejected("unknown_hospital")
        if hospital.available_beds < action.patients:
            raise ActionRejected("hospital_capacity")
        pickup_route = self._route(resource.location, incident.location)
        self._route(incident.location, hospital.location)
        task = Task(
            id=self._new_id(),
            kind="transport",
            resource_ids=[resource.id],
            incident_id=incident.id,
            hospital_id=hospital.id,
            patients=action.patients,
            stage="pickup",
            destination=incident.location,
            created_at=self.state.tick,
            bed_reserved=True,
        )
        incident.reserved_patients += action.patients
        hospital.reserved_beds += action.patients
        return self._start(task, {resource.id: pickup_route})

    def _move(self, action: MoveAction) -> Task:
        resource = self._resources([action.resource_id])[0]
        route = self._route(resource.location, action.destination)
        task = Task(
            id=self._new_id(),
            kind="move",
            resource_ids=[resource.id],
            destination=action.destination,
            created_at=self.state.tick,
        )
        return self._start(task, {resource.id: route})

    def _active_task(self, task_id: str) -> Task:
        task = self.state.tasks.get(task_id)
        if task is None or not task.active:
            raise ActionRejected("task_not_active")
        return task

    def _cancel(self, action: CancelAction) -> Task:
        task = self._active_task(action.task_id)
        if task.kind == "transport" and task.stage == "delivery":
            raise ActionRejected("patients_onboard_use_reroute")
        if any(self.state.resources[rid].edge_remaining for rid in task.resource_ids):
            raise ActionRejected("resource_inside_edge")
        finish_task(self.state, task, "CANCELLED")
        return task

    def _reroute(self, action: RerouteAction) -> Task:
        task = self._active_task(action.task_id)
        if task.kind != "transport":
            raise ActionRejected("not_transport")
        resource = self.state.resources[task.resource_ids[0]]
        if resource.edge_remaining:
            raise ActionRejected("resource_inside_edge")
        hospital = self.state.hospitals.get(action.hospital_id)
        if hospital is None:
            raise ActionRejected("unknown_hospital")
        own = task.patients if task.bed_reserved and task.hospital_id == hospital.id else 0
        if hospital.status != FacilityStatus.OPEN or hospital.available_beds + own < task.patients:
            raise ActionRejected("hospital_capacity")
        origin = (
            self.state.incidents[task.incident_id].location
            if task.stage == "pickup"
            else resource.location
        )
        route = self._route(origin, hospital.location)
        if task.bed_reserved:
            self.state.hospitals[task.hospital_id].reserved_beds -= task.patients
        hospital.reserved_beds += task.patients
        task.hospital_id = hospital.id
        task.bed_reserved = True
        if task.stage == "delivery":
            task.destination = hospital.location
            set_route(resource, route)
        return task
