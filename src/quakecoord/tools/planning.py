"""Deterministic low-level planning for an LLM-supplied incident priority order."""

import math
from dataclasses import dataclass, field

from quakecoord.simulator.actions import (
    Action,
    CancelAction,
    RerouteAction,
    RescueAction,
    TransportAction,
)
from quakecoord.simulator.dispatch import Dispatcher
from quakecoord.simulator.hospital import FacilityStatus
from quakecoord.simulator.incident import Incident, IncidentStatus
from quakecoord.simulator.resource import ResourceStatus, ResourceType
from quakecoord.simulator.state import SimulationState
from quakecoord.tools.routing import find_route


@dataclass
class PriorityPlan:
    """Traceable result of converting priorities into feasible simulator actions."""

    requested_incident_ids: list[str]
    effective_incident_order: list[str]
    unknown_incident_ids: list[str]
    duplicate_incident_ids: list[str]
    actions: list[Action] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)

    def as_result(self) -> dict[str, object]:
        """Return a JSON-serializable audit record without exposing mutable state."""
        return {
            "requested_incident_ids": self.requested_incident_ids,
            "effective_incident_order": self.effective_incident_order,
            "unknown_incident_ids": self.unknown_incident_ids,
            "duplicate_incident_ids": self.duplicate_incident_ids,
            "actions": [action.model_dump(mode="json") for action in self.actions],
            "skipped": self.skipped,
        }


def urgency(incident: Incident, tick: int) -> float:
    """Use a deterministic fallback order for incidents omitted by the model."""
    return (
        incident.severity
        * (incident.trapped_people + incident.injured_people + incident.in_transit)
        / max(1, incident.deadline - tick)
    )


class PriorityPlanner:
    """Resolve resources, routes, beds and patient counts without LLM arithmetic.

    The model controls the incident ordering. This planner repairs immediately
    actionable task failures, appends omitted active incidents deterministically, and
    emits only actions accepted by the same Dispatcher used by the simulator.
    """

    def __init__(self, state: SimulationState) -> None:
        self.state = state
        self.dispatcher = Dispatcher(state)

    def plan(self, requested_incident_ids: list[str]) -> PriorityPlan:
        """Build and apply a feasible plan to the supplied detached state copy."""
        known: list[str] = []
        unknown: list[str] = []
        duplicates: list[str] = []
        seen: set[str] = set()
        for incident_id in requested_incident_ids:
            if incident_id in seen:
                duplicates.append(incident_id)
                continue
            seen.add(incident_id)
            incident = self.state.incidents.get(incident_id)
            if incident is None or incident.status != IncidentStatus.ACTIVE:
                unknown.append(incident_id)
            else:
                known.append(incident_id)

        remaining = sorted(
            (
                incident
                for incident in self.state.incidents.values()
                if incident.status == IncidentStatus.ACTIVE and incident.id not in seen
            ),
            key=lambda incident: (
                -urgency(incident, self.state.tick),
                incident.deadline,
                incident.id,
            ),
        )
        order = [*known, *(incident.id for incident in remaining)]
        plan = PriorityPlan(
            requested_incident_ids=list(requested_incident_ids),
            effective_incident_order=order,
            unknown_incident_ids=unknown,
            duplicate_incident_ids=duplicates,
        )
        self._repair(plan)
        for incident_id in order:
            self._rescue(incident_id, plan)
            self._transport(incident_id, plan)
        return plan

    def repair(self, task_ids: list[str] | None = None) -> PriorityPlan:
        """Build feasible repair actions for disrupted active tasks only.

        This entry point is used by the dynamic-event control plane.  It deliberately
        excludes new rescue/transport allocation so professional Agents still own
        those decisions through their capability-filtered tools.
        """
        plan = PriorityPlan(
            requested_incident_ids=[],
            effective_incident_order=[],
            unknown_incident_ids=[],
            duplicate_incident_ids=[],
        )
        self._repair(plan, set(task_ids) if task_ids is not None else None)
        return plan

    def _route_time(self, source: str, target: str) -> int | None:
        route = find_route(self.state.city, source, target)
        return route.travel_time if route is not None else None

    def _submit(self, action: Action, plan: PriorityPlan) -> bool:
        result = self.dispatcher.execute(action)
        if result.accepted:
            plan.actions.append(action)
            return True
        plan.skipped.append(
            {
                "target_id": getattr(action, "incident_id", None)
                or getattr(action, "task_id", "unknown"),
                "operation": action.kind,
                "reason": result.code,
            }
        )
        return False

    def _repair(self, plan: PriorityPlan, task_ids: set[str] | None = None) -> None:
        """Repair only tasks whose current failure is safely actionable at a node."""
        for task in sorted(self.state.tasks.values(), key=lambda item: item.id):
            if not task.active or (task_ids is not None and task.id not in task_ids):
                continue
            resources = [self.state.resources[key] for key in task.resource_ids]
            if any(resource.edge_remaining for resource in resources):
                continue
            broken = any(resource.status == ResourceStatus.BROKEN for resource in resources)
            blocked = any(
                resource.route
                and self.state.city.road(resource.location, resource.route[0]).status == "BLOCKED"
                for resource in resources
            )
            destination_failed = bool(
                task.kind == "transport"
                and (
                    not task.bed_reserved
                    or self.state.hospitals[task.hospital_id].status != FacilityStatus.OPEN
                )
            )
            if task.kind == "transport" and task.stage == "delivery":
                if not (blocked or destination_failed) or broken:
                    continue
                alternative = self._best_hospital(
                    resources[0].location,
                    task.patients,
                    own_hospital_id=task.hospital_id if task.bed_reserved else None,
                )
                if alternative is not None:
                    self._submit(RerouteAction(task_id=task.id, hospital_id=alternative), plan)
                else:
                    plan.skipped.append(
                        {
                            "target_id": task.id,
                            "operation": "repair",
                            "reason": "no_reachable_hospital",
                        }
                    )
            elif blocked or broken or destination_failed:
                self._submit(CancelAction(task_id=task.id), plan)

    def _best_hospital(
        self, origin: str, patients: int, own_hospital_id: str | None = None
    ) -> str | None:
        options: list[tuple[int, str]] = []
        for hospital in self.state.hospitals.values():
            own = patients if own_hospital_id == hospital.id else 0
            if hospital.status != FacilityStatus.OPEN or hospital.available_beds + own < patients:
                continue
            travel = self._route_time(origin, hospital.location)
            if travel is not None:
                options.append((travel, hospital.id))
        return min(options)[1] if options else None

    def _rescue(self, incident_id: str, plan: PriorityPlan) -> None:
        incident = self.state.incidents[incident_id]
        if not incident.required_resources or not incident.work_remaining:
            return
        if any(
            task.active and task.kind == "rescue" and task.incident_id == incident_id
            for task in self.state.tasks.values()
        ):
            return

        selected: list[tuple[int, str]] = []
        for resource_type, count in sorted(incident.required_resources.items()):
            options: list[tuple[int, str]] = []
            for resource in self.state.resources.values():
                if resource.type != resource_type or resource.status != ResourceStatus.AVAILABLE:
                    continue
                travel = self._route_time(resource.location, incident.location)
                if travel is not None:
                    options.append((travel, resource.id))
            if len(options) < count:
                plan.skipped.append(
                    {
                        "target_id": incident_id,
                        "operation": "rescue",
                        "reason": f"insufficient_{resource_type.value.lower()}",
                    }
                )
                return
            selected.extend(sorted(options)[:count])

        power = sum(
            self.state.resources[resource_id].capacity
            for _, resource_id in selected
            if self.state.resources[resource_id].type
            in (ResourceType.RESCUE_TEAM, ResourceType.FIRE_TRUCK)
        )
        completion = (
            self.state.tick
            + max(travel for travel, _ in selected)
            + math.ceil(incident.work_remaining / max(1, power))
        )
        if completion >= incident.deadline:
            plan.skipped.append(
                {
                    "target_id": incident_id,
                    "operation": "rescue",
                    "reason": "deadline_infeasible",
                }
            )
            return
        self._submit(
            RescueAction(
                incident_id=incident_id,
                resource_ids=[resource_id for _, resource_id in selected],
            ),
            plan,
        )

    def _transport(self, incident_id: str, plan: PriorityPlan) -> None:
        while True:
            incident = self.state.incidents[incident_id]
            patients = incident.injured_people - incident.reserved_patients
            if incident.status != IncidentStatus.ACTIVE or patients <= 0:
                return
            options: list[tuple[int, str, str, int]] = []
            for resource in self.state.resources.values():
                if (
                    resource.type != ResourceType.AMBULANCE
                    or resource.status != ResourceStatus.AVAILABLE
                ):
                    continue
                pickup = self._route_time(resource.location, incident.location)
                if pickup is None:
                    continue
                for hospital in self.state.hospitals.values():
                    amount = min(patients, resource.capacity, hospital.available_beds)
                    if hospital.status != FacilityStatus.OPEN or amount <= 0:
                        continue
                    delivery = self._route_time(incident.location, hospital.location)
                    if (
                        delivery is None
                        or self.state.tick + pickup + delivery + 2 > incident.deadline
                    ):
                        continue
                    options.append((pickup + delivery, resource.id, hospital.id, amount))
            if not options:
                plan.skipped.append(
                    {
                        "target_id": incident_id,
                        "operation": "transport",
                        "reason": "no_feasible_ambulance_hospital_pair",
                    }
                )
                return
            _, resource_id, hospital_id, amount = min(options)
            if not self._submit(
                TransportAction(
                    incident_id=incident_id,
                    resource_id=resource_id,
                    hospital_id=hospital_id,
                    patients=amount,
                ),
                plan,
            ):
                return
