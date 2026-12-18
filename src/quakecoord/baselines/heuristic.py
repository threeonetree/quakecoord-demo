"""Transparent urgency-first heuristic, with deterministic tools and no LLM."""

import math
from typing import Any

from quakecoord.simulator.incident import Incident
from quakecoord.tools.commander import CommanderTools


def urgency(incident: Incident, tick: int) -> float:
    """Prioritize severity-weighted remaining population per tick of remaining slack."""
    return (
        incident.severity
        * (incident.trapped_people + incident.injured_people)
        / max(1, incident.deadline - tick)
    )


def submit(tools: CommanderTools, action: dict[str, Any]) -> bool:
    """Use the same allocation/dispatch contract as the LLM commander."""
    proposal = tools.call("allocate_resource", {"action": action})
    return bool(
        proposal.get("ok")
        and tools.call("dispatch", {"allocation_id": proposal["allocation_id"]}).get("ok")
    )


def eta(tools: CommanderTools, source: str, target: str) -> int | None:
    """Query deterministic routing; return no estimate for unreachable destinations."""
    response = tools.call("find_route", {"source": source, "target": target})
    data = response.get("data")
    return data["travel_time"] if data is not None else None


class HeuristicCommander:
    """Full-current-observation baseline with explicit, reproducible priority rules."""

    system_name = "rule_based"
    model_kind = "none"

    def decide(self, tools: CommanderTools) -> None:
        """Repair safely cancellable routes, schedule rescue groups, then patient transport."""
        for name in ("get_incidents", "get_resources", "get_hospitals"):
            tools.call(name, {})
        self._repair(tools)
        self._rescue(tools)
        self._transport(tools)

    def metadata(self) -> dict[str, Any]:
        """Return algorithm identity, with no fabricated model usage."""
        return {
            "algorithm": "urgency_nearest_feasible_v1",
            "model_kind": self.model_kind,
            "agent_count": 1,
            "agent_profile": "single_rule_based",
            "observation_mode": "full",
            "structured_communication_enabled": False,
            "inter_agent_messages": 0,
        }

    def _repair(self, tools: CommanderTools) -> None:
        state = tools.view()
        for task in state.tasks.values():
            if not task.active:
                continue
            resources = [state.resources[rid] for rid in task.resource_ids]
            if any(r.edge_remaining for r in resources):
                continue
            blocked = any(
                r.route and state.city.road(r.location, r.route[0]).status == "BLOCKED"
                for r in resources
            )
            broken = any(r.status == "BROKEN" for r in resources)
            if task.kind == "transport" and task.stage == "delivery":
                if blocked or not task.bed_reserved:
                    origin = resources[0].location
                    options = []
                    for hospital in state.hospitals.values():
                        own = (
                            task.patients
                            if task.bed_reserved and task.hospital_id == hospital.id
                            else 0
                        )
                        if (
                            hospital.status != "OPEN"
                            or hospital.available_beds + own < task.patients
                        ):
                            continue
                        travel = eta(tools, origin, hospital.location)
                        if travel is not None:
                            options.append((travel, hospital.id))
                    if options:
                        submit(
                            tools,
                            {"kind": "reroute", "task_id": task.id, "hospital_id": min(options)[1]},
                        )
            elif blocked or broken or (task.kind == "transport" and not task.bed_reserved):
                submit(tools, {"kind": "cancel", "task_id": task.id})

    def _rescue(self, tools: CommanderTools) -> None:
        initial = tools.view()
        incidents = sorted(
            initial.incidents.values(), key=lambda i: (-urgency(i, initial.tick), i.deadline, i.id)
        )
        for incident in incidents:
            if (
                incident.status != "ACTIVE"
                or not incident.required_resources
                or not incident.work_remaining
            ):
                continue
            state = tools.view()
            if any(
                t.active and t.kind == "rescue" and t.incident_id == incident.id
                for t in state.tasks.values()
            ):
                continue
            selected = []
            for resource_type, count in sorted(incident.required_resources.items()):
                options = []
                for resource in state.resources.values():
                    if resource.type != resource_type or resource.status != "AVAILABLE":
                        continue
                    travel = eta(tools, resource.location, incident.location)
                    if travel is not None:
                        options.append((travel, resource.id))
                if len(options) < count:
                    break
                selected.extend(sorted(options)[:count])
            else:
                power = sum(
                    state.resources[rid].capacity
                    for _, rid in selected
                    if state.resources[rid].type in ("RESCUE_TEAM", "FIRE_TRUCK")
                )
                completion = (
                    state.tick
                    + max(travel for travel, _ in selected)
                    + math.ceil(incident.work_remaining / max(1, power))
                )
                if completion < incident.deadline:
                    submit(
                        tools,
                        {
                            "kind": "rescue",
                            "incident_id": incident.id,
                            "resource_ids": [rid for _, rid in selected],
                        },
                    )

    def _transport(self, tools: CommanderTools) -> None:
        # Each successful assignment consumes an ambulance; this loop is strictly bounded.
        for _ in range(len(tools.view().resources)):
            state = tools.view()
            options = []
            for incident in state.incidents.values():
                patients = incident.injured_people - incident.reserved_patients
                if incident.status != "ACTIVE" or patients <= 0:
                    continue
                for resource in state.resources.values():
                    if resource.type != "AMBULANCE" or resource.status != "AVAILABLE":
                        continue
                    pickup = eta(tools, resource.location, incident.location)
                    if pickup is None:
                        continue
                    for hospital in state.hospitals.values():
                        amount = min(patients, resource.capacity, hospital.available_beds)
                        if amount <= 0:
                            continue
                        delivery = eta(tools, incident.location, hospital.location)
                        if (
                            delivery is None
                            or state.tick + pickup + delivery + 2 > incident.deadline
                        ):
                            continue
                        score = urgency(incident, state.tick) * amount / (pickup + delivery + 2)
                        options.append(
                            (
                                -score,
                                pickup + delivery,
                                incident.id,
                                resource.id,
                                hospital.id,
                                amount,
                            )
                        )
            if not options:
                break
            _, _, iid, rid, hid, amount = min(options)
            if not submit(
                tools,
                {
                    "kind": "transport",
                    "incident_id": iid,
                    "resource_id": rid,
                    "hospital_id": hid,
                    "patients": amount,
                },
            ):
                break
