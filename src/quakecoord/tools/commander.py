"""Six structured tools for the full-observation Phase 2 commander only."""

import json
from typing import Any, Literal

from pydantic import Field, StrictBool, ValidationError, model_validator

from quakecoord.simulator.actions import Action
from quakecoord.simulator.base import Identifier, Model
from quakecoord.simulator.dispatch import Dispatcher
from quakecoord.simulator.state import SimulationState
from quakecoord.tools.planning import PriorityPlanner
from quakecoord.tools.routing import find_route


class EmptyArgs(Model):
    """Read operations take no arguments."""


class RouteArgs(Model):
    """A path query over current roads."""

    source: Identifier
    target: Identifier


class AllocateArgs(Model):
    """Reserve a validated action in this decision's private planning copy."""

    action: Action = Field(
        description="A JSON object with kind and its action fields, not a JSON-encoded string.",
        json_schema_extra={"type": "object"},
    )


class DispatchArgs(Model):
    """Commit an exact allocation, pending batch, or direct atomic action batch."""

    prioritized_incident_ids: list[Identifier] | None = Field(default=None, max_length=100)
    allocation_id: Identifier | None = None
    commit_pending: StrictBool = False
    actions: list[Action] | None = Field(default=None, min_length=1)
    end_turn: StrictBool = False

    @model_validator(mode="after")
    def exclusive_selection(self) -> "DispatchArgs":
        """Require an exact ID or explicit batch selection, never guess a missing ID."""
        selectors = sum(
            (
                self.prioritized_incident_ids is not None,
                self.allocation_id is not None,
                self.commit_pending,
                self.actions is not None,
            )
        )
        if selectors != 1:
            raise ValueError(
                "Choose prioritized_incident_ids, allocation_id, commit_pending=true, OR actions"
            )
        return self


class PriorityDispatchArgs(Model):
    """The only mutation exposed to the live model decision surface."""

    prioritized_incident_ids: list[Identifier] = Field(max_length=100)
    end_turn: Literal[True]


TOOL_ARGUMENTS: dict[str, type[Model]] = {
    "get_incidents": EmptyArgs,
    "get_resources": EmptyArgs,
    "get_hospitals": EmptyArgs,
    "find_route": RouteArgs,
    "allocate_resource": AllocateArgs,
    "dispatch": DispatchArgs,
}
DESCRIPTIONS = {
    "get_incidents": "Read all current incidents, remaining people and deadlines.",
    "get_resources": "Read current resources, locations, ownership and capacity.",
    "get_hospitals": "Read occupied, reserved and usable hospital beds.",
    "find_route": "Compute an open shortest route and travel time using Dijkstra.",
    "allocate_resource": (
        "Legacy replay compatibility only. Live commanders must use dispatch with "
        "prioritized_incident_ids instead of selecting low-level resources."
    ),
    "dispatch": (
        "Prefer one high-level prioritized_incident_ids call; deterministic code resolves all "
        "low-level feasibility. Legacy actions/allocation modes remain strictly validated. "
        "end_turn=true finishes."
    ),
}

DISPATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "prioritized_incident_ids": {
            "type": "array",
            "maxItems": 100,
            "items": {"type": "string"},
            "description": (
                "Preferred mode. List current ACTIVE incident IDs from highest to lowest "
                "priority. Deterministic code selects valid resources, routes, hospitals, "
                "patient counts and repairs; omitted active incidents are appended safely."
            ),
        },
        "actions": {
            "type": "array",
            "minItems": 1,
            "deprecated": True,
            "items": {
                "type": "object",
                "description": (
                    "Action shapes: rescue={kind,incident_id,resource_ids}; "
                    "transport={kind,incident_id,resource_id,hospital_id,patients}, where "
                    "resource_id is an AVAILABLE AMBULANCE; "
                    "move={kind,resource_id,destination}; cancel={kind,task_id}; "
                    "reroute={kind,task_id,hospital_id}. All are strictly validated."
                ),
            },
        },
        "allocation_id": {"type": "string", "minLength": 1, "deprecated": True},
        "commit_pending": {"const": True, "type": "boolean", "deprecated": True},
        "end_turn": {"type": "boolean", "default": False},
    },
    "oneOf": [
        {"required": ["prioritized_incident_ids"]},
        {"required": ["actions"]},
        {"required": ["allocation_id"]},
        {"required": ["commit_pending"]},
    ],
}

PRIORITY_DISPATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "prioritized_incident_ids": DISPATCH_SCHEMA["properties"]["prioritized_incident_ids"],
        "end_turn": {"const": True, "type": "boolean"},
    },
    "required": ["prioritized_incident_ids", "end_turn"],
}


def _compact_schema(value: Any) -> Any:
    """Remove display-only JSON Schema annotations without weakening validation."""
    if isinstance(value, dict):
        return {
            key: _compact_schema(item)
            for key, item in value.items()
            if key not in {"title", "description"}
        }
    if isinstance(value, list):
        return [_compact_schema(item) for item in value]
    return value


class CommanderTools:
    """Per-decision transaction workspace, never holding a live Environment reference.

    Undispatched allocations are discarded. Dispatched actions are revalidated
    against a separate committed copy in dispatch order, then by the actual engine.
    This is a full-observation baseline API, not Phase 3 role authorization.
    """

    def __init__(self, snapshot: SimulationState, max_calls: int = 4096) -> None:
        self._committed = snapshot.model_copy(deep=True)
        self._preview = snapshot.model_copy(deep=True)
        self._allocations: dict[str, Action] = {}
        self._dispatched: set[str] = set()
        self._actions: list[Action] = []
        self.max_calls = max_calls
        self.records: list[dict[str, Any]] = []
        self.end_turn_requested = False
        self._priority_order: list[str] | None = None

    def planning_context(self) -> dict[str, Any]:
        """Expose only this commander's current transaction and frozen decision clock."""
        return {
            "tick": self._committed.tick,
            "time_advances_only_after_turn": True,
            "pending_allocations": [
                {"allocation_id": key, "action": action.model_dump(mode="json")}
                for key, action in self._allocations.items()
                if key not in self._dispatched
            ],
        }

    def view(self) -> SimulationState:
        """Detached committed current-state view for the heuristic baseline."""
        state = self._committed.model_copy(deep=True)
        state.events = [e for e in state.events if e.tick <= state.tick]
        return state

    def observation(self) -> dict[str, Any]:
        """Current operational state, excluding future events and accounting-only fields."""
        state = self.view()
        active_rescue_tasks = {
            task.incident_id: task.id
            for task in state.tasks.values()
            if task.active and task.kind == "rescue" and task.incident_id is not None
        }
        return {
            "tick": state.tick,
            "city": state.city.model_dump(mode="json"),
            "incidents": {
                key: {
                    **incident.model_dump(
                        mode="json",
                        include={
                            "id",
                            "location",
                            "type",
                            "severity",
                            "trapped_people",
                            "injured_people",
                            "required_resources",
                            "deadline",
                            "work_remaining",
                            "status",
                            "created_at",
                            "reserved_patients",
                            "in_transit",
                        },
                    ),
                    "rescue_needed": bool(
                        incident.trapped_people
                        and incident.work_remaining
                        and incident.required_resources
                    ),
                    "rescue_actionable": bool(
                        incident.trapped_people
                        and incident.work_remaining
                        and incident.required_resources
                        and key not in active_rescue_tasks
                    ),
                    "active_rescue_task_id": active_rescue_tasks.get(key),
                    "transportable_patients": (
                        incident.injured_people - incident.reserved_patients
                    ),
                }
                for key, incident in state.incidents.items()
            },
            "resources": {
                key: resource.model_dump(mode="json", exclude={"busy_ticks", "available_ticks"})
                for key, resource in state.resources.items()
            },
            "hospitals": {
                key: hospital.model_dump(mode="json") for key, hospital in state.hospitals.items()
            },
            # Shelters have no Phase 2 action, but retain an empty field so the
            # observation remains reconstructable by strict offline fixtures.
            "shelters": {},
            "tasks": {
                key: task.model_dump(mode="json")
                for key, task in state.tasks.items()
                if task.active
            },
            "events": [event.model_dump(mode="json") for event in state.events],
        }

    def priority_observation(self) -> dict[str, Any]:
        """Return all current facts in a token-efficient columnar representation.

        The live commander only ranks incidents; deterministic code selects routes,
        resources, hospitals and patient counts. Infrastructure is nevertheless
        included in full so this remains a full-current-observation baseline. Each
        ``*_fields`` entry defines the order of values in the matching row list.
        """
        state = self.view()
        incidents = self.observation()["incidents"]
        incident_fields = [
            "id",
            "location",
            "type",
            "severity",
            "trapped_people",
            "injured_people",
            "required_resources",
            "deadline",
            "work_remaining",
            "status",
            "created_at",
            "reserved_patients",
            "in_transit",
            "rescue_needed",
            "rescue_actionable",
            "active_rescue_task_id",
            "transportable_patients",
        ]
        road_fields = ["source", "target", "travel_time", "status"]
        resource_fields = [
            "id",
            "type",
            "location",
            "capacity",
            "status",
            "task_id",
            "route",
            "edge_remaining",
        ]
        hospital_fields = [
            "id",
            "location",
            "beds",
            "capacity",
            "reserved_beds",
            "status",
        ]
        task_fields = [
            "id",
            "kind",
            "resource_ids",
            "destination",
            "created_at",
            "incident_id",
            "hospital_id",
            "patients",
            "stage",
            "status",
            "bed_reserved",
        ]
        return {
            "tick": state.tick,
            "encoding": "columnar rows use the matching *_fields order",
            "incident_fields": incident_fields,
            "incidents": [
                [incident[field] for field in incident_fields] for incident in incidents.values()
            ],
            "city_nodes": state.city.nodes,
            "road_fields": road_fields,
            "roads": [
                [road.source, road.target, road.travel_time, road.status]
                for road in state.city.roads
            ],
            "resource_fields": resource_fields,
            "resources": [
                [
                    resource.id,
                    resource.type,
                    resource.location,
                    resource.capacity,
                    resource.status,
                    resource.task_id,
                    resource.route,
                    resource.edge_remaining,
                ]
                for resource in state.resources.values()
            ],
            "hospital_fields": hospital_fields,
            "hospitals": [
                [
                    hospital.id,
                    hospital.location,
                    hospital.beds,
                    hospital.capacity,
                    hospital.reserved_beds,
                    hospital.status,
                ]
                for hospital in state.hospitals.values()
            ],
            "task_fields": task_fields,
            "active_tasks": [
                [
                    task.id,
                    task.kind,
                    task.resource_ids,
                    task.destination,
                    task.created_at,
                    task.incident_id,
                    task.hospital_id,
                    task.patients,
                    task.stage,
                    task.status,
                    task.bed_reserved,
                ]
                for task in state.tasks.values()
                if task.active
            ],
            "events": [event.model_dump(mode="json") for event in state.events],
        }

    @staticmethod
    def specifications() -> list[dict[str, Any]]:
        """JSON Schema function definitions for Chat Completions-compatible providers."""
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": DESCRIPTIONS[name],
                    "parameters": (
                        DISPATCH_SCHEMA
                        if name == "dispatch"
                        else _compact_schema(schema.model_json_schema())
                    ),
                },
            }
            for name, schema in TOOL_ARGUMENTS.items()
        ]

    @staticmethod
    def priority_specifications() -> list[dict[str, Any]]:
        """Expose only high-level judgment; low-level APIs remain replay-compatible."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "dispatch",
                    "description": DESCRIPTIONS["dispatch"],
                    "parameters": PRIORITY_DISPATCH_SCHEMA,
                },
            }
        ]

    def call_priority(self, name: str, arguments: str | dict[str, Any]) -> dict[str, Any]:
        """Enforce the model-facing permission boundary even for hallucinated calls."""
        if name == "dispatch":
            try:
                payload = json.loads(arguments) if isinstance(arguments, str) else arguments
                PriorityDispatchArgs.model_validate(payload)
            except (ValueError, TypeError, ValidationError):
                code = "invalid_priority_dispatch"
            else:
                return self.call(name, arguments)
        else:
            code = "tool_not_available_in_priority_mode"
        if self.end_turn_requested:
            code = "decision_already_finished"
        elif len(self.records) >= self.max_calls:
            code = "tool_budget_exhausted"
        result = {
            "ok": False,
            "code": code,
            "hint": "call dispatch once with prioritized_incident_ids and end_turn=true",
            "planning_context": self.planning_context(),
        }
        self.records.append(
            {"tick": self._committed.tick, "name": name, "arguments": arguments, "result": result}
        )
        return result

    def call(self, name: str, arguments: str | dict[str, Any]) -> dict[str, Any]:
        """Handle malformed/unknown tools safely and record every attempted call."""
        result: dict[str, Any]
        normalizations: list[str] = []
        if self.end_turn_requested:
            result = {"ok": False, "code": "decision_already_finished"}
        elif len(self.records) >= self.max_calls:
            result = {"ok": False, "code": "tool_budget_exhausted"}
        elif name not in TOOL_ARGUMENTS:
            result = {"ok": False, "code": "unknown_tool"}
        else:
            try:
                payload = json.loads(arguments) if isinstance(arguments, str) else arguments
                if name == "allocate_resource" and isinstance(payload, dict):
                    if isinstance(payload.get("action"), str):
                        # Decode one representational layer only, then apply the same
                        # strict action schema and feasibility checks as object input.
                        payload = dict(payload)
                        payload["action"] = json.loads(payload["action"])
                        normalizations.append("action_json_string")
                args = TOOL_ARGUMENTS[name].model_validate(payload)
            except (ValueError, TypeError, ValidationError):
                result = {"ok": False, "code": "invalid_tool_arguments"}
                if name == "allocate_resource":
                    result["hint"] = "action must be an object with kind and required action fields"
            else:
                try:
                    result = self._execute(name, args)
                except Exception:
                    # Tool failure is contained and observable; never echo exception secrets.
                    result = {"ok": False, "code": "tool_execution_error"}
        if normalizations:
            result["normalizations"] = normalizations
        if name in ("allocate_resource", "dispatch"):
            result["planning_context"] = self.planning_context()
        self.records.append(
            {"tick": self._committed.tick, "name": name, "arguments": arguments, "result": result}
        )
        return result

    def _execute(self, name: str, args: Model) -> dict[str, Any]:
        state = self._committed
        if name in ("get_incidents", "get_resources", "get_hospitals"):
            mapping = {
                "get_incidents": state.incidents,
                "get_resources": state.resources,
                "get_hospitals": state.hospitals,
            }[name]
            return {"ok": True, "data": [item.model_dump(mode="json") for item in mapping.values()]}
        if isinstance(args, RouteArgs):
            route = find_route(state.city, args.source, args.target)
            return {"ok": True, "data": route.model_dump(mode="json") if route else None}
        if isinstance(args, AllocateArgs):
            candidate = self._preview.model_copy(deep=True)
            result = Dispatcher(candidate).execute(args.action)
            if not result.accepted:
                feedback: dict[str, Any] = {"ok": False, "code": result.code}
                if result.code == "insufficient_patients":
                    incident = self._preview.incidents[args.action.incident_id]
                    feedback["available_patients"] = (
                        incident.injured_people - incident.reserved_patients
                    )
                    feedback["hint"] = (
                        "Trapped people cannot be transported; end turn to advance time."
                    )
                return feedback
            allocation_id = f"A{state.tick}-{len(self._allocations) + 1}"
            self._allocations[allocation_id] = args.action.model_copy(deep=True)
            self._preview = candidate
            return {"ok": True, "allocation_id": allocation_id}
        if isinstance(args, DispatchArgs):
            pending_ids = [key for key in self._allocations if key not in self._dispatched]
            if args.prioritized_incident_ids is not None:
                if pending_ids:
                    return {"ok": False, "code": "pending_allocations_exist"}
                candidate = self._committed.model_copy(deep=True)
                plan = PriorityPlanner(candidate).plan(args.prioritized_incident_ids)
                self._committed = candidate
                self._actions.extend(action.model_copy(deep=True) for action in plan.actions)
                self._priority_order = list(plan.effective_incident_order)
                self.end_turn_requested = args.end_turn
                return {
                    "ok": True,
                    "scheduled": bool(plan.actions),
                    "planning_mode": "deterministic_incident_priorities",
                    "end_turn": args.end_turn,
                    **plan.as_result(),
                }
            if args.actions is not None and pending_ids:
                return {"ok": False, "code": "pending_allocations_exist"}
            if not args.commit_pending and args.allocation_id not in self._allocations:
                if args.actions is None:
                    return {"ok": False, "code": "unknown_allocation"}
            if args.allocation_id in self._dispatched:
                return {"ok": False, "code": "already_dispatched"}
            allocation_ids = (
                pending_ids
                if args.commit_pending
                else [args.allocation_id]
                if args.allocation_id is not None
                else []
            )
            direct_actions = args.actions or []
            if not allocation_ids and not direct_actions and not args.end_turn:
                return {"ok": False, "code": "no_pending_allocations"}
            candidate = self._committed.model_copy(deep=True)
            for allocation_id in allocation_ids:
                result = Dispatcher(candidate).execute(self._allocations[allocation_id])
                if not result.accepted:
                    return {"ok": False, "code": result.code, "failed_allocation_id": allocation_id}
            for index, action in enumerate(direct_actions):
                result = Dispatcher(candidate).execute(action)
                if not result.accepted:
                    return {"ok": False, "code": result.code, "failed_action_index": index}
            # No transaction state changes until the entire batch passes validation.
            self._committed = candidate
            self._dispatched.update(allocation_ids)
            self._actions.extend(
                self._allocations[key].model_copy(deep=True) for key in allocation_ids
            )
            self._actions.extend(action.model_copy(deep=True) for action in direct_actions)
            self.end_turn_requested = args.end_turn
            return {
                "ok": True,
                "scheduled": bool(allocation_ids or direct_actions),
                "allocation_id": args.allocation_id,
                "allocation_ids": allocation_ids,
                "direct_action_count": len(direct_actions),
                "end_turn": args.end_turn,
            }
        raise RuntimeError("unsupported tool handler")

    def actions(self) -> list[Action]:
        """Return only explicitly dispatched actions, in the committed execution order."""
        return [a.model_copy(deep=True) for a in self._actions]

    def priority_order(self) -> list[str] | None:
        """Return the accepted high-level plan, if this decision used priority mode."""
        return None if self._priority_order is None else list(self._priority_order)
