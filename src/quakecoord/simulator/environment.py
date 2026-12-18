"""Discrete-time orchestration with validated actions and detached evaluation snapshots."""

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from quakecoord.config import Settings
from quakecoord.simulator.actions import ACTION_ADAPTER, Action, ActionResult
from quakecoord.simulator.base import Model
from quakecoord.simulator.city_map import RoadStatus
from quakecoord.simulator.dispatch import Dispatcher
from quakecoord.simulator.dynamics import (
    apply_event,
    execute_work,
    initialize_incident,
    move_resources,
    update_incidents,
    update_resources,
)
from quakecoord.simulator.events import EVENT_ADAPTER, Event, NewIncidentEvent
from quakecoord.simulator.incident import IncidentStatus
from quakecoord.simulator.metrics import Metrics, collect_metrics
from quakecoord.simulator.resource import ResourceStatus
from quakecoord.simulator.scenario import Difficulty, Scenario, generate_scenario
from quakecoord.simulator.state import SimulationState
from quakecoord.tools.routing import find_route

logger = logging.getLogger("quakecoord.simulator")


class StepResult(Model):
    """Detached tick result; no direct references into simulator private state."""

    tick: int
    done: bool
    action_results: list[ActionResult]
    events: list[Event]
    metrics: Metrics


class EarthquakeEnv:
    """Deterministic simulator. This object must not be passed to future Agent code.

    Commands submitted at boundary t are validated in input order and run during
    tick t+1. Work precedes movement; arrivals can perform work on the next tick.
    Infrastructure events occur after casualty processing and before metrics.
    """

    def __init__(
        self,
        seed: int = 42,
        scenario: Scenario | None = None,
        difficulty: Difficulty = "easy",
        max_ticks: int | None = None,
    ) -> None:
        original = generate_scenario(seed, difficulty) if scenario is None else scenario
        # Revalidate instead of trusting a mutable caller-owned model instance.
        self._scenario = Scenario.model_validate(original.model_dump(mode="json"))
        if max_ticks is not None:
            limit = Settings(max_ticks=max_ticks).max_ticks
            data = self._scenario.model_dump(mode="json")
            data["max_ticks"] = limit
            self._scenario = Scenario.model_validate(data)
        self._state = SimulationState(
            city=self._scenario.city.model_copy(deep=True),
            incidents={
                i.id: initialize_incident(i)
                for i in sorted(self._scenario.incidents, key=lambda x: x.id)
            },
            resources={
                r.id: r.model_copy(deep=True)
                for r in sorted(self._scenario.resources, key=lambda x: x.id)
            },
            hospitals={
                h.id: h.model_copy(deep=True)
                for h in sorted(self._scenario.hospitals, key=lambda x: x.id)
            },
            shelters={
                s.id: s.model_copy(deep=True)
                for s in sorted(self._scenario.shelters, key=lambda x: x.id)
            },
            events=sorted(
                [e.model_copy(deep=True) for e in self._scenario.events],
                key=lambda e: (e.tick, e.id),
            ),
        )
        self._trace: list[dict[str, Any]] = []
        self._update_termination()
        self.check_invariants()

    @property
    def tick(self) -> int:
        """Current completed simulation tick."""
        return self._state.tick

    @property
    def done(self) -> bool:
        """Whether all work/events finished or the configured horizon was reached."""
        return self._state.termination_reason is not None

    @property
    def metrics(self) -> Metrics:
        """Return fresh metric values, with no live mutable references."""
        s = self._state
        return collect_metrics(
            s.tick,
            list(s.incidents.values()),
            list(s.resources.values()),
            s.accepted_actions,
            s.rejected_actions,
            s.termination_reason,
        )

    def snapshot(self) -> SimulationState:
        """Full detached debug/evaluation snapshot; NOT an Agent observation API."""
        return self._state.model_copy(deep=True)

    def trace(self) -> list[dict[str, Any]]:
        """Return a JSON-compatible detached action/event/metric timeline."""
        return json.loads(json.dumps(self._trace))

    def schedule_event(self, event: Event | Mapping[str, Any]) -> None:
        """Inject a future event after validating all references without partial mutation."""
        if self.done:
            raise ValueError("environment is terminated")
        payload = event.model_dump(mode="json") if isinstance(event, Model) else event
        parsed = EVENT_ADAPTER.validate_python(payload)
        if parsed.tick <= self.tick:
            raise ValueError("events must be scheduled strictly in the future")
        if any(e.id == parsed.id for e in self._state.events):
            raise ValueError("duplicate event ID")
        ids = set(self._state.incidents)
        ids.update(e.incident.id for e in self._state.events if isinstance(e, NewIncidentEvent))
        self._scenario.validate_event(parsed, ids)
        self._state.events.append(parsed.model_copy(deep=True))
        self._state.events.sort(key=lambda e: (e.tick, e.id))
        self._scenario.events.append(parsed.model_copy(deep=True))

    def step(self, actions: Sequence[Action | Mapping[str, Any]] = ()) -> StepResult:
        """Validate commands, advance one tick, collect metrics and enforce invariants."""
        if self.done:
            raise RuntimeError("cannot step a terminated environment")
        state = self._state
        results: list[ActionResult] = []
        recorded: list[Any] = []
        dispatcher = Dispatcher(state)
        for raw in actions:
            payload = raw.model_dump(mode="json") if isinstance(raw, Model) else raw
            try:
                recorded.append(json.loads(json.dumps(payload, allow_nan=False)))
            except (TypeError, ValueError):
                recorded.append({"kind": "invalid_non_json"})
            try:
                action = ACTION_ADAPTER.validate_python(payload)
            except ValidationError:
                result = ActionResult(accepted=False, code="invalid_action_schema")
            else:
                result = dispatcher.execute(action)
            results.append(result)
            if result.accepted:
                state.accepted_actions += 1
            else:
                state.rejected_actions += 1
        state.tick += 1
        self._account_resource_time()
        execute_work(state)
        move_resources(state)
        update_resources(state)
        update_incidents(state)
        events = [e for e in state.events if e.tick == state.tick]
        for event in events:
            apply_event(state, event)
        self._update_termination()
        self.check_invariants()
        result = StepResult(
            tick=self.tick,
            done=self.done,
            action_results=results,
            events=events,
            metrics=self.metrics,
        ).model_copy(deep=True)
        self._trace.append(
            {"tick": self.tick, "actions": recorded, **result.model_dump(mode="json")}
        )
        logger.debug(
            "tick=%s accepted=%s done=%s", self.tick, sum(r.accepted for r in results), self.done
        )
        return result

    def _account_resource_time(self) -> None:
        """Charge available and productive resource-ticks using start-of-tick state.

        Traveling on an open edge and actionable work count as busy. Resources
        blocked by infrastructure or waiting for a rescue partner do not.
        """
        state = self._state
        for resource in state.resources.values():
            if resource.status == ResourceStatus.BROKEN:
                continue
            resource.available_ticks += 1
            if resource.route:
                road = state.city.road(resource.location, resource.route[0])
                if road.status != RoadStatus.BLOCKED:
                    resource.busy_ticks += 1
                continue
            task = state.tasks.get(resource.task_id)
            if task is None or not task.active or resource.location != task.destination:
                continue
            if task.kind == "rescue":
                if all(
                    not state.resources[rid].route
                    and state.resources[rid].location == task.destination
                    and state.resources[rid].status != ResourceStatus.BROKEN
                    for rid in task.resource_ids
                ):
                    resource.busy_ticks += 1
            elif task.kind == "transport" and task.bed_reserved:
                hospital = state.hospitals[task.hospital_id]
                if task.stage == "delivery" or find_route(
                    state.city, resource.location, hospital.location
                ):
                    resource.busy_ticks += 1

    def _update_termination(self) -> None:
        s = self._state
        if s.tick >= self._scenario.max_ticks:
            s.termination_reason = "max_ticks"
        elif (
            all(i.status != IncidentStatus.ACTIVE for i in s.incidents.values())
            and not any(t.active for t in s.tasks.values())
            and not any(r.route for r in s.resources.values())
            and not any(e.tick > s.tick for e in s.events)
        ):
            s.termination_reason = "all_incidents_terminal"

    def check_invariants(self) -> None:
        """Raise on population loss, invalid reservations or duplicate resource ownership."""
        s = self._state
        owners: dict[str, str] = {}
        for task in s.tasks.values():
            if not task.active:
                continue
            for resource_id in task.resource_ids:
                if resource_id in owners or s.resources[resource_id].task_id != task.id:
                    raise RuntimeError("duplicate or inconsistent resource assignment")
                owners[resource_id] = task.id
        for resource in s.resources.values():
            if resource.task_id != owners.get(resource.id):
                raise RuntimeError("orphan resource assignment")
            if resource.status == ResourceStatus.AVAILABLE and (resource.task_id or resource.route):
                raise RuntimeError("busy resource marked available")
            if resource.busy_ticks > resource.available_ticks:
                raise RuntimeError("invalid utilization accounting")
        for incident in s.incidents.values():
            conserved = (
                incident.trapped_people
                + incident.injured_people
                + incident.in_transit
                + incident.treated_people
                + incident.fatalities
            )
            if conserved != incident.initial_people:
                raise RuntimeError("population not conserved")
            transports = [
                t
                for t in s.tasks.values()
                if t.active and t.kind == "transport" and t.incident_id == incident.id
            ]
            reserved = sum(t.patients for t in transports if t.stage == "pickup")
            onboard = sum(t.patients for t in transports if t.stage == "delivery")
            if (
                reserved != incident.reserved_patients
                or reserved > incident.injured_people
                or onboard != incident.in_transit
            ):
                raise RuntimeError("patient reservation mismatch")
        for hospital in s.hospitals.values():
            reserved = sum(
                t.patients
                for t in s.tasks.values()
                if t.active and t.bed_reserved and t.hospital_id == hospital.id
            )
            if reserved != hospital.reserved_beds:
                raise RuntimeError("hospital reservation mismatch")
            if reserved > max(0, hospital.capacity - hospital.beds):
                raise RuntimeError("hospital reservations exceed remaining capacity")

    def export_run(self, directory: str | Path) -> None:
        """Write realized input, replayable trace, final state and summary metrics."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        self._scenario.save(target / "scenario.json")
        (target / "trace.jsonl").write_text(
            "".join(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                for record in self._trace
            ),
            encoding="utf-8",
        )
        (target / "final_state.json").write_text(
            self._state.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (target / "metrics.json").write_text(
            self.metrics.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
