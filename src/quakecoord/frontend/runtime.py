"""Stateful, deterministic dashboard session independent of Streamlit reruns."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, NamedTuple

from quakecoord.agents.base import AgentRole
from quakecoord.evaluation.benchmark import load_benchmark
from quakecoord.frontend.models import (
    AgentView,
    DashboardFrame,
    EventView,
    FacilityView,
    IncidentView,
    NodeView,
    PlanView,
    ResourceView,
    RoadView,
    TaskView,
)
from quakecoord.simulator.environment import EarthquakeEnv, StepResult
from quakecoord.simulator.events import AftershockEvent, Event
from quakecoord.simulator.hospital import FacilityStatus
from quakecoord.simulator.incident import IncidentStatus
from quakecoord.simulator.resource import ResourceStatus
from quakecoord.simulator.scenario import Scenario
from quakecoord.tools.commander import CommanderTools
from quakecoord.workflows.graph import CoordinationStrategy, MultiAgentController


class ScenarioOption(NamedTuple):
    """Small immutable catalog entry for selection widgets."""

    id: str
    difficulty: str
    incidents: int
    events: int


def scenario_catalog(manifest: str | Path) -> tuple[ScenarioOption, ...]:
    """Load the frozen benchmark into stable, human-readable selector entries."""
    return tuple(
        ScenarioOption(
            id=scenario.id,
            difficulty=scenario.difficulty,
            incidents=len(scenario.incidents),
            events=len(scenario.events),
        )
        for scenario in load_benchmark(manifest)
    )


def load_selected_scenario(manifest: str | Path, scenario_id: str) -> Scenario:
    """Return one detached scenario and reject unknown selector values."""
    for scenario in load_benchmark(manifest):
        if scenario.id == scenario_id:
            return scenario.model_copy(deep=True)
    raise ValueError("unknown dashboard scenario")


class DashboardSession:
    """Own one simulator/controller pair and capture immutable display frames.

    The dashboard is an evaluator/operator surface and may inspect detached snapshots.
    Those snapshots are never passed to role agents, which continue to use the existing
    observation and capability gateways.
    """

    def __init__(
        self,
        scenario: Scenario,
        strategy: CoordinationStrategy | str = CoordinationStrategy.CENTRALIZED,
    ) -> None:
        self.scenario = scenario.model_copy(deep=True)
        self.strategy = CoordinationStrategy(strategy)
        self.env = EarthquakeEnv(scenario=self.scenario)
        self.controller = MultiAgentController(strategy=self.strategy)
        self.tool_records: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []
        self.applied_events: list[Event] = []
        self.manual_event_ids: set[str] = set()
        self.frames: list[DashboardFrame] = []
        self._manual_sequence = 0
        self._capture_frame()

    @property
    def current_frame(self) -> DashboardFrame:
        """Return a detached copy of the latest frame."""
        return self.frames[-1].model_copy(deep=True)

    def step(self) -> DashboardFrame:
        """Run exactly one controller decision and simulator tick."""
        if self.env.done:
            return self.current_frame
        gateway = CommanderTools(self.env.snapshot())
        try:
            self.controller.decide(gateway)
        except Exception as error:
            self.errors.append(
                {
                    "tick": self.env.tick,
                    "code": "controller_error",
                    "exception_type": type(error).__name__,
                }
            )
        self.tool_records.extend(json.loads(json.dumps(gateway.records)))
        result = self.env.step(gateway.actions())
        self.applied_events.extend(event.model_copy(deep=True) for event in result.events)
        return self._capture_frame(result)

    def run_to_completion(self) -> DashboardFrame:
        """Advance until the simulator's own deterministic termination condition."""
        while not self.env.done:
            self.step()
        return self.current_frame

    def inject_aftershock(self) -> AftershockEvent:
        """Schedule one deterministic compound event for the next tick.

        Targets are selected from the current detached state. At least one operational
        fact must change; terminated sessions and exhausted target sets are rejected.
        """
        if self.env.done:
            raise ValueError("cannot inject an event after termination")
        state = self.env.snapshot()
        roads = sorted(
            (road for road in state.city.roads if road.status.value != "BLOCKED"),
            key=lambda road: road.key,
        )
        hospitals = sorted(
            (
                hospital
                for hospital in state.hospitals.values()
                if hospital.status == FacilityStatus.OPEN
            ),
            key=lambda hospital: hospital.id,
        )
        resources = sorted(
            (
                resource
                for resource in state.resources.values()
                if resource.status != ResourceStatus.BROKEN
            ),
            key=lambda resource: resource.id,
        )
        blocked_roads = [roads[0].key] if roads else []
        hospital_capacities = (
            {
                hospitals[0].id: max(
                    hospitals[0].beds,
                    hospitals[0].capacity // 2,
                )
            }
            if hospitals
            else {}
        )
        broken_resources = [resources[0].id] if resources else []
        if not (blocked_roads or hospital_capacities or broken_resources):
            raise ValueError("no aftershock target remains")
        self._manual_sequence += 1
        event = AftershockEvent(
            id=f"UI-aftershock-{self._manual_sequence}",
            tick=self.env.tick + 1,
            blocked_roads=blocked_roads,
            hospital_capacities=hospital_capacities,
            broken_resources=broken_resources,
        )
        self.env.schedule_event(event)
        self.manual_event_ids.add(event.id)
        return event.model_copy(deep=True)

    def communication_rows(self, until_tick: int | None = None) -> list[dict[str, Any]]:
        """Return JSON-safe structured messages up to the selected historical tick."""
        messages = self.controller.message_trace
        if until_tick is not None:
            messages = [message for message in messages if message.timestamp <= until_tick]
        return [
            {
                **message.model_dump(mode="json"),
                "content": json.dumps(message.content, ensure_ascii=False, sort_keys=True),
            }
            for message in messages
        ]

    def plan_rows(self, until_tick: int | None = None) -> list[dict[str, Any]]:
        """Return plan lineage up to the selected frame."""
        plans = self.controller.plan_versions
        if until_tick is not None:
            plans = [plan for plan in plans if plan.created_at <= until_tick]
        return [plan.model_dump(mode="json") for plan in plans]

    def replan_rows(self, until_tick: int | None = None) -> list[dict[str, Any]]:
        """Return event-to-plan audit rows up to the selected frame."""
        audits = self.controller.replan_audits
        if until_tick is not None:
            audits = [audit for audit in audits if audit.detected_at <= until_tick]
        return [audit.model_dump(mode="json") for audit in audits]

    def export_trace(self) -> dict[str, Any]:
        """Build a portable operator trace without credentials or live objects."""
        return {
            "schema_version": "phase11-v1",
            "scenario": self.scenario.model_dump(mode="json"),
            "strategy": self.strategy.value,
            "manual_event_ids": sorted(self.manual_event_ids),
            "frames": [frame.model_dump(mode="json") for frame in self.frames],
            "communication": self.communication_rows(),
            "plans": self.plan_rows(),
            "replans": self.replan_rows(),
            "tool_records": json.loads(json.dumps(self.tool_records)),
            "errors": json.loads(json.dumps(self.errors)),
        }

    def _capture_frame(self, result: StepResult | None = None) -> DashboardFrame:
        state = self.env.snapshot()
        side = max(1, math.ceil(math.sqrt(len(state.city.nodes))))
        positions = {
            node: (float(index % side), float(side - 1 - index // side))
            for index, node in enumerate(state.city.nodes)
        }
        nodes = []
        for node in state.city.nodes:
            x, y = positions[node]
            nodes.append(
                NodeView(
                    id=node,
                    x=x,
                    y=y,
                    active_incidents=sum(
                        incident.location == node and incident.status == IncidentStatus.ACTIVE
                        for incident in state.incidents.values()
                    ),
                    resources=sum(
                        resource.location == node for resource in state.resources.values()
                    ),
                    hospitals=sum(
                        hospital.location == node for hospital in state.hospitals.values()
                    ),
                    shelters=sum(shelter.location == node for shelter in state.shelters.values()),
                )
            )
        incidents = tuple(
            IncidentView(
                id=incident.id,
                location=incident.location,
                type=incident.type,
                severity=incident.severity,
                status=incident.status,
                trapped=incident.trapped_people,
                injured=incident.injured_people,
                in_transit=incident.in_transit,
                treated=incident.treated_people,
                fatalities=incident.fatalities,
                deadline=incident.deadline,
            )
            for incident in sorted(state.incidents.values(), key=lambda item: item.id)
        )
        resources = tuple(
            ResourceView(
                id=resource.id,
                type=resource.type,
                location=resource.location,
                status=resource.status,
                task_id=resource.task_id,
                route=tuple(resource.route),
            )
            for resource in sorted(state.resources.values(), key=lambda item: item.id)
        )
        facilities = tuple(
            [
                FacilityView(
                    id=hospital.id,
                    kind="HOSPITAL",
                    location=hospital.location,
                    status=hospital.status.value,
                    capacity=hospital.capacity,
                    occupied=hospital.beds,
                    reserved=hospital.reserved_beds,
                    available=hospital.available_beds,
                )
                for hospital in sorted(state.hospitals.values(), key=lambda item: item.id)
            ]
            + [
                FacilityView(
                    id=shelter.id,
                    kind="SHELTER",
                    location=shelter.location,
                    status=shelter.status.value,
                    capacity=shelter.capacity,
                    occupied=shelter.occupants,
                    reserved=0,
                    available=shelter.available_spaces,
                )
                for shelter in sorted(state.shelters.values(), key=lambda item: item.id)
            ]
        )
        tasks = tuple(
            TaskView(
                id=task.id,
                kind=task.kind,
                status=task.status,
                incident_id=task.incident_id,
                resource_ids=tuple(task.resource_ids),
                destination=task.destination,
                hospital_id=task.hospital_id,
                patients=task.patients,
                stage=task.stage,
            )
            for task in sorted(state.tasks.values(), key=lambda item: item.id)
        )
        agents = tuple(self._agent_views(state.tick, self.env.done))
        events = tuple(
            EventView(
                id=event.id,
                tick=event.tick,
                kind=event.kind,
                source="MANUAL" if event.id in self.manual_event_ids else "SCENARIO",
                details={
                    key: value
                    for key, value in event.model_dump(mode="json").items()
                    if key not in {"id", "tick", "kind"}
                },
            )
            for event in self.applied_events
            if event.tick <= state.tick
        )
        current_plan = None
        if self.controller.plan_versions:
            plan = self.controller.plan_versions[-1]
            current_plan = PlanView(
                plan_id=plan.plan_id,
                version=plan.version,
                parent_plan_id=plan.parent_plan_id,
                created_at=plan.created_at,
                trigger=plan.trigger,
                replan_id=plan.replan_id,
                affected_task_ids=plan.affected_task_ids,
                action_count=len(plan.actions),
                status=plan.status,
            )
        frame = DashboardFrame(
            scenario_id=self.scenario.id,
            difficulty=self.scenario.difficulty,
            strategy=self.strategy.value,
            tick=state.tick,
            done=self.env.done,
            termination_reason=state.termination_reason,
            nodes=tuple(nodes),
            roads=tuple(
                RoadView(
                    source=road.source,
                    target=road.target,
                    status=road.status,
                    travel_time=road.travel_time,
                )
                for road in sorted(state.city.roads, key=lambda item: item.key)
            ),
            incidents=incidents,
            resources=resources,
            facilities=facilities,
            tasks=tasks,
            agents=agents,
            events=events,
            current_plan=current_plan,
            message_count=len(self.controller.message_trace),
            replan_count=len(self.controller.replan_audits),
            controller_errors=len(self.errors),
            metrics=result.metrics if result is not None else self.env.metrics,
        )
        self.frames.append(frame)
        return frame.model_copy(deep=True)

    def _agent_views(self, tick: int, done: bool) -> list[AgentView]:
        agents = (
            self.controller.coordinator,
            self.controller.rescue,
            self.controller.medical,
            self.controller.traffic,
            self.controller.logistics,
        )
        rows = []
        for agent in agents:
            local = agent.state
            status = (
                "COMPLETED"
                if done
                else "ACTIVE"
                if local.last_tick == tick or (tick == 0 and local.turns > 0)
                else "IDLE"
            )
            rows.append(
                AgentView(
                    role=AgentRole(agent.role),
                    status=status,
                    turns=local.turns,
                    last_tick=local.last_tick,
                    messages_sent=local.messages_sent,
                    messages_received=local.messages_received,
                    tool_calls=local.tool_calls,
                    blackboard_writes=local.blackboard_writes,
                    blackboard_reads=local.blackboard_reads,
                )
            )
        return rows
