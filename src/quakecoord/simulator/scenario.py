"""Versioned, self-contained scenario definitions and deterministic generators."""

import json
import random
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from quakecoord.simulator.base import Identifier, Model, PositiveCount
from quakecoord.simulator.city_map import CityMap, Road, RoadStatus
from quakecoord.simulator.events import (
    AftershockEvent,
    Event,
    HospitalEvent,
    NewIncidentEvent,
    ResourceEvent,
    RoadEvent,
)
from quakecoord.simulator.hospital import Hospital
from quakecoord.simulator.incident import Incident, IncidentStatus, IncidentType
from quakecoord.simulator.resource import Resource, ResourceStatus, ResourceType
from quakecoord.simulator.shelter import Shelter

Difficulty = Literal["easy", "medium", "hard", "extreme"]


def validate_initial_incident(incident: Incident, created_at: int = 0) -> None:
    """Reject runtime state in fixtures and establish incident feasibility semantics."""
    runtime_counts = (
        incident.created_at,
        incident.reserved_patients,
        incident.in_transit,
        incident.rescued_people,
        incident.treated_people,
        incident.fatalities,
        incident.initial_people,
        incident.initial_trapped,
    )
    if any(runtime_counts) or incident.first_response_at is not None:
        raise ValueError("scenario incidents must not contain runtime state")
    if incident.status != IncidentStatus.ACTIVE:
        raise ValueError("initial incidents must be active")
    if incident.trapped_people + incident.injured_people == 0 or incident.deadline <= created_at:
        raise ValueError("incident needs people and a future deadline")
    if incident.trapped_people:
        required = (
            ResourceType.FIRE_TRUCK
            if incident.type == IncidentType.FIRE
            else ResourceType.RESCUE_TEAM
        )
        if incident.type == IncidentType.MEDICAL or required not in incident.required_resources:
            raise ValueError("trapped people require a rescue team or fire truck")
    if incident.required_resources and not incident.work_remaining:
        raise ValueError("required rescue work must be positive")
    if ResourceType.AMBULANCE in incident.required_resources:
        raise ValueError("ambulances use transport actions, not rescue requirements")


class Scenario(Model):
    """Input-only scenario, independent of global random state and wall clock."""

    schema_version: Literal["1.0"] = "1.0"
    id: Identifier
    seed: int
    difficulty: Difficulty = "easy"
    max_ticks: PositiveCount = 120
    city: CityMap
    incidents: list[Incident] = Field(default_factory=list)
    resources: list[Resource] = Field(default_factory=list)
    hospitals: list[Hospital] = Field(default_factory=list)
    shelters: list[Shelter] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_references(self) -> "Scenario":
        """Validate every reference, duplicate ID and initial runtime field."""
        for objects in (self.incidents, self.resources, self.hospitals, self.shelters, self.events):
            ids = [item.id for item in objects]
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate entity ID")
        for obj in [*self.incidents, *self.resources, *self.hospitals, *self.shelters]:
            if obj.location not in self.city.nodes:
                raise ValueError("entity references unknown node")
        for incident in self.incidents:
            validate_initial_incident(incident)
        for resource in self.resources:
            if (
                resource.task_id
                or resource.route
                or resource.edge_remaining
                or resource.busy_ticks
                or resource.available_ticks
                or resource.status not in (ResourceStatus.AVAILABLE, ResourceStatus.BROKEN)
            ):
                raise ValueError("scenario resources must be idle or broken without runtime state")
        if any(h.reserved_beds or h.beds > h.capacity for h in self.hospitals):
            raise ValueError("initial hospitals cannot have reservations or excess occupancy")
        incident_ids = {i.id for i in self.incidents}
        for event in sorted(self.events, key=lambda e: (e.tick, e.id)):
            self.validate_event(event, incident_ids)
            if isinstance(event, NewIncidentEvent):
                incident_ids.add(event.incident.id)
        return self

    def validate_event(self, event: Event, incident_ids: set[str]) -> None:
        """Validate scheduled and manually injected events before any mutation."""
        if event.tick > self.max_ticks:
            raise ValueError("event occurs after horizon")
        hospital_ids = {h.id for h in self.hospitals}
        resource_ids = {r.id for r in self.resources}
        if isinstance(event, RoadEvent) and not self.city.road(event.source, event.target):
            raise ValueError("unknown road")
        if isinstance(event, HospitalEvent) and event.hospital_id not in hospital_ids:
            raise ValueError("unknown hospital")
        if isinstance(event, ResourceEvent) and event.resource_id not in resource_ids:
            raise ValueError("unknown resource")
        if isinstance(event, NewIncidentEvent):
            if event.incident.id in incident_ids or event.incident.location not in self.city.nodes:
                raise ValueError("new incident ID or location invalid")
            validate_initial_incident(event.incident, event.tick)
        if isinstance(event, AftershockEvent):
            if any(not self.city.road(*edge) for edge in event.blocked_roads):
                raise ValueError("aftershock references unknown road")
            if not set(event.hospital_capacities).issubset(hospital_ids):
                raise ValueError("aftershock references unknown hospital")
            if not set(event.broken_resources).issubset(resource_ids):
                raise ValueError("aftershock references unknown resource")

    @classmethod
    def load(cls, path: str | Path) -> "Scenario":
        """Load and validate a standalone JSON scenario."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def save(self, path: str | Path) -> None:
        """Write a portable fixture with all realized random choices included."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")


def generate_scenario(seed: int = 42, difficulty: Difficulty = "easy") -> Scenario:
    """Create a seeded 4x4 city with heterogeneous emergencies and resource shortages."""
    if difficulty not in ("easy", "medium", "hard", "extreme"):
        raise ValueError("unknown difficulty")
    rng = random.Random(seed)
    level = ("easy", "medium", "hard", "extreme").index(difficulty)
    count = (3, 6, 10, 16)[level]
    nodes = [f"N{i:02d}" for i in range(16)]
    roads = []
    for row in range(4):
        for col in range(4):
            idx = row * 4 + col
            for nxt in ([idx + 1] if col < 3 else []) + ([idx + 4] if row < 3 else []):
                status = RoadStatus.OPEN
                if rng.random() < 0.15:
                    status = RoadStatus.CONGESTED
                if level >= 2 and rng.random() < 0.1:
                    status = RoadStatus.BLOCKED
                roads.append(
                    Road(
                        source=nodes[idx],
                        target=nodes[nxt],
                        travel_time=rng.randint(1, 3),
                        status=status,
                    )
                )
    incidents = []
    for idx in range(count):
        kind = (IncidentType.COLLAPSE, IncidentType.FIRE, IncidentType.MEDICAL)[idx % 3]
        requirements = {}
        trapped = 0
        if kind != IncidentType.MEDICAL:
            primary = (
                ResourceType.RESCUE_TEAM
                if kind == IncidentType.COLLAPSE
                else ResourceType.FIRE_TRUCK
            )
            requirements[primary] = 1
            trapped = rng.randint(1, 5 + level * 2)
            if kind == IncidentType.COLLAPSE:
                requirements[ResourceType.EXCAVATOR] = 1 + (level >= 2 and idx % 2 == 0)
        incidents.append(
            Incident(
                id=f"I{idx:02d}",
                location=rng.choice(nodes[1:]),
                type=kind,
                severity=rng.randint(1, 5),
                trapped_people=trapped,
                injured_people=rng.randint(1, 4),
                required_resources=requirements,
                deadline=rng.randint(50, 90) - level * 8,
                work_remaining=rng.randint(2, 6) if requirements else 0,
            )
        )
    resources = []
    for resource_type in ResourceType:
        # Sufficient simultaneous rescue groups in easy; increasingly scarce thereafter.
        number = (3 if resource_type == ResourceType.AMBULANCE else 2) if level < 2 else 2
        for idx in range(number):
            resources.append(
                Resource(
                    id=f"{resource_type.value.lower()}-{idx}",
                    type=resource_type,
                    location=nodes[0],
                    capacity=4 if resource_type == ResourceType.AMBULANCE else 1,
                )
            )
    hospitals = [
        Hospital(id="H0", location=nodes[0], capacity=120 if level == 0 else 15),
        Hospital(id="H1", location=nodes[-1], capacity=120 if level == 0 else 12),
    ]
    events: list[Event] = []
    if level >= 1:
        events.append(
            NewIncidentEvent(
                id="E-new",
                tick=12,
                incident=Incident(
                    id="I-new",
                    location=nodes[6],
                    type=IncidentType.MEDICAL,
                    injured_people=2,
                    deadline=70,
                    work_remaining=0,
                ),
            )
        )
    if level >= 2:
        events.append(
            RoadEvent(
                id="E-road", tick=14, source=nodes[5], target=nodes[6], status=RoadStatus.BLOCKED
            )
        )
    if level == 3:
        events.extend(
            [
                AftershockEvent(
                    id="E-aftershock",
                    tick=20,
                    blocked_roads=[(nodes[9], nodes[10])],
                    hospital_capacities={"H1": 2},
                    broken_resources=["excavator-0"],
                ),
                ResourceEvent(id="E-repair", tick=32, resource_id="excavator-0", broken=False),
                HospitalEvent(
                    id="E-hospital", tick=28, hospital_id="H0", capacity=0, status="FAILED"
                ),
            ]
        )
    return Scenario(
        id=f"{difficulty}-{seed}",
        seed=seed,
        difficulty=difficulty,
        city=CityMap(nodes=nodes, roads=roads),
        incidents=incidents,
        resources=resources,
        hospitals=hospitals,
        shelters=[Shelter(id="S0", location=nodes[3], capacity=100)],
        events=events,
    )


def generate_suite(directory: str | Path, per_difficulty: int = 5, seed: int = 42) -> list[Path]:
    """Persist realized scenarios and a manifest; Phase 1 defaults to twenty fixtures."""
    if per_difficulty < 1:
        raise ValueError("per_difficulty must be positive")
    root = Path(directory)
    paths = []
    for offset, difficulty in enumerate(("easy", "medium", "hard", "extreme")):
        for idx in range(per_difficulty):
            scenario = generate_scenario(seed + offset * 100 + idx, difficulty)
            path = root / difficulty / f"{scenario.id}.json"
            scenario.save(path)
            paths.append(path)
    manifest = {
        "schema_version": "1.0",
        "generator_version": "1.0",
        "scenarios": [p.relative_to(root).as_posix() for p in paths],
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return paths
