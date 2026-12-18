"""Infrastructure failures, event validation, deterministic timing and recovery."""

import pytest
from pydantic import ValidationError

from quakecoord.simulator.actions import MoveAction, RescueAction, TransportAction
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.events import (
    AftershockEvent,
    HospitalEvent,
    NewIncidentEvent,
    ResourceEvent,
    RoadEvent,
)
from quakecoord.simulator.incident import Incident
from quakecoord.simulator.scenario import Scenario


def test_road_collapses_mid_edge_then_reopens(scenario: Scenario) -> None:
    scenario.city.road("A", "B").travel_time = 3
    scenario.events = [
        RoadEvent(id="E1", tick=1, source="A", target="B", status="BLOCKED"),
        RoadEvent(id="E2", tick=3, source="A", target="B", status="OPEN"),
    ]
    env = EarthquakeEnv(scenario=scenario)
    result = env.step([MoveAction(resource_id="R", destination="B")])
    assert result.events[0].kind == "road"
    assert env.snapshot().resources["R"].edge_remaining == 2
    env.step([])
    assert env.snapshot().resources["R"].edge_remaining == 2
    assert env.snapshot().resources["R"].status == "WAITING"
    # Cannot erase mid-edge progress with cancellation.
    rejected = env.step([{"kind": "cancel", "task_id": "T00001"}])
    assert rejected.action_results[0].code == "resource_inside_edge"
    env.step([])
    assert env.snapshot().resources["R"].edge_remaining == 1
    env.step([])
    assert env.snapshot().resources["R"].location == "B"
    assert env.snapshot().resources["R"].busy_ticks == 3  # blocked ticks excluded


def test_breakdown_pauses_entire_rescue_team_until_repair(scenario: Scenario) -> None:
    scenario.events = [
        ResourceEvent(id="E1", tick=1, resource_id="E"),
        ResourceEvent(id="E2", tick=3, resource_id="E", broken=False),
    ]
    env = EarthquakeEnv(scenario=scenario)
    env.step([RescueAction(incident_id="I", resource_ids=["R", "E"])])
    env.step([])
    env.step([])
    assert env.snapshot().incidents["I"].work_remaining == 2
    assert env.snapshot().resources["E"].task_id == "T00001"
    env.step([])
    env.step([])
    assert env.snapshot().incidents["I"].rescued_people == 2
    assert env.snapshot().resources["E"].available_ticks == 3
    assert env.snapshot().resources["R"].busy_ticks == 3


def test_breakdown_does_not_teleport_onboard_patients(scenario: Scenario) -> None:
    scenario.events = [
        ResourceEvent(id="E1", tick=1, resource_id="M"),
        ResourceEvent(id="E2", tick=3, resource_id="M", broken=False),
    ]
    env = EarthquakeEnv(scenario=scenario)
    env.step([TransportAction(incident_id="I", resource_id="M", hospital_id="H", patients=1)])
    env.step([])
    assert env.snapshot().incidents["I"].in_transit == 1
    assert env.snapshot().resources["M"].location == "B"
    env.step([])
    env.step([])
    env.step([])
    assert env.snapshot().incidents["I"].treated_people == 1


def test_hospital_failure_invalidates_reservation_and_manual_reroute(scenario: Scenario) -> None:
    scenario.events = [HospitalEvent(id="E1", tick=1, hospital_id="H", capacity=0, status="FAILED")]
    env = EarthquakeEnv(scenario=scenario)
    env.step([TransportAction(incident_id="I", resource_id="M", hospital_id="H", patients=1)])
    assert env.snapshot().hospitals["H"].reserved_beds == 0
    assert not env.snapshot().tasks["T00001"].bed_reserved
    result = env.step([{"kind": "reroute", "task_id": "T00001", "hospital_id": "H2"}])
    assert result.action_results[0].code == "resource_inside_edge"
    result = env.step([{"kind": "cancel", "task_id": "T00001"}])
    assert result.action_results[0].code == "patients_onboard_use_reroute"
    assert env.snapshot().resources["M"].status == "WAITING"
    assert env.snapshot().incidents["I"].in_transit == 1
    result = env.step([{"kind": "reroute", "task_id": "T00001", "hospital_id": "H2"}])
    assert result.action_results[0].accepted
    for _ in range(3):
        env.step([])
    assert env.snapshot().incidents["I"].treated_people == 1
    assert env.snapshot().hospitals["H2"].beds == 1
    assert env.snapshot().hospitals["H"].beds == 0


def test_hospital_shrink_retains_only_feasible_reservations(scenario: Scenario) -> None:
    scenario.incidents[0].injured_people = 3
    scenario.resources[3].location = "A"
    scenario.city.road("A", "B").travel_time = 3
    scenario.events = [HospitalEvent(id="E1", tick=1, hospital_id="H", capacity=1)]
    env = EarthquakeEnv(scenario=scenario)
    env.step(
        [
            TransportAction(incident_id="I", resource_id=r, hospital_id="H", patients=1)
            for r in ["M", "M2"]
        ]
    )
    assert env.snapshot().hospitals["H"].reserved_beds == 1
    assert env.snapshot().tasks["T00001"].bed_reserved
    assert not env.snapshot().tasks["T00002"].bed_reserved
    env.check_invariants()


def test_capacity_below_existing_occupancy_is_not_fake_casualty(scenario: Scenario) -> None:
    scenario.hospitals[0].beds = 3
    scenario.events = [HospitalEvent(id="E1", tick=1, hospital_id="H", capacity=1)]
    env = EarthquakeEnv(scenario=scenario)
    env.step([])
    assert env.snapshot().hospitals["H"].available_beds == 0
    assert env.snapshot().hospitals["H"].beds == 3
    assert env.metrics.fatalities == 0


def test_new_incident_prevents_premature_termination(scenario: Scenario) -> None:
    scenario.incidents = []
    scenario.events = [
        NewIncidentEvent(
            id="new",
            tick=3,
            incident=Incident(id="J", location="B", type="MEDICAL", injured_people=4, deadline=6),
        )
    ]
    env = EarthquakeEnv(scenario=scenario)
    assert not env.done
    env.step([])
    env.step([])
    assert env.metrics.total_people == 0
    env.step([])
    assert env.metrics.total_people == 4
    assert env.snapshot().incidents["J"].created_at == 3
    while not env.done:
        env.step([])
    assert env.tick == 6 and env.metrics.fatalities == 4


def test_aftershock_changes_all_targets_same_tick(scenario: Scenario) -> None:
    scenario.events = [
        AftershockEvent(
            id="shock",
            tick=1,
            blocked_roads=[("A", "B")],
            hospital_capacities={"H": 1},
            broken_resources=["E"],
        )
    ]
    env = EarthquakeEnv(scenario=scenario)
    result = env.step([])
    assert len(result.events) == 1
    snapshot = env.snapshot()
    assert snapshot.city.road("A", "B").status == "BLOCKED"
    assert snapshot.hospitals["H"].capacity == 1
    assert snapshot.resources["E"].status == "BROKEN"


@pytest.mark.parametrize(
    "event",
    [
        {"kind": "road", "id": "x", "tick": 1, "source": "A", "target": "C", "status": "BLOCKED"},
        {"kind": "hospital", "id": "x", "tick": 1, "hospital_id": "missing", "capacity": 1},
        {"kind": "resource", "id": "x", "tick": 1, "resource_id": "missing"},
        {"kind": "aftershock", "id": "x", "tick": 1, "blocked_roads": [["A", "C"]]},
        {"kind": "aftershock", "id": "x", "tick": 1, "hospital_capacities": {"missing": 1}},
        {"kind": "aftershock", "id": "x", "tick": 1, "broken_resources": ["missing"]},
        {"kind": "resource", "id": "x", "tick": 100, "resource_id": "R"},
        {"kind": "resource", "id": "x", "tick": 0, "resource_id": "R"},
    ],
)
def test_invalid_event_rejected_atomically(scenario: Scenario, event: dict) -> None:
    env = EarthquakeEnv(scenario=scenario)
    before = env.snapshot()
    with pytest.raises((ValidationError, ValueError)):
        env.schedule_event(event)
    assert env.snapshot() == before


def test_injected_event_copy_and_duplicate_validation(scenario: Scenario) -> None:
    env = EarthquakeEnv(scenario=scenario)
    event = ResourceEvent(id="x", tick=2, resource_id="R")
    env.schedule_event(event)
    event.resource_id = "E"
    with pytest.raises(ValueError, match="duplicate"):
        env.schedule_event(event)
    env.step([])
    with pytest.raises(ValueError, match="future"):
        env.schedule_event(ResourceEvent(id="past", tick=1, resource_id="R"))
    env.step([])
    assert env.snapshot().resources["R"].status == "BROKEN"
    assert env.snapshot().resources["E"].status == "AVAILABLE"
