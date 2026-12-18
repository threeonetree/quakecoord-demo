"""Input schema, deterministic routing and fixture integrity tests."""

import random

import pytest
from pydantic import ValidationError

from quakecoord.simulator.city_map import CityMap, Road, RoadStatus
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.hospital import Hospital
from quakecoord.simulator.incident import Incident
from quakecoord.simulator.resource import Resource
from quakecoord.simulator.scenario import Scenario, generate_scenario
from quakecoord.simulator.shelter import Shelter
from quakecoord.tools.routing import find_route


@pytest.mark.parametrize(
    "factory,payload",
    [
        (Resource, {"id": "R", "type": "AMBULANCE", "location": "A", "capacity": 0}),
        (Road, {"source": "A", "target": "B", "travel_time": -1}),
        (Road, {"source": "A", "target": "A"}),
        (Incident, {"id": "I", "location": "A", "injured_people": -1}),
        (Incident, {"id": "I", "location": "A", "severity": 6}),
        (Hospital, {"id": "H", "location": "A", "capacity": -1}),
        (Shelter, {"id": "S", "location": "A", "capacity": 1, "occupants": 2}),
        (Resource, {"id": "R", "type": "AMBULANCE", "location": "A", "capacity": True}),
    ],
)
def test_invalid_models(factory, payload: dict) -> None:
    with pytest.raises(ValidationError):
        factory.model_validate(payload)


def test_routing_open_congested_blocked_and_unknown(scenario: Scenario) -> None:
    city = scenario.city
    assert find_route(city, "A", "C").nodes == ["A", "B", "C"]
    assert find_route(city, "A", "C").travel_time == 3
    city.road("A", "B").status = RoadStatus.CONGESTED
    assert find_route(city, "A", "C").travel_time == 4
    city.road("B", "C").status = RoadStatus.BLOCKED
    assert find_route(city, "A", "C").nodes == ["A", "B", "D", "C"]
    city.road("A", "B").status = RoadStatus.BLOCKED
    assert find_route(city, "A", "C") is None
    assert find_route(city, "missing", "C") is None
    assert find_route(city, "A", "A").travel_time == 0


def test_tied_routes_stable_under_input_order() -> None:
    roads = [Road(source=a, target=b) for a, b in [("A", "B"), ("B", "D"), ("A", "C"), ("C", "D")]]
    a = CityMap(nodes=["A", "B", "C", "D"], roads=roads)
    b = CityMap(nodes=list(reversed(a.nodes)), roads=list(reversed(roads)))
    assert find_route(a, "A", "D") == find_route(b, "A", "D")


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["resources"].append(d["resources"][0]),
        lambda d: d["resources"][0].update(location="unknown"),
        lambda d: d["resources"][0].update(task_id="orphan"),
        lambda d: d["hospitals"][0].update(beds=99),
        lambda d: d["hospitals"][0].update(reserved_beds=1),
        lambda d: d["incidents"][0].update(trapped_people=0, injured_people=0),
        lambda d: d["incidents"][0].update(initial_people=9),
        lambda d: d["incidents"][0].update(required_resources={}),
        lambda d: d["incidents"][0].update(required_resources={"AMBULANCE": 1}),
        lambda d: d["incidents"][0].update(status="RESOLVED"),
        lambda d: d["city"]["roads"].append(d["city"]["roads"][0]),
        lambda d: d["city"]["nodes"].append("A"),
        lambda d: d["city"]["roads"][0].update(target="unknown"),
    ],
)
def test_invalid_scenario_rejected(scenario: Scenario, change) -> None:
    payload = scenario.model_dump(mode="json")
    change(payload)
    with pytest.raises(ValidationError):
        Scenario.model_validate(payload)


def test_scenario_copy_and_global_random_isolation(scenario: Scenario) -> None:
    random.seed(108)
    before = random.getstate()
    first = generate_scenario(42)
    assert random.getstate() == before
    assert first == generate_scenario(42)
    assert first != generate_scenario(43)
    env = EarthquakeEnv(scenario=scenario)
    scenario.resources[0].location = "D"
    snapshot = env.snapshot()
    snapshot.resources["R"].location = "D"
    snapshot.city.roads.clear()
    assert env.snapshot().resources["R"].location == "A"
    assert env.snapshot().city.roads


def test_shelter_and_hospital_availability() -> None:
    shelter = Shelter(id="S", location="A", capacity=5, occupants=2)
    assert shelter.available_spaces == 3
    shelter.status = "FAILED"
    assert shelter.available_spaces == 0
    hospital = Hospital(id="H", location="A", capacity=5, beds=2, reserved_beds=1)
    assert hospital.available_beds == 2
    hospital.status = "FAILED"
    assert hospital.available_beds == 0
