"""Small auditable scenarios with hand-calculated timelines."""

import pytest

from quakecoord.simulator.city_map import CityMap, Road
from quakecoord.simulator.hospital import Hospital
from quakecoord.simulator.incident import Incident
from quakecoord.simulator.resource import Resource
from quakecoord.simulator.scenario import Scenario
from quakecoord.simulator.shelter import Shelter


@pytest.fixture
def scenario() -> Scenario:
    return Scenario(
        id="tiny",
        seed=42,
        max_ticks=40,
        city=CityMap(
            nodes=["A", "B", "C", "D"],
            roads=[
                Road(source="A", target="B", travel_time=1),
                Road(source="B", target="C", travel_time=2),
                Road(source="B", target="D", travel_time=1),
                Road(source="D", target="C", travel_time=3),
            ],
        ),
        incidents=[
            Incident(
                id="I",
                location="B",
                trapped_people=2,
                injured_people=1,
                required_resources={"RESCUE_TEAM": 1, "EXCAVATOR": 1},
                deadline=30,
                work_remaining=2,
            )
        ],
        resources=[
            Resource(id="R", type="RESCUE_TEAM", location="A"),
            Resource(id="E", type="EXCAVATOR", location="A"),
            Resource(id="F", type="FIRE_TRUCK", location="A"),
            Resource(id="M", type="AMBULANCE", location="B", capacity=3),
            Resource(id="M2", type="AMBULANCE", location="A", capacity=2),
        ],
        hospitals=[
            Hospital(id="H", location="C", capacity=4),
            Hospital(id="H2", location="D", capacity=4),
        ],
        shelters=[Shelter(id="S", location="D", capacity=10)],
    )
