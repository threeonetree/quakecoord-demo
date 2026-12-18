"""Phase 3 observations are distinct schemas, not redacted global dictionaries."""

from quakecoord.agents.base import AgentRole
from quakecoord.agents.coordinator import CoordinatorAgent
from quakecoord.agents.logistics import LogisticsAgent
from quakecoord.agents.medical import MedicalAgent
from quakecoord.agents.rescue import RescueAgent
from quakecoord.agents.traffic import TrafficAgent
from quakecoord.coordination.dependency import SituationReport
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.state import SimulationState
from quakecoord.tools.commander import CommanderTools
from quakecoord.tools.role_gateway import ObservationFilter


def test_each_role_receives_a_disjoint_strict_schema(scenario):
    state = EarthquakeEnv(scenario=scenario).snapshot()
    filter_ = ObservationFilter(state)
    rescue = filter_.rescue().model_dump(mode="json")
    medical = filter_.medical().model_dump(mode="json")
    traffic = filter_.traffic().model_dump(mode="json")
    logistics = filter_.logistics().model_dump(mode="json")

    assert set(rescue) == {"tick", "incidents", "rescue_teams"}
    assert set(medical) == {"tick", "incidents", "ambulances", "hospitals"}
    assert set(traffic) == {"tick", "nodes", "roads"}
    assert set(logistics) == {"tick", "support_resources"}

    assert "injured_people" not in rescue["incidents"][0]
    assert "required_resources" not in medical["incidents"][0]
    assert all(resource["id"] in {"E", "F"} for resource in logistics["support_resources"])
    assert all("incident" not in road for road in traffic["roads"])


def test_coordinator_observation_is_constructed_only_from_published_reports():
    report = SituationReport(
        report_id="report-1",
        sender="medical",
        incident_id="I",
        severity=4,
        affected_people=2,
        deadline=20,
        capability="patient_transport",
    )
    observation = ObservationFilter.coordinator(3, [report])
    assert observation.model_dump(mode="json") == {
        "tick": 3,
        "reports": [report.model_dump(mode="json")],
    }
    assert set(type(observation).model_fields) == {"tick", "reports"}


def test_agents_hold_independent_state_and_no_global_state_reference():
    agents = [
        CoordinatorAgent(),
        RescueAgent(),
        MedicalAgent(),
        TrafficAgent(),
        LogisticsAgent(),
    ]
    assert [agent.role for agent in agents] == list(AgentRole)
    assert len({agent.metadata()["prompt_sha256"] for agent in agents}) == 5
    assert len({id(agent.state) for agent in agents}) == 5
    for agent in agents:
        assert not any(
            isinstance(value, (SimulationState, CommanderTools)) for value in vars(agent).values()
        )


def test_mutating_a_detached_observation_cannot_modify_environment(scenario):
    env = EarthquakeEnv(scenario=scenario)
    observation = ObservationFilter(env.snapshot()).medical()
    observation.incidents[0].injured_people = 0
    assert env.snapshot().incidents["I"].injured_people == 1
