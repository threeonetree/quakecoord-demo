"""Hand-calculated rescue, travel, admissions, atomicity and deadline tests."""

import pytest

from quakecoord.simulator.actions import MoveAction, RescueAction, TransportAction
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.incident import Incident
from quakecoord.simulator.scenario import Scenario


def test_full_rescue_then_treatment(scenario: Scenario) -> None:
    env = EarthquakeEnv(scenario=scenario)
    first = env.step([RescueAction(incident_id="I", resource_ids=["R", "E"])])
    assert first.action_results[0].accepted
    assert env.snapshot().resources["R"].location == "B"
    assert env.snapshot().incidents["I"].work_remaining == 2  # no work on arrival
    env.step([])
    assert env.snapshot().incidents["I"].work_remaining == 1
    env.step([])
    assert env.snapshot().incidents["I"].injured_people == 3
    assert env.snapshot().resources["R"].status == "AVAILABLE"
    result = env.step(
        [TransportAction(incident_id="I", resource_id="M", hospital_id="H", patients=3)]
    )
    assert result.action_results[0].accepted
    assert env.snapshot().incidents["I"].in_transit == 3
    assert env.snapshot().hospitals["H"].reserved_beds == 3
    assert env.snapshot().resources["M"].edge_remaining == 1
    env.step([])
    assert env.snapshot().resources["M"].location == "C"
    env.step([])
    assert env.done and env.tick == 6
    assert env.metrics.rescue_rate == 1
    assert env.metrics.casualty_rate == 0
    assert env.metrics.average_response_time == 2
    assert env.metrics.total_people == 3
    assert env.metrics.treated_people == 3
    assert env.snapshot().hospitals["H"].beds == 3
    assert env.snapshot().hospitals["H"].reserved_beds == 0
    assert env.metrics.resource_utilization == pytest.approx(9 / 30)


def test_group_rejection_is_atomic(scenario: Scenario) -> None:
    env = EarthquakeEnv(scenario=scenario)
    result = env.step([RescueAction(incident_id="I", resource_ids=["R"])])
    assert result.action_results[0].code == "insufficient_resource_group"
    assert not env.snapshot().tasks
    assert all(r.task_id is None for r in env.snapshot().resources.values())


def test_no_duplicate_allocation_across_incidents(scenario: Scenario) -> None:
    extra = scenario.incidents[0].model_copy(deep=True)
    extra.id = "I2"
    scenario.incidents.append(extra)
    env = EarthquakeEnv(scenario=scenario)
    result = env.step([RescueAction(incident_id=i, resource_ids=["R", "E"]) for i in ["I", "I2"]])
    assert [r.accepted for r in result.action_results] == [True, False]
    assert result.action_results[1].code == "resource_unavailable"
    assert len(env.snapshot().tasks) == 1


@pytest.mark.parametrize(
    "action,code",
    [
        ({"kind": "hallucinate"}, "invalid_action_schema"),
        (
            {"kind": "move", "resource_id": "R", "destination": "B", "extra": True},
            "invalid_action_schema",
        ),
        ({"kind": "move", "resource_id": "X", "destination": "B"}, "unknown_resource"),
        ({"kind": "move", "resource_id": "R", "destination": "X"}, "no_route"),
        ({"kind": "rescue", "incident_id": "X", "resource_ids": ["R"]}, "unknown_incident"),
        (
            {"kind": "rescue", "incident_id": "I", "resource_ids": ["R", "R"]},
            "duplicate_resource_id",
        ),
        (
            {"kind": "rescue", "incident_id": "I", "resource_ids": ["R", "E", "M"]},
            "wrong_resource_type",
        ),
        (
            {
                "kind": "transport",
                "incident_id": "I",
                "resource_id": "R",
                "hospital_id": "H",
                "patients": 1,
            },
            "wrong_resource_type",
        ),
        (
            {
                "kind": "transport",
                "incident_id": "I",
                "resource_id": "M",
                "hospital_id": "H",
                "patients": 9,
            },
            "ambulance_capacity",
        ),
        (
            {
                "kind": "transport",
                "incident_id": "I",
                "resource_id": "M",
                "hospital_id": "H",
                "patients": 2,
            },
            "insufficient_patients",
        ),
        (
            {
                "kind": "transport",
                "incident_id": "I",
                "resource_id": "M",
                "hospital_id": "X",
                "patients": 1,
            },
            "unknown_hospital",
        ),
        ({"kind": "cancel", "task_id": "X"}, "task_not_active"),
    ],
)
def test_bad_actions_return_codes(scenario: Scenario, action: dict, code: str) -> None:
    env = EarthquakeEnv(scenario=scenario)
    result = env.step([action])
    assert result.action_results[0].code == code
    assert not env.snapshot().tasks
    assert env.metrics.rejected_actions == 1


def test_beds_and_patients_reserved_before_pickup(scenario: Scenario) -> None:
    scenario.resources[3].location = "A"  # M reaches patient only after tick 1
    scenario.hospitals[0].capacity = 1
    env = EarthquakeEnv(scenario=scenario)
    action = dict(kind="transport", incident_id="I", resource_id="M", hospital_id="H", patients=1)
    result = env.step([action, {**action, "resource_id": "M2"}])
    assert result.action_results[0].accepted
    assert result.action_results[1].code == "insufficient_patients"
    snapshot = env.snapshot()
    assert snapshot.incidents["I"].reserved_patients == 1
    assert snapshot.hospitals["H"].reserved_beds == 1
    cancelled = env.step([{"kind": "cancel", "task_id": "T00001"}])
    assert cancelled.action_results[0].accepted
    assert env.snapshot().incidents["I"].reserved_patients == 0
    assert env.snapshot().hospitals["H"].available_beds == 1


def test_hospital_capacity_is_shared(scenario: Scenario) -> None:
    scenario.incidents[0].injured_people = 2
    scenario.hospitals[0].capacity = 1
    env = EarthquakeEnv(scenario=scenario)
    base = dict(kind="transport", incident_id="I", hospital_id="H", patients=1)
    result = env.step([{**base, "resource_id": "M"}, {**base, "resource_id": "M2"}])
    assert [r.code for r in result.action_results] == ["accepted", "hospital_capacity"]
    assert env.snapshot().resources["M2"].task_id is None


def test_deadline_counts_onboard_patients_without_double_counting(scenario: Scenario) -> None:
    scenario.incidents[0].deadline = 1
    env = EarthquakeEnv(scenario=scenario)
    env.step([TransportAction(incident_id="I", resource_id="M", hospital_id="H", patients=1)])
    snapshot = env.snapshot()
    assert snapshot.incidents["I"].fatalities == 3
    assert snapshot.hospitals["H"].reserved_beds == 0
    assert snapshot.resources["M"].task_id is None
    assert snapshot.resources["M"].status == "TRAVELLING"  # cannot teleport/reuse mid-edge
    assert not env.done
    env.step([])
    assert env.done and env.metrics.casualty_rate == 1
    assert snapshot.resources["M"].location == "B"
    assert env.snapshot().resources["M"].location == "C"
    with pytest.raises(RuntimeError, match="terminated"):
        env.step([])


def test_treatment_on_deadline_precedes_expiry(scenario: Scenario) -> None:
    scenario.incidents = [
        Incident(id="I", location="B", type="MEDICAL", injured_people=1, deadline=3)
    ]
    env = EarthquakeEnv(scenario=scenario)
    env.step([TransportAction(incident_id="I", resource_id="M", hospital_id="H", patients=1)])
    env.step([])
    env.step([])
    assert env.metrics.treated_people == 1
    assert env.metrics.fatalities == 0


def test_horizon_preserves_unfinished_work(scenario: Scenario) -> None:
    env = EarthquakeEnv(scenario=scenario, max_ticks=2)
    env.step([RescueAction(incident_id="I", resource_ids=["R", "E"])])
    env.step([])
    assert env.done and env.metrics.termination_reason == "max_ticks"
    assert env.snapshot().tasks["T00001"].active
    assert env.metrics.fatalities == 0


def test_congestion_and_move_reuse(scenario: Scenario) -> None:
    scenario.city.road("A", "B").status = "CONGESTED"
    env = EarthquakeEnv(scenario=scenario)
    env.step([MoveAction(resource_id="R", destination="B")])
    assert env.snapshot().resources["R"].location == "A"
    env.step([])
    assert env.snapshot().resources["R"].location == "B"
    assert env.snapshot().resources["R"].status == "AVAILABLE"
    assert env.step([MoveAction(resource_id="R", destination="D")]).action_results[0].accepted


def test_zero_denominators_and_empty_termination(scenario: Scenario) -> None:
    scenario.incidents = []
    scenario.resources = []
    env = EarthquakeEnv(scenario=scenario)
    assert env.done
    assert env.metrics.total_completion_time == 0
    assert env.metrics.rescue_rate is None
    assert env.metrics.casualty_rate is None
    assert env.metrics.resource_utilization is None
    assert env.metrics.average_response_time is None


def test_fire_truck_work(scenario: Scenario) -> None:
    scenario.incidents[0].type = "FIRE"
    scenario.incidents[0].required_resources = {"FIRE_TRUCK": 1}
    env = EarthquakeEnv(scenario=scenario)
    env.step([RescueAction(incident_id="I", resource_ids=["F"])])
    env.step([])
    env.step([])
    assert env.snapshot().incidents["I"].rescued_people == 2
