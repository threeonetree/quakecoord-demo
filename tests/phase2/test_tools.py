"""Tool schemas, transaction isolation and actual simulator dispatch checks."""

import json

from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.events import ResourceEvent
from quakecoord.simulator.scenario import Scenario
from quakecoord.tools.commander import CommanderTools


def test_six_tools_and_no_future_knowledge(scenario: Scenario) -> None:
    scenario.events = [ResourceEvent(id="future", tick=8, resource_id="R")]
    tools = CommanderTools(EarthquakeEnv(scenario=scenario).snapshot())
    assert {t["function"]["name"] for t in tools.specifications()} == {
        "get_incidents",
        "get_resources",
        "get_hospitals",
        "find_route",
        "allocate_resource",
        "dispatch",
    }
    assert tools.observation()["events"] == []
    for name in ("get_incidents", "get_resources", "get_hospitals"):
        assert tools.call(name, {})["ok"]
    assert tools.call("find_route", {"source": "A", "target": "C"})["data"]["travel_time"] == 3
    assert tools.call("find_route", {"source": "x", "target": "C"})["data"] is None


def test_model_payload_keeps_operational_state_without_accounting_noise(scenario: Scenario) -> None:
    tools = CommanderTools(EarthquakeEnv(scenario=scenario).snapshot())
    observation = tools.observation()
    resource = observation["resources"]["R"]
    incident = observation["incidents"]["I"]
    assert "busy_ticks" not in resource and "available_ticks" not in resource
    assert {"status", "task_id", "route", "edge_remaining"} <= resource.keys()
    assert {"trapped_people", "injured_people", "work_remaining", "deadline"} <= incident.keys()
    assert incident["rescue_needed"] and incident["rescue_actionable"]
    assert incident["active_rescue_task_id"] is None
    assert incident["transportable_patients"] == 1
    assert observation["shelters"] == {}

    specifications = tools.specifications()
    encoded = json.dumps(specifications, separators=(",", ":"))
    assert len(encoded) < 4600
    allocate = next(s for s in specifications if s["function"]["name"] == "allocate_resource")
    action = allocate["function"]["parameters"]["properties"]["action"]
    assert action["type"] == "object" and action["discriminator"]["propertyName"] == "kind"
    dispatch = next(s for s in specifications if s["function"]["name"] == "dispatch")
    assert len(dispatch["function"]["parameters"]["oneOf"]) == 4
    priorities = dispatch["function"]["parameters"]["properties"]["prioritized_incident_ids"]
    assert "Preferred mode" in priorities["description"]
    action_items = dispatch["function"]["parameters"]["properties"]["actions"]["items"]
    assert dispatch["function"]["parameters"]["properties"]["actions"]["deprecated"]
    assert "AVAILABLE AMBULANCE" in action_items["description"]
    assert all(kind in action_items["description"] for kind in ("rescue", "transport", "move"))

    priority_specs = tools.priority_specifications()
    assert [spec["function"]["name"] for spec in priority_specs] == ["dispatch"]
    priority_schema = priority_specs[0]["function"]["parameters"]
    assert set(priority_schema["properties"]) == {"prioritized_incident_ids", "end_turn"}
    assert priority_schema["required"] == ["prioritized_incident_ids", "end_turn"]


def test_priority_permission_boundary_rejects_low_level_or_hallucinated_calls(
    scenario: Scenario,
) -> None:
    tools = CommanderTools(EarthquakeEnv(scenario=scenario).snapshot())
    assert tools.call_priority("get_incidents", {})["code"] == "tool_not_available_in_priority_mode"
    result = tools.call_priority(
        "dispatch",
        {
            "actions": [{"kind": "rescue", "incident_id": "I", "resource_ids": ["R", "E"]}],
            "end_turn": True,
        },
    )
    assert result["code"] == "invalid_priority_dispatch"
    assert tools.actions() == []


def test_active_rescue_is_visible_but_not_actionable(scenario: Scenario) -> None:
    env = EarthquakeEnv(scenario=scenario)
    tools = CommanderTools(env.snapshot())
    assert tools.call(
        "dispatch",
        {
            "actions": [{"kind": "rescue", "incident_id": "I", "resource_ids": ["R", "E"]}],
            "end_turn": True,
        },
    )["ok"]
    env.step(tools.actions())

    incident = CommanderTools(env.snapshot()).observation()["incidents"]["I"]
    assert incident["rescue_needed"]
    assert not incident["rescue_actionable"]
    assert incident["active_rescue_task_id"] == "T00001"


def test_priority_dispatch_resolves_low_level_plan_atomically(scenario: Scenario) -> None:
    env = EarthquakeEnv(scenario=scenario)
    tools = CommanderTools(env.snapshot())
    result = tools.call(
        "dispatch",
        {
            "prioritized_incident_ids": ["I", "I", "missing"],
            "end_turn": True,
        },
    )
    assert result["ok"] and result["planning_mode"] == "deterministic_incident_priorities"
    assert result["effective_incident_order"] == ["I"]
    assert result["duplicate_incident_ids"] == ["I"]
    assert result["unknown_incident_ids"] == ["missing"]
    assert {action.kind for action in tools.actions()} == {"rescue", "transport"}
    step = env.step(tools.actions())
    assert all(action.accepted for action in step.action_results)
    env.check_invariants()


def test_allocate_is_not_dispatch_and_duplicate_is_rejected(scenario: Scenario) -> None:
    env = EarthquakeEnv(scenario=scenario)
    tools = CommanderTools(env.snapshot())
    action = {"kind": "rescue", "incident_id": "I", "resource_ids": ["R", "E"]}
    proposal = tools.call("allocate_resource", {"action": action})
    assert proposal["ok"] and tools.actions() == []
    assert env.snapshot().resources["R"].task_id is None
    assert not tools.call("allocate_resource", {"action": action})["ok"]
    assert tools.call("dispatch", {"allocation_id": proposal["allocation_id"]})["ok"]
    assert (
        tools.call("dispatch", {"allocation_id": proposal["allocation_id"]})["code"]
        == "already_dispatched"
    )
    result = env.step(tools.actions())
    assert result.action_results[0].accepted
    assert len(env.snapshot().tasks) == 1


def test_direct_dispatch_is_atomic_and_uses_the_same_action_validation(scenario: Scenario) -> None:
    env = EarthquakeEnv(scenario=scenario)
    tools = CommanderTools(env.snapshot())
    result = tools.call(
        "dispatch",
        {
            "actions": [
                {"kind": "rescue", "incident_id": "I", "resource_ids": ["R", "E"]},
                {
                    "kind": "transport",
                    "incident_id": "I",
                    "resource_id": "M",
                    "hospital_id": "H2",
                    "patients": 1,
                },
            ],
            "end_turn": True,
        },
    )
    assert result["ok"] and result["direct_action_count"] == 2
    assert tools.end_turn_requested and len(tools.actions()) == 2
    assert all(item.accepted for item in env.step(tools.actions()).action_results)


def test_direct_dispatch_rolls_back_the_entire_invalid_batch(scenario: Scenario) -> None:
    tools = CommanderTools(EarthquakeEnv(scenario=scenario).snapshot())
    before = tools.view().model_dump()
    result = tools.call(
        "dispatch",
        {
            "actions": [
                {"kind": "move", "resource_id": "F", "destination": "B"},
                {"kind": "rescue", "incident_id": "I", "resource_ids": ["M", "E"]},
            ],
            "end_turn": True,
        },
    )
    assert not result["ok"] and result["failed_action_index"] == 1
    assert tools.view().model_dump() == before
    assert tools.actions() == [] and not tools.end_turn_requested


def test_invalid_tool_inputs_are_structured(scenario: Scenario) -> None:
    tools = CommanderTools(EarthquakeEnv(scenario=scenario).snapshot(), max_calls=4)
    assert tools.call("missing", {})["code"] == "unknown_tool"
    assert tools.call("dispatch", "not json")["code"] == "invalid_tool_arguments"
    assert tools.call("get_incidents", {"extra": 1})["code"] == "invalid_tool_arguments"
    assert tools.call("dispatch", {"allocation_id": "unknown"})["code"] == "unknown_allocation"
    assert tools.call("get_incidents", {})["code"] == "tool_budget_exhausted"
    assert len(tools.records) == 5


def test_undispatched_dependency_cannot_change_world(scenario: Scenario) -> None:
    env = EarthquakeEnv(scenario=scenario)
    tools = CommanderTools(env.snapshot())
    tools.call(
        "allocate_resource", {"action": {"kind": "move", "resource_id": "R", "destination": "A"}}
    )
    dependent = tools.call("allocate_resource", {"action": {"kind": "cancel", "task_id": "T00001"}})
    assert dependent["ok"]
    assert (
        tools.call("dispatch", {"allocation_id": dependent["allocation_id"]})["code"]
        == "task_not_active"
    )
    assert tools.actions() == []
    assert env.snapshot().resources["R"].task_id is None
