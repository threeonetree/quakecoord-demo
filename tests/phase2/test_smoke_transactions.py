"""Real failure replay and offline protocol regressions, not live LLM performance."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from quakecoord.agents.model import ModelReply, RequestReceipt, ToolCall
from quakecoord.agents.single import SingleCommander
from quakecoord.evaluation.metrics import summarize
from quakecoord.evaluation.runner import run_scenario
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.replay import replay_run
from quakecoord.simulator.scenario import Scenario
from quakecoord.tools.commander import CommanderTools


def recorded_tools() -> list[dict[str, Any]]:
    """Load the user's unchanged tool calls and original outcomes."""
    return json.loads(
        Path(__file__).with_name("fixtures").joinpath("user_smoke_tools.json").read_text()
    )


def replay_prefix(env: EarthquakeEnv, until: int) -> None:
    """Reproduce original dispatched actions up to a chosen frozen tick."""
    records = recorded_tools()
    while env.tick < until:
        tools = CommanderTools(env.snapshot())
        for row in records:
            if row["tick"] == env.tick:
                tools.call(row["name"], row["arguments"])
        env.step(tools.actions())
        env.check_invariants()


def test_original_eight_errors_remain_rejected(scenario: Scenario) -> None:
    env = EarthquakeEnv(scenario=scenario)
    errors: Counter[str] = Counter()
    for tick in range(4):
        tools = CommanderTools(env.snapshot())
        for row in recorded_tools():
            if row["tick"] != tick:
                continue
            result = tools.call(row["name"], row["arguments"])
            assert result["ok"] == row["result"]["ok"]
            if not result["ok"]:
                assert result["code"] == row["result"]["code"]
                errors[result["code"]] += 1
                if result["code"] == "insufficient_patients":
                    assert result["available_patients"] == 0
                    assert result["planning_context"]["time_advances_only_after_turn"]
        env.step(tools.actions())
    assert errors == {"already_dispatched": 2, "unknown_allocation": 3, "insufficient_patients": 3}
    while not env.done:
        env.step([])
    assert env.metrics.treated_people == 2 and env.metrics.fatalities == 1


def test_batch_commits_user_last_patient_without_duplicating_first(scenario: Scenario) -> None:
    env = EarthquakeEnv(scenario=scenario)
    replay_prefix(env, 3)
    tools = CommanderTools(env.snapshot())
    for row in recorded_tools():
        if row["tick"] != 3:
            continue
        if row["result"].get("code") == "already_dispatched":
            result = tools.call("dispatch", {"commit_pending": True, "end_turn": True})
            assert result["allocation_ids"] == ["A3-2"]
            assert result["planning_context"]["pending_allocations"] == []
        else:
            assert tools.call(row["name"], row["arguments"])["ok"]
    assert len(tools.actions()) == 2
    env.step(tools.actions())
    while not env.done:
        env.step([])
        env.check_invariants()
    assert env.metrics.treated_people == 3 and env.metrics.fatalities == 0


def test_batch_failure_rolls_back_successful_prefix(scenario: Scenario) -> None:
    env = EarthquakeEnv(scenario=scenario)
    tools = CommanderTools(env.snapshot())
    for action in (
        {"kind": "move", "resource_id": "F", "destination": "A"},
        {"kind": "move", "resource_id": "R", "destination": "A"},
        {"kind": "cancel", "task_id": "T00002"},
        {"kind": "move", "resource_id": "R", "destination": "B"},
    ):
        assert tools.call("allocate_resource", {"action": action})["ok"]
    assert tools.call("dispatch", {"allocation_id": "A0-4"})["ok"]
    before = tools.view().model_dump()
    pending = tools.planning_context()
    result = tools.call("dispatch", {"commit_pending": True, "end_turn": True})
    assert not result["ok"] and result["failed_allocation_id"] == "A0-2"
    assert tools.view().model_dump() == before
    assert tools.planning_context() == pending
    assert len(tools.actions()) == 1 and not tools.end_turn_requested
    assert env.snapshot().resources["F"].task_id is None


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"end_turn": True},
        {"allocation_id": "A0-1", "commit_pending": True},
        {"allocation_id": None, "end_turn": True},
        {"commit_pending": "true"},
        {"commit_pending": True, "end_turn": 1},
    ],
)
def test_dispatch_requires_unambiguous_explicit_selection(scenario: Scenario, args: dict) -> None:
    tools = CommanderTools(EarthquakeEnv(scenario=scenario).snapshot())
    assert tools.call("dispatch", args)["code"] == "invalid_tool_arguments"
    assert tools.actions() == [] and not tools.end_turn_requested


def test_explicit_wait_and_calls_after_finish(scenario: Scenario) -> None:
    env = EarthquakeEnv(scenario=scenario)
    tools = CommanderTools(env.snapshot())
    assert tools.call("dispatch", {"commit_pending": True})["code"] == "no_pending_allocations"
    assert tools.call("dispatch", {"commit_pending": True, "end_turn": True})["ok"]
    assert tools.actions() == [] and env.tick == 0
    assert tools.call("get_incidents", {})["code"] == "decision_already_finished"
    env.step(tools.actions())
    assert env.tick == 1


class FixedBatchModel:
    """Tiny hand-authored plan to test orchestration only; never labelled live."""

    model_kind = "mock"

    def __init__(self) -> None:
        self.receipts: list[RequestReceipt] = []

    def metadata(self) -> dict[str, Any]:
        """Identify this fixture without claiming a real provider."""
        return {"model_kind": "mock", "fixture": "tiny_explicit_batch"}

    def complete(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        """Allocate on the first round, explicitly commit on the second; otherwise wait."""
        assert len(self.receipts) < 24
        self.receipts.append(RequestReceipt(status="success"))
        state = json.loads(messages[1]["content"])
        context = json.loads(messages[0]["content"].split("\nDecision context: ")[1])
        assert context["tick"] == state["tick"]
        plans = {
            0: [
                {"kind": "rescue", "incident_id": "I", "resource_ids": ["R", "E"]},
                {
                    "kind": "transport",
                    "incident_id": "I",
                    "resource_id": "M",
                    "hospital_id": "H2",
                    "patients": 1,
                },
                {"kind": "move", "resource_id": "M2", "destination": "B"},
            ],
            3: [
                {
                    "kind": "transport",
                    "incident_id": "I",
                    "resource_id": "M2",
                    "hospital_id": "H",
                    "patients": 2,
                }
            ],
        }
        actions = plans.get(state["tick"], [])
        calls = (
            [("allocate_resource", {"action": action}) for action in actions]
            if messages[-1]["role"] == "user" and actions
            else [("dispatch", {"commit_pending": True, "end_turn": True})]
        )
        return ModelReply(
            tool_calls=[
                ToolCall(
                    id=f"c{len(self.receipts)}-{i}",
                    function={"name": name, "arguments": json.dumps(args)},
                )
                for i, (name, args) in enumerate(calls)
            ]
        )


def test_explicit_end_on_last_round_finishes_under_24_calls(
    scenario: Scenario, tmp_path: Path
) -> None:
    model = FixedBatchModel()
    agent = SingleCommander(model, max_rounds=2, priority_only=False)
    row = run_scenario(scenario, agent, tmp_path)
    assert row["status"] == "completed"
    assert row["treated_people"] == 3 and row["fatalities"] == 0
    assert row["tool_errors"] == row["controller_errors"] == 0
    assert row["model_calls"] == 4
    assert row["model_decisions"] == 2
    assert row["skipped_safe_progress_decisions"] >= 1
    assert row["system"] == "single_agent_mock" and row["total_tokens"] is None
    assert not summarize([row])["phase2_accepted"]
    assert replay_run(tmp_path).done
    assert agent.decisions[0]["planning_contexts"][-1]["model_rounds_remaining_including_this"] == 1
    assert len(agent.decisions[0]["planning_contexts"][-1]["pending_allocations"]) == 3


class OneResponseBatchModel(FixedBatchModel):
    """Submit a complete atomic action batch in one model response."""

    def complete(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        state = json.loads(messages[1]["content"])
        self.receipts.append(RequestReceipt(status="success"))
        plans = {
            0: [
                {"kind": "rescue", "incident_id": "I", "resource_ids": ["R", "E"]},
                {
                    "kind": "transport",
                    "incident_id": "I",
                    "resource_id": "M",
                    "hospital_id": "H2",
                    "patients": 1,
                },
                {"kind": "move", "resource_id": "M2", "destination": "B"},
            ],
            3: [
                {
                    "kind": "transport",
                    "incident_id": "I",
                    "resource_id": "M2",
                    "hospital_id": "H",
                    "patients": 2,
                }
            ],
        }
        actions = plans.get(state["tick"], [])
        arguments = (
            {"actions": actions, "end_turn": True}
            if actions
            else {"commit_pending": True, "end_turn": True}
        )
        calls = [("dispatch", arguments)]
        return ModelReply(
            tool_calls=[
                ToolCall(
                    id=f"one-{len(self.receipts)}-{index}",
                    function={"name": name, "arguments": json.dumps(arguments)},
                )
                for index, (name, arguments) in enumerate(calls)
            ]
        )


def test_one_response_allocate_commit_and_state_change_trigger(
    scenario: Scenario, tmp_path: Path
) -> None:
    model = OneResponseBatchModel()
    agent = SingleCommander(model, max_rounds=1, priority_only=False)
    row = run_scenario(scenario, agent, tmp_path)
    assert row["status"] == "completed"
    assert row["treated_people"] == 3 and row["fatalities"] == 0
    assert row["model_calls"] == row["model_decisions"] == 2
    assert row["skipped_safe_progress_decisions"] >= 1
    assert row["tool_errors"] == row["controller_errors"] == 0


def test_unchanged_state_skips_but_hospital_change_wakes_model(scenario: Scenario) -> None:
    model = OneResponseBatchModel()
    agent = SingleCommander(model, max_rounds=1, priority_only=False)
    first = CommanderTools(EarthquakeEnv(scenario=scenario).snapshot())
    # Use a model with an empty plan at a tick it does not special-case.
    state = first.view()
    state.tick = 2
    agent.decide(CommanderTools(state))
    assert len(model.receipts) == 1

    unchanged = state.model_copy(deep=True)
    unchanged.tick += 1
    unchanged.resources["R"].busy_ticks += 1
    unchanged.resources["R"].available_ticks += 1
    agent.decide(CommanderTools(unchanged))
    assert len(model.receipts) == 1
    assert agent.skipped_unchanged_decisions == 1

    changed = unchanged.model_copy(deep=True)
    changed.tick += 1
    changed.hospitals["H"].capacity -= 1
    agent.decide(CommanderTools(changed))
    assert len(model.receipts) == 2


def test_safe_progress_gate_reopens_for_failed_destination(scenario: Scenario) -> None:
    incident = scenario.incidents[0]
    incident.trapped_people = 0
    incident.required_resources = {}
    incident.work_remaining = 0
    env = EarthquakeEnv(scenario=scenario)
    tools = CommanderTools(env.snapshot())
    assert tools.call(
        "dispatch",
        {
            "actions": [
                {
                    "kind": "transport",
                    "incident_id": "I",
                    "resource_id": "M",
                    "hospital_id": "H2",
                    "patients": 1,
                }
            ],
            "end_turn": True,
        },
    )["ok"]
    env.step(tools.actions())
    state = env.snapshot()
    assert SingleCommander._only_safe_progress_remains(state)
    state.hospitals["H2"].status = "FAILED"
    assert not SingleCommander._only_safe_progress_remains(state)


def test_safe_progress_gate_recognizes_people_covered_by_active_rescue(
    scenario: Scenario,
) -> None:
    env = EarthquakeEnv(scenario=scenario)
    tools = CommanderTools(env.snapshot())
    assert tools.call(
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
    )["ok"]
    env.step(tools.actions())

    assert SingleCommander._only_safe_progress_remains(env.snapshot())
