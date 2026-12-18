"""Three fixed scenarios demonstrate that explicit communication is operationally necessary."""

import json
from pathlib import Path

import pytest

from quakecoord.coordination.message import MessageType
from quakecoord.coordination.replay import replay_communication
from quakecoord.evaluation.experiments import run_experiments
from quakecoord.evaluation.runner import run_scenario
from quakecoord.simulator.scenario import Scenario
from quakecoord.workflows.graph import MultiAgentController

ROOT = Path(__file__).parents[2]
CASES = sorted((ROOT / "scenarios/dependencies").glob("*.json"))


@pytest.mark.parametrize("path", CASES, ids=lambda path: path.stem)
def test_cross_agent_scenario_completes_with_communication(path, tmp_path):
    scenario = Scenario.load(path)
    controller = MultiAgentController(communication_enabled=True)
    row = run_scenario(scenario, controller, tmp_path / "with-communication" / path.stem)

    assert row["status"] == "completed"
    expected_people = sum(
        incident.trapped_people + incident.injured_people for incident in scenario.incidents
    )
    assert row["treated_people"] == expected_people
    assert row["fatalities"] == 0
    assert row["tool_errors"] == 0
    assert row["controller_errors"] == 0
    assert controller.message_trace
    assert all(decision["communication_enabled"] for decision in controller.decisions)


@pytest.mark.parametrize("path", CASES, ids=lambda path: path.stem)
def test_removing_communication_causes_a_measurable_outcome_drop(path, tmp_path):
    scenario = Scenario.load(path)
    connected = run_scenario(
        scenario,
        MultiAgentController(communication_enabled=True),
        tmp_path / "connected" / path.stem,
    )
    isolated_controller = MultiAgentController(communication_enabled=False)
    isolated = run_scenario(
        scenario,
        isolated_controller,
        tmp_path / "isolated" / path.stem,
    )

    assert connected["treated_people"] > isolated["treated_people"]
    assert connected["casualty_rate"] < isolated["casualty_rate"]
    assert isolated_controller.message_trace == []
    assert all(not decision["actions"] for decision in isolated_controller.decisions)


def test_structured_trace_contains_all_phase3_dependency_relays(tmp_path):
    scenario = Scenario.load(ROOT / "scenarios/dependencies/rescue-logistics-traffic.json")
    controller = MultiAgentController()
    run_scenario(scenario, controller, tmp_path / "trace")
    kinds = {entry.type for entry in controller.message_trace}
    assert {
        MessageType.OBSERVATION,
        MessageType.REQUEST,
        MessageType.PROPOSAL,
        MessageType.ACCEPT,
        MessageType.COMMIT,
    } <= kinds
    assert [entry.sequence for entry in controller.message_trace] == list(
        range(1, len(controller.message_trace) + 1)
    )


def test_phase3_manifest_runs_paired_acceptance_and_exports_traces(tmp_path):
    summary = run_experiments(
        ROOT / "benchmark/phase3-dependencies.json",
        tmp_path / "benchmark",
        ["multi_agent_centralized", "multi_agent_no_communication"],
    )
    assert summary["phase3_dependency_accepted"] is True
    assert summary["phase3_ablation_pairs"] == 3
    rows = json.loads((tmp_path / "benchmark/evaluation_results.json").read_text())
    connected = [row for row in rows if row["system"] == "multi_agent_centralized"]
    assert len(connected) == 3 and all(row["communication_messages"] > 0 for row in connected)
    run_root = tmp_path / "benchmark/runs/multi_agent_centralized"
    run_path = next(run_root.iterdir())
    replay = replay_communication(run_path)
    assert replay.messages[0].type == MessageType.OBSERVATION
