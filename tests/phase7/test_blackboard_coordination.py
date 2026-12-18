"""Phase 7 shared-blackboard isolation, replay and strategy acceptance."""

import json
from pathlib import Path

import pytest

from quakecoord.agents.base import AgentRole
from quakecoord.coordination.blackboard import (
    AUTHOR_PERMISSIONS,
    ActiveIncidentPost,
    BlackboardCategory,
    BlackboardRejected,
    SharedBlackboard,
    replay_blackboard,
)
from quakecoord.evaluation.benchmark import load_benchmark, run_directory
from quakecoord.evaluation.experiments import run_experiments
from quakecoord.evaluation.runner import run_scenario
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.replay import replay_run
from quakecoord.simulator.state import SimulationState
from quakecoord.workflows.graph import CoordinationStrategy, MultiAgentController

ROOT = Path(__file__).parents[2]
MANIFEST = ROOT / "benchmark/phase7-coordination.json"


def test_blackboard_accepts_only_typed_agent_publications_and_returns_detached_reads():
    board = SharedBlackboard()
    content = ActiveIncidentPost(
        report_id="REP-1",
        incident_id="I-1",
        severity=4,
        affected_people=3,
        deadline=20,
        capability="building_rescue",
    )
    entry = board.publish(timestamp=2, author=AgentRole.RESCUE, content=content)
    visible = board.read(
        timestamp=2,
        reader=AgentRole.COORDINATOR,
        categories=(BlackboardCategory.ACTIVE_INCIDENTS,),
    )
    assert visible == (entry,)
    visible[0].content.affected_people = 0
    assert board.entries()[0].content.affected_people == 3

    with pytest.raises(BlackboardRejected, match="invalid_publication"):
        board.publish(timestamp=2, author=AgentRole.TRAFFIC, content=content)
    with pytest.raises(BlackboardRejected, match="invalid_publication"):
        board.publish(
            timestamp=2,
            author=AgentRole.RESCUE,
            content={"category": "ACTIVE_INCIDENTS", "simulator_state": {}},
        )


def test_blackboard_has_no_environment_input_or_private_state_reference():
    board = SharedBlackboard()
    assert not any(isinstance(value, SimulationState) for value in vars(board).values())
    assert set(AUTHOR_PERMISSIONS) == set(BlackboardCategory)
    with pytest.raises(TypeError):
        SharedBlackboard(EarthquakeEnv(seed=42).snapshot())


@pytest.mark.parametrize("strategy", list(CoordinationStrategy))
def test_same_scenario_switches_coordination_strategy(strategy, tmp_path):
    scenario = load_benchmark(MANIFEST)[0]
    controller = MultiAgentController(strategy=strategy)
    run = run_directory(tmp_path, controller.system_name, scenario)
    row = run_scenario(scenario, controller, run)

    assert row["status"] == "completed"
    assert row["coordination_strategy"] == strategy
    assert row["communication_replay_valid"] is True
    assert row["blackboard_replay_valid"] is True
    assert replay_blackboard(run).entries == tuple(controller.blackboard_trace)
    assert replay_run(run).done
    if strategy == CoordinationStrategy.BLACKBOARD:
        assert row["blackboard_entries"] > 0
        assert row["blackboard_reads"] > 0
        assert all(
            set(type(entry.content).model_fields).isdisjoint(
                {"roads", "hospitals", "resources", "events", "tasks", "city"}
            )
            for entry in controller.blackboard_trace
        )
    else:
        assert row["blackboard_entries"] == 0
        assert row["blackboard_reads"] == 0


def test_blackboard_trace_detects_tampering(tmp_path):
    scenario = load_benchmark(MANIFEST)[0]
    run = tmp_path / "tampered"
    run_scenario(
        scenario,
        MultiAgentController(strategy=CoordinationStrategy.BLACKBOARD),
        run,
    )
    trace = run / "blackboard.jsonl"
    trace.write_text(trace.read_text() + " ")
    with pytest.raises(ValueError, match="blackboard entry hash mismatch"):
        replay_blackboard(run)


def test_phase7_benchmark_compares_both_strategies_on_identical_scenarios(tmp_path):
    output = tmp_path / "benchmark"
    summary = run_experiments(
        MANIFEST,
        output,
        ["multi_agent_centralized", "multi_agent_blackboard"],
    )
    assert summary["phase7_coordination_accepted"] is True
    assert summary["phase7_strategy_pairs"] == 6
    assert summary["phase7_blackboard_replayable_runs"] == 6
    assert summary["phase7_equivalent_outcome_pairs"] == 6
    assert summary["phase7_centralized_messages"] == summary["phase7_blackboard_messages"] > 0
    assert summary["phase7_blackboard_entries"] > 0
    assert summary["phase7_blackboard_reads"] > 0
    assert set(summary["phase7_blackboard_categories"]) == {
        category.value for category in BlackboardCategory
    }

    rows = json.loads((output / "evaluation_results.json").read_text())
    by_pair = {(row["scenario_id"], row["system"]): row for row in rows}
    assert len(rows) == 12
    for scenario in load_benchmark(MANIFEST):
        centralized = by_pair[(scenario.id, "multi_agent_centralized")]
        blackboard = by_pair[(scenario.id, "multi_agent_blackboard")]
        assert centralized["scenario_sha256"] == blackboard["scenario_sha256"]
        assert centralized["blackboard_entries"] == 0
        assert blackboard["blackboard_entries"] > 0
        assert blackboard["controller_errors"] == blackboard["tool_errors"] == 0


def test_phase7_manifest_is_frozen_and_mixes_dependency_conflict_and_dynamic_cases():
    scenarios = load_benchmark(MANIFEST)
    assert len(scenarios) == 6
    assert len({scenario.id for scenario in scenarios}) == 6
    assert sum(scenario.id.startswith("conflict-") for scenario in scenarios) == 1
    assert sum(scenario.id.startswith("dynamic-") for scenario in scenarios) == 2
