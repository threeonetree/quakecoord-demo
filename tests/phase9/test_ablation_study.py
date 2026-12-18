"""Phase 9 treatment isolation, paired evidence and structured artifact tests."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from quakecoord.evaluation.benchmark import load_benchmark, run_directory
from quakecoord.evaluation.phase9 import (
    PHASE9_ENGINEERING_SYSTEMS,
    aggregate_ablations,
    summarize_phase9,
)
from quakecoord.evaluation.runner import run_scenario
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.tools.role_gateway import ObservationFilter
from quakecoord.workflows.graph import MultiAgentController

ROOT = Path(__file__).parents[2]
MANIFEST = ROOT / "benchmark/phase8.json"


def _row(scenario: Any, system: str) -> dict[str, Any]:
    live = system == "single_llm"
    agent_count = 1 if live else 3 if system == "multi_agent_three_agent" else 5
    rescue_rate = 0.0 if system == "multi_agent_no_structured_communication" else 1.0
    return {
        "scenario_id": scenario.id,
        "scenario_sha256": hashlib.sha256(scenario.model_dump_json().encode()).hexdigest(),
        "difficulty": scenario.difficulty,
        "system": system,
        "status": "completed",
        "stopped_reason": None,
        "controller_errors": 0,
        "tool_errors": 0,
        "execution_rejections": 0,
        "model_budget_exhausted": False,
        "model_kind": "live_llm" if live else "none",
        "successful_model_responses": 1 if live else 0,
        "provider_model": "qwen-test" if live else None,
        "model_configuration_sha256": "configuration" if live else None,
        "agent_count": agent_count,
        "rescue_rate": rescue_rate,
        "casualty_rate": 1.0 - rescue_rate,
        "average_response_time": 5.0 if rescue_rate else None,
        "resource_utilization": 0.5 if rescue_rate else 0.0,
        "total_completion_time": 20.0,
        "communication_messages": 0 if agent_count == 1 else 10,
        "inter_agent_messages": 0 if agent_count == 1 else 6 if agent_count == 3 else 10,
        "tool_calls": 12,
        "total_tokens": 100 if live else 0,
    }


def test_full_observation_is_current_only_and_delivered_to_every_role(tmp_path):
    scenario = load_benchmark(ROOT / "benchmark/phase3-dependencies.json")[0]
    state = EarthquakeEnv(scenario=scenario).snapshot()
    observation = ObservationFilter(state).full()

    assert len(observation.incidents) == len(state.incidents)
    assert len(observation.resources) == len(state.resources)
    assert len(observation.roads) == len(state.city.roads)
    assert "events" not in type(observation).model_fields

    controller = MultiAgentController(full_observation=True)
    row = run_scenario(scenario, controller, tmp_path / "full-observation")

    assert row["status"] == "completed"
    assert row["system"] == "multi_agent_full_observation"
    assert row["observation_mode"] == "full"
    assert all(
        agent.state.full_observations_received > 0
        and agent.state.memory.get("last_full_observation_sha256")
        for agent in (
            controller.coordinator,
            controller.rescue,
            controller.medical,
            controller.traffic,
            controller.logistics,
        )
    )


def test_no_structured_communication_is_a_strong_information_ablation(tmp_path):
    scenario = load_benchmark(ROOT / "benchmark/phase3-dependencies.json")[0]
    full = run_scenario(scenario, MultiAgentController(), tmp_path / "full")
    removed = run_scenario(
        scenario,
        MultiAgentController(no_structured_communication=True),
        tmp_path / "removed",
    )

    assert full["treated_people"] > removed["treated_people"]
    assert full["communication_messages"] > 0
    assert removed["communication_messages"] == 0
    assert removed["structured_communication_enabled"] is False
    assert removed["system"] == "multi_agent_no_structured_communication"


def test_three_agent_consolidation_preserves_policy_and_counts_external_messages(tmp_path):
    scenario = load_benchmark(ROOT / "benchmark/phase3-dependencies.json")[1]
    controller = MultiAgentController(agent_profile="three_group")
    row = run_scenario(scenario, controller, tmp_path / "three-agent")

    assert row["status"] == "completed"
    assert row["system"] == "multi_agent_three_agent"
    assert row["agent_count"] == 3
    assert 0 < row["inter_agent_messages"] < row["communication_messages"]
    assert controller.metadata()["agent_groups"] == {
        "coordinator": "coordinator",
        "rescue": "operations",
        "medical": "medical",
        "traffic": "operations",
        "logistics": "operations",
    }


def test_phase9_summary_keeps_live_gate_separate_from_engineering_gate():
    scenarios = load_benchmark(MANIFEST)
    engineering = [
        _row(scenario, system) for system in PHASE9_ENGINEERING_SYSTEMS for scenario in scenarios
    ]
    offline = summarize_phase9(engineering)
    assert offline["phase9_engineering_accepted"] is True
    assert offline["phase9_accepted"] is False

    live = [_row(scenario, "single_llm") for scenario in scenarios]
    for row in live[-4:]:
        row["status"] = "not_run"
        row["successful_model_responses"] = 0
        row["provider_model"] = None
    complete = summarize_phase9([*engineering, *live])

    assert complete["phase9_accepted"] is True
    assert complete["phase9_live_valid_runs"] == 96
    assert [point["agent_count"] for point in complete["phase9_agent_count_points"]] == [1, 3, 5]


def test_phase9_aggregate_writes_structured_tables_and_honest_deltas(tmp_path):
    scenarios = load_benchmark(MANIFEST)
    engineering_rows = [
        _row(scenario, system) for system in PHASE9_ENGINEERING_SYSTEMS for scenario in scenarios
    ]
    live_rows = [_row(scenario, "single_llm") for scenario in scenarios]
    # Phase 8 rows predate the agent-count/inter-agent schema.  Aggregation must
    # annotate their known architecture without rewriting recorded outcomes.
    for row in engineering_rows:
        if row["system"] == "multi_agent_centralized":
            row.pop("agent_count")
            row.pop("inter_agent_messages")
    for row in live_rows:
        row.pop("agent_count")
        row.pop("inter_agent_messages")
    engineering = tmp_path / "engineering"
    live = tmp_path / "live"
    engineering.mkdir()
    live.mkdir()
    (engineering / "evaluation_results.json").write_text(json.dumps(engineering_rows))
    (live / "evaluation_results.json.gz").write_bytes(
        gzip.compress(json.dumps(live_rows).encode(), mtime=0)
    )

    output = tmp_path / "aggregate"
    summary = aggregate_ablations(MANIFEST, [engineering, live], output)

    assert summary["phase9_engineering_accepted"] is True
    assert summary["phase9_accepted"] is True
    assert (
        summary["phase9_key_effects"]["structured_communication"]["mean_delta_rescue_rate"] == 1.0
    )
    assert [point["agent_count"] for point in summary["phase9_agent_count_points"]] == [1, 3, 5]
    assert len(json.loads((output / "evaluation_results.json").read_text())) == 700
    assert (output / "phase9_system_summary.csv").is_file()
    assert (output / "phase9_paired_deltas.csv").is_file()
    assert (output / "phase9_agent_count.csv").is_file()
    assert (output / "phase9_scenario_comparison.csv").is_file()
    for path in output.glob("*.csv"):
        assert b"\r" not in path.read_bytes()


def test_phase9_system_names_have_filesystem_safe_run_directories(tmp_path):
    scenario = load_benchmark(MANIFEST)[0]
    for system in PHASE9_ENGINEERING_SYSTEMS:
        path = run_directory(tmp_path, system, scenario)
        assert path.parent.name == system
        assert len(path.name) == 16
