"""Phase 8 benchmark scale, system separation, aggregation, and acceptance tests."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from quakecoord.evaluation.aggregate import aggregate_experiments
from quakecoord.evaluation.benchmark import load_benchmark
from quakecoord.evaluation.phase8 import PHASE8_SYSTEMS, summarize_phase8
from quakecoord.evaluation.runner import run_scenario
from quakecoord.simulator.city_map import RoadStatus
from quakecoord.simulator.events import AftershockEvent, RoadEvent
from quakecoord.workflows.graph import MultiAgentController

ROOT = Path(__file__).parents[2]
MANIFEST = ROOT / "benchmark/phase8.json"


def _row(scenario: Any, system: str) -> dict[str, Any]:
    live = system == "single_llm"
    dynamic = bool(scenario.events)
    return {
        "scenario_id": scenario.id,
        "scenario_sha256": hashlib.sha256(scenario.model_dump_json().encode()).hexdigest(),
        "seed": scenario.seed,
        "difficulty": scenario.difficulty,
        "system": system,
        "model_kind": "live_llm" if live else "none",
        "model_provider": "bailian" if live else None,
        "requested_model": "qwen-test" if live else None,
        "provider_model": "qwen-test" if live else None,
        "provider_models": ["qwen-test"] if live else [],
        "model_configuration_sha256": "test-configuration" if live else None,
        "status": "completed",
        "stopped_reason": None,
        "controller_errors": 0,
        "tool_errors": 0,
        "execution_rejections": 0,
        "model_budget_exhausted": False,
        "successful_model_responses": 1 if live else 0,
        "rescue_rate": 1.0,
        "casualty_rate": 0.0,
        "average_response_time": 5.0,
        "resource_utilization": 0.5,
        "total_completion_time": 20.0,
        "communication_messages": 10 if system.startswith("multi_agent") else 0,
        "tool_calls": 12,
        "total_tokens": 100 if live else 0,
        "conflicts_detected": int(
            system == "multi_agent_centralized" and scenario.difficulty in ("hard", "extreme")
        ),
        "automatic_replans": int(system == "multi_agent_centralized" and dynamic),
        "dynamic_events": len(scenario.events),
        "dynamic_recovery_success": dynamic and system == "multi_agent_centralized",
        "replanning_success": dynamic and system == "multi_agent_centralized",
    }


def test_phase8_manifest_has_100_balanced_frozen_scenarios_and_required_stressors():
    scenarios = load_benchmark(MANIFEST)
    counts = Counter(scenario.difficulty for scenario in scenarios)

    assert len(scenarios) == len({scenario.id for scenario in scenarios}) == 100
    assert counts == {"easy": 25, "medium": 25, "hard": 25, "extreme": 25}
    assert {len(scenario.incidents) for scenario in scenarios if scenario.difficulty == "easy"} == {
        3
    }
    assert {
        len(scenario.incidents) for scenario in scenarios if scenario.difficulty == "medium"
    } == {6}
    assert {len(scenario.incidents) for scenario in scenarios if scenario.difficulty == "hard"} == {
        10
    }
    assert (
        min(len(scenario.incidents) for scenario in scenarios if scenario.difficulty == "extreme")
        >= 15
    )
    assert all(
        any(event.kind == "road" for event in scenario.events)
        for scenario in scenarios
        if scenario.difficulty == "hard"
    )
    assert all(
        {event.kind for event in scenario.events}
        >= {"aftershock", "hospital", "resource", "new_incident"}
        for scenario in scenarios
        if scenario.difficulty == "extreme"
    )
    for scenario in scenarios:
        for event in scenario.events:
            if isinstance(event, RoadEvent) and event.status == RoadStatus.BLOCKED:
                assert scenario.city.road(event.source, event.target).status != RoadStatus.BLOCKED
            if isinstance(event, AftershockEvent):
                assert all(
                    scenario.city.road(source, target).status != RoadStatus.BLOCKED
                    for source, target in event.blocked_roads
                )


def test_basic_and_full_multi_agent_are_distinct_configurations_and_behaviours(tmp_path):
    conflict, dynamic = load_benchmark(ROOT / "benchmark/phase7-coordination.json")[-3:-1]
    basic = MultiAgentController(negotiation_enabled=False, replanning_enabled=False)
    full = MultiAgentController()

    basic_conflict = run_scenario(conflict, basic, tmp_path / "basic-conflict")
    full_conflict = run_scenario(conflict, full, tmp_path / "full-conflict")
    basic_dynamic = run_scenario(
        dynamic,
        MultiAgentController(negotiation_enabled=False, replanning_enabled=False),
        tmp_path / "basic-dynamic",
    )
    full_dynamic = run_scenario(dynamic, MultiAgentController(), tmp_path / "full-dynamic")

    assert basic.system_name == "multi_agent_basic"
    assert full.system_name == "multi_agent_centralized"
    assert basic.metadata()["negotiation_enabled"] is False
    assert basic.metadata()["replanning_enabled"] is False
    assert full.metadata()["negotiation_enabled"] is True
    assert full.metadata()["replanning_enabled"] is True
    assert basic_conflict["negotiation_rounds"] == 0
    assert full_conflict["negotiation_rounds"] > 0
    assert basic_dynamic["automatic_replans"] == 0
    assert full_dynamic["automatic_replans"] > 0
    assert all(
        row["status"] == "completed"
        for row in (basic_conflict, full_conflict, basic_dynamic, full_dynamic)
    )


@pytest.mark.parametrize("scenario_id", ["extreme-8346", "extreme-8363"])
def test_phase8_extreme_regressions_remain_normal_runs(scenario_id, tmp_path):
    scenario = next(item for item in load_benchmark(MANIFEST) if item.id == scenario_id)
    row = run_scenario(scenario, MultiAgentController(), tmp_path / scenario_id)

    assert row["status"] == "completed"
    assert row["tool_errors"] == 0
    assert row["controller_errors"] == 0
    assert row["execution_rejections"] == 0
    if scenario_id == "extreme-8346":
        assert row["infeasible_tool_outcomes"] > 0


def test_phase8_acceptance_separates_offline_engineering_from_live_evidence():
    scenarios = load_benchmark(MANIFEST)
    offline = [
        _row(scenario, system)
        for system in ("rule_based", "multi_agent_basic", "multi_agent_centralized")
        for scenario in scenarios
    ]
    engineering = summarize_phase8(offline)
    assert engineering["phase8_engineering_accepted"] is True
    assert engineering["phase8_accepted"] is False
    assert engineering["phase8_scenario_count"] == 100
    assert engineering["phase8_live_valid_runs"] == 0

    complete = summarize_phase8(
        [*offline, *(_row(scenario, "single_llm") for scenario in scenarios)]
    )
    assert complete["phase8_accepted"] is True
    assert complete["phase8_live_valid_runs"] == 100
    assert {item["baseline"] for item in complete["phase8_paired_comparisons"]} == {
        "rule_based",
        "single_llm",
        "multi_agent_basic",
    }


def test_phase8_aggregate_combines_disjoint_shards_and_writes_comparisons(tmp_path):
    scenarios = load_benchmark(MANIFEST)
    offline_rows = [
        _row(scenario, system)
        for system in ("rule_based", "multi_agent_basic", "multi_agent_centralized")
        for scenario in scenarios
    ]
    live_rows = [_row(scenario, "single_llm") for scenario in scenarios]
    offline = tmp_path / "offline"
    live = tmp_path / "live"
    offline.mkdir()
    live.mkdir()
    (offline / "evaluation_results.json").write_text(json.dumps(offline_rows))
    (live / "evaluation_results.json").write_text(json.dumps(live_rows))
    (live / "summary.json").write_text(
        json.dumps(
            {
                "model_configuration": {
                    "provider": "bailian",
                    "base_url": "https://example.invalid/v1",
                    "model": "qwen-test",
                    "max_model_calls": 24,
                }
            }
        )
    )

    output = tmp_path / "aggregate"
    summary = aggregate_experiments(MANIFEST, [offline, live], output)

    assert summary["phase8_accepted"] is True
    assert len(json.loads((output / "evaluation_results.json").read_text())) == 400
    assert (output / "phase8_scenario_comparison.csv").is_file()
    assert (output / "phase8_system_summary.csv").is_file()
    assert (output / "phase8_paired_deltas.csv").is_file()
    assert "Full A/B/C/D gate: **PASS**" in (output / "phase8_summary.md").read_text()
    assert list(summary["phase8_required_systems"]) == list(PHASE8_SYSTEMS)
    assert summary["phase8_live_model_consistent"] is True
    assert summary["phase8_live_provider_models"] == ["qwen-test"]
    for path in output.glob("*.csv"):
        assert b"\r" not in path.read_bytes(), f"CSV must be LF-only: {path.name}"


def test_phase8_aggregate_rejects_mixed_live_model_configurations(tmp_path):
    scenarios = load_benchmark(MANIFEST)[:2]
    inputs = []
    for index, scenario in enumerate(scenarios):
        directory = tmp_path / f"live-{index}"
        directory.mkdir()
        (directory / "evaluation_results.json").write_text(
            json.dumps([_row(scenario, "single_llm")])
        )
        (directory / "summary.json").write_text(
            json.dumps(
                {
                    "model_configuration": {
                        "provider": "bailian",
                        "base_url": "https://example.invalid/v1",
                        "model": f"qwen-test-{index}",
                        "max_model_calls": 24,
                    }
                }
            )
        )
        inputs.append(directory)

    with pytest.raises(ValueError, match="model configuration mismatch"):
        aggregate_experiments(MANIFEST, inputs, tmp_path / "aggregate")


def test_phase8_aggregate_recovers_provider_model_from_legacy_run_trace(tmp_path):
    scenario = load_benchmark(MANIFEST)[0]
    row = _row(scenario, "single_llm")
    for field in (
        "model_provider",
        "requested_model",
        "provider_model",
        "provider_models",
        "model_configuration_sha256",
    ):
        row.pop(field)
    live = tmp_path / "legacy-live"
    run = live / "runs" / "single_llm" / "run-id"
    run.mkdir(parents=True)
    (live / "evaluation_results.json").write_text(json.dumps([row]))
    (live / "summary.json").write_text(
        json.dumps(
            {
                "model_configuration": {
                    "provider": "bailian",
                    "base_url": "https://example.invalid/v1",
                    "model": "qwen-test",
                    "max_model_calls": 24,
                }
            }
        )
    )
    (run / "result.json").write_text(json.dumps({"scenario_id": scenario.id}))
    (run / "controller.json").write_text(
        json.dumps(
            {
                "receipts": [
                    {
                        "status": "success",
                        "provider_model": "qwen-test",
                    }
                ]
            }
        )
    )

    output = tmp_path / "aggregate"
    summary = aggregate_experiments(MANIFEST, [live], output)
    recovered = json.loads((output / "evaluation_results.json").read_text())[0]

    assert recovered["model_provider"] == "bailian"
    assert recovered["requested_model"] == "qwen-test"
    assert recovered["provider_model"] == "qwen-test"
    assert recovered["model_configuration_sha256"]
    assert summary["phase8_live_valid_runs"] == 1
