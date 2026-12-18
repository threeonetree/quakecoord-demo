"""Phase 6 event detection, automatic replanning and plan replay acceptance."""

import json
from pathlib import Path

import pytest

from quakecoord.coordination.message import MessageType
from quakecoord.coordination.replanner import (
    StateChangeDetector,
    replay_plans,
)
from quakecoord.evaluation.benchmark import load_benchmark, run_directory
from quakecoord.evaluation.experiments import run_experiments
from quakecoord.evaluation.runner import run_scenario
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.replay import replay_run
from quakecoord.workflows.graph import MultiAgentController

ROOT = Path(__file__).parents[2]
MANIFEST = ROOT / "benchmark/phase6-dynamic.json"


def _scenario(prefix: str):
    return next(item for item in load_benchmark(MANIFEST) if item.id.startswith(prefix))


def test_detector_does_not_read_or_reveal_future_event_schedule():
    scenario = _scenario("dynamic-road-")
    detector = StateChangeDetector()
    env = EarthquakeEnv(scenario=scenario)

    first = env.snapshot()
    assert first.events and first.events[0].tick == 1
    assert detector.detect(first) is None

    # A second current-state snapshot still does not reveal the scheduled road change.
    assert detector.detect(env.snapshot()) is None
    env.step([])
    batch = detector.detect(env.snapshot())
    assert batch is not None
    assert batch.detected_at == 1
    assert [change.kind for change in batch.changes] == ["ROAD"]
    assert batch.changes[0].after == "BLOCKED"


@pytest.mark.parametrize(
    "prefix,expected_kinds",
    [
        ("dynamic-road-", {"ROAD"}),
        ("dynamic-hospital-", {"HOSPITAL"}),
        ("dynamic-resource-", {"RESOURCE"}),
        ("dynamic-aftershock-", {"ROAD", "HOSPITAL", "RESOURCE"}),
    ],
)
def test_each_event_family_emits_alert_replan_and_replayable_plan(prefix, expected_kinds, tmp_path):
    scenario = _scenario(prefix)
    controller = MultiAgentController()
    run = tmp_path / scenario.id
    row = run_scenario(scenario, controller, run)

    replay = replay_plans(run)
    assert row["status"] == "completed"
    assert row["dynamic_events_detected"] == row["dynamic_events"] > 0
    assert row["max_detection_delay"] <= 1
    assert row["dynamic_recovery_success"] is True
    assert row["post_replan_duplicate_allocations"] == 0
    assert row["plan_replay_valid"] is True
    assert replay.replans
    assert {change.kind for change in replay.replans[0].changes} == expected_kinds
    assert {message.type for message in controller.message_trace} >= {
        MessageType.ALERT,
        MessageType.REPLAN,
        MessageType.COMMIT,
    }
    assert replay_run(run).done


def test_compound_case_preserves_v1_v2_v3_lineage(tmp_path):
    scenario = _scenario("dynamic-compound-")
    run = tmp_path / scenario.id
    row = run_scenario(scenario, MultiAgentController(), run)
    replay = replay_plans(run)

    assert row["max_plan_version"] >= 3
    assert [plan.version for plan in replay.plans] == list(range(1, len(replay.plans) + 1))
    assert replay.plans[0].trigger == "INITIAL"
    assert all(
        plan.parent_plan_id == replay.plans[index - 1].plan_id
        for index, plan in enumerate(replay.plans[1:], start=1)
    )
    assert len(replay.replans) >= 3


def test_plan_trace_hash_detects_tampering(tmp_path):
    scenario = _scenario("dynamic-road-")
    run = tmp_path / "tampered"
    run_scenario(scenario, MultiAgentController(), run)
    trace = run / "plans.jsonl"
    trace.write_text(trace.read_text().replace('"status": "ACTIVE"', '"status": "PENDING"', 1))
    with pytest.raises(ValueError, match="plan hash mismatch"):
        replay_plans(run)


def test_all_30_dynamic_cases_meet_phase6_acceptance(tmp_path):
    summary = run_experiments(
        MANIFEST,
        tmp_path / "benchmark",
        ["multi_agent_centralized"],
    )
    assert summary["phase6_replanning_accepted"] is True
    assert summary["phase6_dynamic_cases"] == 30
    assert summary["phase6_category_counts"] == {
        "road": 10,
        "hospital": 5,
        "resource": 5,
        "aftershock": 5,
        "compound": 5,
    }
    assert summary["phase6_change_detection_rate"] == 1.0
    assert summary["phase6_affected_task_identification_rate"] >= 0.95
    assert summary["phase6_automatic_replan_rate"] >= 0.95
    assert summary["phase6_feasible_recovery_rate"] >= 0.80
    assert summary["phase6_duplicate_allocations_after_replan"] == 0
    assert summary["phase6_plan_v3_cases"] == 5

    rows = json.loads((tmp_path / "benchmark/evaluation_results.json").read_text())
    assert all(row["status"] == "completed" for row in rows)
    assert all(row["plan_replay_valid"] is True for row in rows)


def test_fixture_manifest_has_all_required_event_types_and_counts():
    scenarios = load_benchmark(MANIFEST)
    assert len(scenarios) == 30
    assert sum(item.id.startswith("dynamic-road-") for item in scenarios) == 10
    assert all(item.events for item in scenarios)
    event_kinds = {event.kind for scenario in scenarios for event in scenario.events}
    assert event_kinds == {"road", "hospital", "resource", "aftershock", "new_incident"}


def test_run_directory_remains_collision_safe_for_dynamic_cases(tmp_path):
    scenario = _scenario("dynamic-road-")
    first = run_directory(tmp_path, "multi_agent_centralized", scenario)
    second = run_directory(tmp_path, "multi_agent_centralized", scenario)
    assert first == second
