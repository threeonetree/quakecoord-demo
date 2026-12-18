"""Phase 5 end-to-end conflict, protocol and negotiation replay acceptance."""

import json
from pathlib import Path

import pytest

from quakecoord.coordination.message import MessageType
from quakecoord.coordination.negotiation import replay_negotiations
from quakecoord.coordination.replay import replay_communication
from quakecoord.evaluation.benchmark import load_benchmark, run_directory
from quakecoord.evaluation.experiments import run_experiments
from quakecoord.evaluation.runner import run_scenario
from quakecoord.simulator.replay import replay_run
from quakecoord.workflows.graph import MultiAgentController

ROOT = Path(__file__).parents[2]
MANIFEST = ROOT / "benchmark/phase5-conflicts.json"


def test_all_20_conflict_cases_meet_phase5_acceptance(tmp_path):
    summary = run_experiments(
        MANIFEST,
        tmp_path / "benchmark",
        ["multi_agent_centralized"],
    )
    assert summary["phase5_negotiation_accepted"] is True
    assert summary["phase5_conflict_cases"] == 20
    assert summary["phase5_conflict_detection_rate"] == 1.0
    assert summary["phase5_valid_resolution_rate"] == 1.0
    assert summary["phase5_duplicate_resource_allocations"] == 0
    assert summary["phase5_non_fcfs_cases"] == 20

    rows = json.loads((tmp_path / "benchmark/evaluation_results.json").read_text())
    assert all(row["status"] == "completed" for row in rows)
    assert all(row["negotiation_replay_valid"] is True for row in rows)
    assert all(row["duplicate_resource_allocations"] == 0 for row in rows)


@pytest.mark.parametrize("scenario", load_benchmark(MANIFEST)[:2], ids=lambda item: item.id)
def test_negotiation_trace_has_full_protocol_and_non_fcfs_winner(scenario, tmp_path):
    controller = MultiAgentController()
    run = run_directory(tmp_path, controller.system_name, scenario)
    row = run_scenario(scenario, controller, run)
    negotiation = replay_negotiations(run)
    communication = replay_communication(run)

    assert row["conflicts_detected"] == 1
    assert row["non_fcfs_allocations"] == 1
    assert len(negotiation.audits) == 1
    audit = negotiation.audits[0]
    winner = audit.result.allocations[0]
    winning_bid = next(bid for bid in audit.bids if bid.id == winner.bid_id)
    rejected_bid = next(bid for bid in audit.bids if bid.id in audit.result.rejected_bid_ids)
    assert winning_bid.submitted_order == 2
    assert winning_bid.priority_score > rejected_bid.priority_score
    assert {message.type for message in communication.messages} >= {
        MessageType.PROPOSAL,
        MessageType.BID,
        MessageType.ACCEPT,
        MessageType.REJECT,
    }
    assert replay_run(run).done


def test_negotiation_trace_hash_detects_tampering(tmp_path):
    scenario = load_benchmark(MANIFEST)[0]
    run = tmp_path / "tampered"
    run_scenario(scenario, MultiAgentController(), run)
    trace = run / "negotiations.jsonl"
    trace.write_text(trace.read_text().replace('"submitted_order": 2', '"submitted_order": 1'))
    with pytest.raises(ValueError, match="negotiation hash mismatch"):
        replay_negotiations(run)


def test_conflict_fixtures_are_pinned_and_cover_both_resource_types():
    scenarios = load_benchmark(MANIFEST)
    assert len(scenarios) == 20
    kinds = {
        resource_type.value
        for scenario in scenarios
        for incident in scenario.incidents
        for resource_type in incident.required_resources
        if resource_type.value in {"EXCAVATOR", "FIRE_TRUCK"}
    }
    assert kinds == {"EXCAVATOR", "FIRE_TRUCK"}
