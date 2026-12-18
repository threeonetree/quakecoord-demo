"""Phase 4 schema, validation, audit-link and timeline replay acceptance tests."""

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from quakecoord.agents.base import AgentRole
from quakecoord.coordination.message import (
    AgentMessage,
    MessageRejected,
    MessageType,
    StructuredMessageBus,
)
from quakecoord.coordination.replay import (
    MANIFEST_FILE,
    CommunicationManifest,
    replay_communication,
)
from quakecoord.evaluation.experiments import run_experiments
from quakecoord.evaluation.runner import run_scenario
from quakecoord.simulator.replay import replay_run
from quakecoord.simulator.scenario import Scenario
from quakecoord.workflows.graph import MultiAgentController

ROOT = Path(__file__).parents[2]
CASES = sorted((ROOT / "scenarios/dependencies").glob("*.json"))


def message_payload(sequence: int, type: MessageType) -> dict[str, object]:
    """Build one schema-valid payload for direct serialization checks."""
    is_reply = type in {
        MessageType.BID,
        MessageType.ACCEPT,
        MessageType.REJECT,
        MessageType.COMMIT,
    }
    return {
        "message_id": f"M{sequence:06d}",
        "sequence": sequence,
        "sender": AgentRole.RESCUE,
        "receiver": AgentRole.COORDINATOR,
        "type": type,
        "timestamp": 2,
        "priority": 3,
        "content": {"kind": "test"},
        "related_task": "INC-1" if type != MessageType.OBSERVATION else None,
        "in_reply_to": "M999999" if is_reply else None,
    }


def test_all_required_message_types_round_trip_json():
    expected = {
        "OBSERVATION",
        "REQUEST",
        "PROPOSAL",
        "BID",
        "ACCEPT",
        "REJECT",
        "COMMIT",
        "ALERT",
        "REPLAN",
    }
    assert {item.value for item in MessageType} == expected
    for sequence, message_type in enumerate(MessageType, start=1):
        message = AgentMessage.model_validate(message_payload(sequence, message_type))
        assert AgentMessage.model_validate_json(message.model_dump_json()) == message


@pytest.mark.parametrize(
    "change",
    [
        {"priority": 0},
        {"sender": AgentRole.RESCUE, "receiver": AgentRole.RESCUE},
        {"message_id": "wrong"},
        {"content": {}},
        {"unexpected": True},
    ],
)
def test_invalid_message_schema_is_rejected(change):
    payload = message_payload(1, MessageType.REQUEST)
    payload.update(change)
    with pytest.raises(ValidationError):
        AgentMessage.model_validate(payload)


def test_bus_rejects_unknown_and_mismatched_replies():
    bus = StructuredMessageBus()
    with pytest.raises(MessageRejected, match="unknown_reply_target"):
        bus.publish(
            sender=AgentRole.TRAFFIC,
            receiver=AgentRole.RESCUE,
            type=MessageType.ACCEPT,
            timestamp=0,
            priority=3,
            content={"kind": "route"},
            related_task="INC-1",
            in_reply_to="M999999",
        )

    request = bus.publish(
        sender=AgentRole.RESCUE,
        receiver=AgentRole.TRAFFIC,
        type=MessageType.REQUEST,
        timestamp=1,
        priority=3,
        content={"kind": "route"},
        related_task="INC-1",
    )
    with pytest.raises(MessageRejected, match="reply_participants_mismatch"):
        bus.publish(
            sender=AgentRole.LOGISTICS,
            receiver=AgentRole.RESCUE,
            type=MessageType.REJECT,
            timestamp=1,
            priority=3,
            content={"reason": "test"},
            related_task="INC-1",
            in_reply_to=request.message_id,
        )


@pytest.mark.parametrize("path", CASES, ids=lambda path: path.stem)
def test_scenario_timeline_replays_and_every_action_is_message_linked(path, tmp_path):
    run = tmp_path / path.stem
    row = run_scenario(Scenario.load(path), MultiAgentController(), run)
    replay = replay_communication(run)

    assert row["status"] == "completed"
    assert row["communication_replay_valid"] is True
    assert len(replay.messages) == row["communication_messages"] > 0
    assert len(replay.decisions) == row["important_decisions"] > 0
    messages = {message.message_id: message for message in replay.messages}
    for decision in replay.decisions:
        assert decision.decision_message_id in messages
        assert set(decision.source_message_ids) <= messages.keys()
    assert replay_run(run).done


def test_timeline_hash_detects_tampering(tmp_path):
    run = tmp_path / "tampered"
    scenario = Scenario.load(ROOT / "scenarios/dependencies/medical-traffic.json")
    run_scenario(scenario, MultiAgentController(), run)
    trace = run / "communication.jsonl"
    trace.write_text(trace.read_text().replace('"priority": 5', '"priority": 1', 1))
    with pytest.raises(ValueError, match="message hash mismatch"):
        replay_communication(run)


def test_replay_revalidates_schema_even_with_matching_hash(tmp_path):
    run = tmp_path / "invalid-schema"
    scenario = Scenario.load(ROOT / "scenarios/dependencies/medical-traffic.json")
    run_scenario(scenario, MultiAgentController(), run)
    trace = run / "communication.jsonl"
    lines = trace.read_text().splitlines()
    payload = json.loads(lines[0])
    payload["priority"] = 0
    lines[0] = json.dumps(payload, sort_keys=True)
    data = ("\n".join(lines) + "\n").encode()
    trace.write_bytes(data)
    manifest_path = run / MANIFEST_FILE
    manifest = CommunicationManifest.model_validate_json(manifest_path.read_text())
    manifest.message_sha256 = hashlib.sha256(data).hexdigest()
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n")
    with pytest.raises(ValueError, match="invalid communication line"):
        replay_communication(run)


def test_no_communication_scenario_has_a_replayable_empty_timeline(tmp_path):
    scenario = Scenario.load(ROOT / "scenarios/dependencies/medical-traffic.json")
    run = tmp_path / "empty"
    row = run_scenario(
        scenario,
        MultiAgentController(communication_enabled=False),
        run,
    )
    replay = replay_communication(run)
    assert row["communication_replay_valid"] is True
    assert replay.messages == ()
    assert replay.decisions == ()


def test_phase4_manifest_meets_structured_communication_acceptance(tmp_path):
    summary = run_experiments(
        ROOT / "benchmark/phase4-communication.json",
        tmp_path / "benchmark",
        ["multi_agent_centralized"],
    )
    assert summary["phase4_communication_accepted"] is True
    assert summary["phase4_replayable_runs"] == 3
