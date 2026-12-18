"""Write, validate and replay complete Phase 4 communication timelines."""

import gzip
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError

from quakecoord.coordination.decision import DecisionAudit
from quakecoord.coordination.message import (
    AgentMessage,
    MessageRejected,
    MessageType,
    StructuredMessageBus,
)
from quakecoord.simulator.base import Count, Model

MESSAGE_FILE = "communication.jsonl"
DECISION_FILE = "decision_audit.jsonl"
MANIFEST_FILE = "communication_manifest.json"


class CommunicationManifest(Model):
    """Hashes and counts make a saved timeline tamper-evident and replayable."""

    schema_version: Literal["phase4-v1"] = "phase4-v1"
    message_file: Literal["communication.jsonl"] = MESSAGE_FILE
    decision_file: Literal["decision_audit.jsonl"] = DECISION_FILE
    message_count: Count
    decision_count: Count
    message_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class CommunicationReplay(Model):
    """Validated replay result."""

    messages: tuple[AgentMessage, ...]
    decisions: tuple[DecisionAudit, ...]


def _jsonl(models: list[Model]) -> bytes:
    return "".join(
        json.dumps(model.model_dump(mode="json"), sort_keys=True, ensure_ascii=False) + "\n"
        for model in models
    ).encode()


def write_communication_timeline(
    directory: str | Path,
    messages: list[AgentMessage],
    decisions: list[DecisionAudit],
) -> CommunicationManifest:
    """Write canonical JSONL plus a hash manifest, including empty timelines."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    message_bytes = _jsonl(messages)
    decision_bytes = _jsonl(decisions)
    (root / MESSAGE_FILE).write_bytes(message_bytes)
    (root / DECISION_FILE).write_bytes(decision_bytes)
    manifest = CommunicationManifest(
        message_count=len(messages),
        decision_count=len(decisions),
        message_sha256=hashlib.sha256(message_bytes).hexdigest(),
        decision_sha256=hashlib.sha256(decision_bytes).hexdigest(),
    )
    (root / MANIFEST_FILE).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest


def _load_jsonl(path: Path, model_type: type[Model]) -> list[Model]:
    data = path.read_text(encoding="utf-8")
    result = []
    for line_number, line in enumerate(data.splitlines(), start=1):
        if not line:
            raise ValueError(f"blank communication line at {line_number}")
        try:
            result.append(model_type.model_validate_json(line))
        except (ValidationError, ValueError) as error:
            raise ValueError(f"invalid communication line at {line_number}") from error
    return result


def replay_communication(directory: str | Path) -> CommunicationReplay:
    """Revalidate timeline schema, hashes, ordering, replies and decision links."""
    root = Path(directory)
    manifest = CommunicationManifest.model_validate_json(
        (root / MANIFEST_FILE).read_text(encoding="utf-8")
    )
    message_bytes = (root / manifest.message_file).read_bytes()
    decision_bytes = (root / manifest.decision_file).read_bytes()
    if hashlib.sha256(message_bytes).hexdigest() != manifest.message_sha256:
        raise ValueError("communication message hash mismatch")
    if hashlib.sha256(decision_bytes).hexdigest() != manifest.decision_sha256:
        raise ValueError("communication decision hash mismatch")

    messages = [
        message
        for message in _load_jsonl(root / manifest.message_file, AgentMessage)
        if isinstance(message, AgentMessage)
    ]
    decisions = [
        decision
        for decision in _load_jsonl(root / manifest.decision_file, DecisionAudit)
        if isinstance(decision, DecisionAudit)
    ]
    if len(messages) != manifest.message_count or len(decisions) != manifest.decision_count:
        raise ValueError("communication count mismatch")

    bus = StructuredMessageBus()
    try:
        for message in messages:
            bus.accept(message)
    except MessageRejected as error:
        raise ValueError(f"communication replay rejected: {error.code}") from error
    by_id = {message.message_id: message for message in messages}
    for sequence, decision in enumerate(decisions, start=1):
        if decision.sequence != sequence:
            raise ValueError("non-contiguous decision sequence")
        linked = [by_id.get(message_id) for message_id in decision.source_message_ids]
        decision_message = by_id.get(decision.decision_message_id)
        if any(message is None for message in linked) or decision_message is None:
            raise ValueError("decision references unknown message")
        if decision_message.sender != decision.agent:
            raise ValueError("decision agent/message sender mismatch")
        if decision_message.related_task != decision.related_task:
            raise ValueError("decision task/message mismatch")
        if decision_message.timestamp != decision.tick:
            raise ValueError("decision tick/message mismatch")
        expected_type = {
            "PRIORITY": MessageType.PROPOSAL,
            "RESOURCE_AUCTION": MessageType.ACCEPT,
            "RESCUE_DISPATCH": MessageType.COMMIT,
            "MEDICAL_TRANSFER": MessageType.COMMIT,
            "REPLAN": MessageType.REPLAN,
        }[decision.kind]
        if decision_message.type != expected_type:
            raise ValueError("decision message has wrong type")
        if any(message.timestamp > decision.tick for message in linked if message is not None):
            raise ValueError("decision source occurs after decision")

    decision_trace = root / "decisions.jsonl.gz"
    referenced_decisions: set[str] = set()
    if decision_trace.exists():
        with gzip.open(decision_trace, "rt", encoding="utf-8") as trace:
            for line in trace:
                record = json.loads(line)
                ids = record.get("decision_ids", [])
                message_ids = record.get("message_ids", [])
                if (
                    record.get("communication_enabled") is True
                    and record.get("actions")
                    and not ids
                ):
                    raise ValueError("important action has no decision audit")
                if any(message_id not in by_id for message_id in message_ids):
                    raise ValueError("tick decision references unknown message")
                referenced_decisions.update(ids)
        known_decisions = {decision.decision_id for decision in decisions}
        if referenced_decisions != known_decisions:
            raise ValueError("decision audit/tick trace mismatch")

    return CommunicationReplay(messages=tuple(messages), decisions=tuple(decisions))
