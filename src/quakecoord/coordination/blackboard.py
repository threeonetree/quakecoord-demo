"""Schema-constrained shared blackboard for explicitly published Agent facts."""

import hashlib
import json
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, JsonValue, TypeAdapter, ValidationError, model_validator

from quakecoord.agents.base import AgentRole
from quakecoord.coordination.message import AgentMessage
from quakecoord.simulator.base import Count, Identifier, Model, PositiveCount
from quakecoord.simulator.resource import ResourceType

ENTRY_FILE = "blackboard.jsonl"
READ_FILE = "blackboard_reads.jsonl"
MANIFEST_FILE = "blackboard_manifest.json"


class BlackboardCategory(StrEnum):
    """The six public coordination collections required by Phase 7."""

    ACTIVE_INCIDENTS = "ACTIVE_INCIDENTS"
    RESOURCE_REQUESTS = "RESOURCE_REQUESTS"
    ACCEPTED_PLANS = "ACCEPTED_PLANS"
    CURRENT_ASSIGNMENTS = "CURRENT_ASSIGNMENTS"
    ALERTS = "ALERTS"
    PENDING_CONFLICTS = "PENDING_CONFLICTS"


class ActiveIncidentPost(Model):
    """A professional Agent's deliberately published incident summary."""

    category: Literal[BlackboardCategory.ACTIVE_INCIDENTS] = BlackboardCategory.ACTIVE_INCIDENTS
    report_id: Identifier
    incident_id: Identifier
    severity: int = Field(ge=1, le=5)
    affected_people: Count
    deadline: PositiveCount
    capability: Identifier


class ResourceRequestPost(Model):
    """A typed request, not a copy of Logistics' private inventory."""

    category: Literal[BlackboardCategory.RESOURCE_REQUESTS] = BlackboardCategory.RESOURCE_REQUESTS
    request_id: Identifier
    incident_id: Identifier
    resource_type: ResourceType
    quantity: PositiveCount
    status: Literal["PENDING", "ACCEPTED", "REJECTED"]


class AcceptedPlanPost(Model):
    """Coordinator-approved priority or replan reference."""

    category: Literal[BlackboardCategory.ACCEPTED_PLANS] = BlackboardCategory.ACCEPTED_PLANS
    plan_ref: Identifier
    version: PositiveCount
    trigger: Literal["PRIORITY", "EVENT", "RETRY"]
    incident_ids: tuple[Identifier, ...]
    status: Literal["ACCEPTED"] = "ACCEPTED"


class CurrentAssignmentPost(Model):
    """A committed action containing only explicitly shared assignment facts."""

    category: Literal[BlackboardCategory.CURRENT_ASSIGNMENTS] = (
        BlackboardCategory.CURRENT_ASSIGNMENTS
    )
    assignment_id: Identifier
    incident_id: Identifier
    action_kind: Literal["rescue", "transport"]
    resource_ids: tuple[Identifier, ...] = Field(min_length=1)
    status: Literal["COMMITTED"] = "COMMITTED"


class AlertPost(Model):
    """One currently observed operational change; future schedules are excluded."""

    category: Literal[BlackboardCategory.ALERTS] = BlackboardCategory.ALERTS
    alert_id: Identifier
    alert_kind: Literal["ROAD", "HOSPITAL", "RESOURCE", "NEW_INCIDENT"]
    entity_id: Identifier
    replan_id: Identifier
    before: JsonValue
    after: JsonValue


class PendingConflictPost(Model):
    """A resource competition and its eventual resolution state."""

    category: Literal[BlackboardCategory.PENDING_CONFLICTS] = BlackboardCategory.PENDING_CONFLICTS
    conflict_id: Identifier
    resource_type: ResourceType
    task_ids: tuple[Identifier, ...] = Field(min_length=2)
    requested: PositiveCount
    available: Count
    status: Literal["PENDING", "RESOLVED"]


BlackboardContent = Annotated[
    ActiveIncidentPost
    | ResourceRequestPost
    | AcceptedPlanPost
    | CurrentAssignmentPost
    | AlertPost
    | PendingConflictPost,
    Field(discriminator="category"),
]
CONTENT_ADAPTER: TypeAdapter[BlackboardContent] = TypeAdapter(BlackboardContent)


AUTHOR_PERMISSIONS: dict[BlackboardCategory, frozenset[AgentRole]] = {
    BlackboardCategory.ACTIVE_INCIDENTS: frozenset({AgentRole.RESCUE, AgentRole.MEDICAL}),
    BlackboardCategory.RESOURCE_REQUESTS: frozenset(
        {AgentRole.RESCUE, AgentRole.MEDICAL, AgentRole.LOGISTICS}
    ),
    BlackboardCategory.ACCEPTED_PLANS: frozenset({AgentRole.COORDINATOR}),
    BlackboardCategory.CURRENT_ASSIGNMENTS: frozenset(
        {AgentRole.RESCUE, AgentRole.MEDICAL, AgentRole.LOGISTICS}
    ),
    BlackboardCategory.ALERTS: frozenset(
        {AgentRole.RESCUE, AgentRole.MEDICAL, AgentRole.TRAFFIC, AgentRole.LOGISTICS}
    ),
    BlackboardCategory.PENDING_CONFLICTS: frozenset({AgentRole.LOGISTICS, AgentRole.COORDINATOR}),
}


class BlackboardEntry(Model):
    """One append-only, author-attributed publication."""

    schema_version: Literal["1.0"] = "1.0"
    entry_id: str = Field(pattern=r"^B[0-9]{6,}$")
    sequence: PositiveCount
    timestamp: Count
    author: AgentRole
    content: BlackboardContent
    source_message_id: str | None = Field(default=None, pattern=r"^M[0-9]{6,}$")

    @model_validator(mode="after")
    def valid_identity_and_author(self) -> "BlackboardEntry":
        if self.entry_id != f"B{self.sequence:06d}":
            raise ValueError("entry_id must match sequence")
        if self.author not in AUTHOR_PERMISSIONS[self.content.category]:
            raise ValueError("author cannot publish this category")
        return self


class BlackboardRead(Model):
    """Auditable proof that a role saw only selected published entries."""

    read_id: str = Field(pattern=r"^BR[0-9]{6,}$")
    sequence: PositiveCount
    timestamp: Count
    reader: AgentRole
    categories: tuple[BlackboardCategory, ...] = Field(min_length=1)
    visible_through_sequence: Count
    entry_ids: tuple[str, ...]

    @model_validator(mode="after")
    def valid_identity(self) -> "BlackboardRead":
        if self.read_id != f"BR{self.sequence:06d}":
            raise ValueError("read_id must match sequence")
        if len(set(self.categories)) != len(self.categories):
            raise ValueError("read categories must be unique")
        return self


class BlackboardRejected(ValueError):
    """Stable error for a rejected publication or read."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class SharedBlackboard:
    """Store only schema-validated posts supplied by Agents.

    The object has no simulator/environment parameter and cannot construct facts on
    its own. Entries and reads are detached on every boundary.
    """

    def __init__(self) -> None:
        self.__entries: list[BlackboardEntry] = []
        self.__reads: list[BlackboardRead] = []

    def publish(
        self,
        *,
        timestamp: int,
        author: AgentRole,
        content: BlackboardContent | dict[str, object],
        source_message_id: str | None = None,
    ) -> BlackboardEntry:
        """Validate and append one explicit publication."""
        try:
            parsed = CONTENT_ADAPTER.validate_python(content)
            entry = BlackboardEntry(
                entry_id=f"B{len(self.__entries) + 1:06d}",
                sequence=len(self.__entries) + 1,
                timestamp=timestamp,
                author=author,
                content=parsed,
                source_message_id=source_message_id,
            )
        except (ValidationError, ValueError) as error:
            raise BlackboardRejected("invalid_publication") from error
        if self.__entries and entry.timestamp < self.__entries[-1].timestamp:
            raise BlackboardRejected("timestamp_regression")
        self.__entries.append(entry)
        return entry.model_copy(deep=True)

    def read(
        self,
        *,
        timestamp: int,
        reader: AgentRole,
        categories: tuple[BlackboardCategory, ...],
    ) -> tuple[BlackboardEntry, ...]:
        """Return only already-published entries in requested collections."""
        if not categories or len(set(categories)) != len(categories):
            raise BlackboardRejected("invalid_read")
        selected = tuple(
            entry.model_copy(deep=True)
            for entry in self.__entries
            if entry.timestamp <= timestamp and entry.content.category in categories
        )
        read = BlackboardRead(
            read_id=f"BR{len(self.__reads) + 1:06d}",
            sequence=len(self.__reads) + 1,
            timestamp=timestamp,
            reader=reader,
            categories=categories,
            visible_through_sequence=len(self.__entries),
            entry_ids=tuple(entry.entry_id for entry in selected),
        )
        self.__reads.append(read)
        return selected

    def entries(self) -> list[BlackboardEntry]:
        """Return a detached publication timeline."""
        return [entry.model_copy(deep=True) for entry in self.__entries]

    def reads(self) -> list[BlackboardRead]:
        """Return detached access receipts."""
        return [read.model_copy(deep=True) for read in self.__reads]


class BlackboardManifest(Model):
    """Hashes and counts for deterministic Phase 7 replay."""

    schema_version: Literal["phase7-v1"] = "phase7-v1"
    entry_file: Literal["blackboard.jsonl"] = ENTRY_FILE
    read_file: Literal["blackboard_reads.jsonl"] = READ_FILE
    entry_count: Count
    read_count: Count
    entry_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    read_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class BlackboardReplay(Model):
    """Validated publications and read receipts."""

    entries: tuple[BlackboardEntry, ...]
    reads: tuple[BlackboardRead, ...]


def _jsonl(items: list[Model]) -> bytes:
    return "".join(
        json.dumps(item.model_dump(mode="json"), sort_keys=True, ensure_ascii=False) + "\n"
        for item in items
    ).encode()


def write_blackboard_timeline(
    directory: str | Path,
    entries: list[BlackboardEntry],
    reads: list[BlackboardRead],
) -> BlackboardManifest:
    """Write canonical, tamper-evident blackboard evidence, including empty traces."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    entry_bytes = _jsonl(entries)
    read_bytes = _jsonl(reads)
    (root / ENTRY_FILE).write_bytes(entry_bytes)
    (root / READ_FILE).write_bytes(read_bytes)
    manifest = BlackboardManifest(
        entry_count=len(entries),
        read_count=len(reads),
        entry_sha256=hashlib.sha256(entry_bytes).hexdigest(),
        read_sha256=hashlib.sha256(read_bytes).hexdigest(),
    )
    (root / MANIFEST_FILE).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest


def _load_jsonl(path: Path, model_type: type[Model]) -> list[Model]:
    result = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line:
            raise ValueError(f"blank blackboard line at {line_number}")
        try:
            result.append(model_type.model_validate_json(line))
        except (ValidationError, ValueError) as error:
            raise ValueError(f"invalid blackboard line at {line_number}") from error
    return result


def replay_blackboard(directory: str | Path) -> BlackboardReplay:
    """Revalidate hashes, authorship, ordering and every historical read."""
    root = Path(directory)
    manifest = BlackboardManifest.model_validate_json(
        (root / MANIFEST_FILE).read_text(encoding="utf-8")
    )
    entry_bytes = (root / manifest.entry_file).read_bytes()
    read_bytes = (root / manifest.read_file).read_bytes()
    if hashlib.sha256(entry_bytes).hexdigest() != manifest.entry_sha256:
        raise ValueError("blackboard entry hash mismatch")
    if hashlib.sha256(read_bytes).hexdigest() != manifest.read_sha256:
        raise ValueError("blackboard read hash mismatch")
    entries = [
        item
        for item in _load_jsonl(root / manifest.entry_file, BlackboardEntry)
        if isinstance(item, BlackboardEntry)
    ]
    reads = [
        item
        for item in _load_jsonl(root / manifest.read_file, BlackboardRead)
        if isinstance(item, BlackboardRead)
    ]
    if len(entries) != manifest.entry_count or len(reads) != manifest.read_count:
        raise ValueError("blackboard count mismatch")
    for sequence, entry in enumerate(entries, start=1):
        if entry.sequence != sequence:
            raise ValueError("non-contiguous blackboard entries")
        if sequence > 1 and entry.timestamp < entries[sequence - 2].timestamp:
            raise ValueError("blackboard timestamp regression")
    by_id = {entry.entry_id: entry for entry in entries}
    for sequence, read in enumerate(reads, start=1):
        if read.sequence != sequence:
            raise ValueError("non-contiguous blackboard reads")
        expected = tuple(
            entry.entry_id
            for entry in entries[: read.visible_through_sequence]
            if entry.timestamp <= read.timestamp and entry.content.category in read.categories
        )
        if (
            read.visible_through_sequence > len(entries)
            or read.entry_ids != expected
            or any(entry_id not in by_id for entry_id in read.entry_ids)
        ):
            raise ValueError("blackboard read does not match published state")
    return BlackboardReplay(entries=tuple(entries), reads=tuple(reads))


def validate_blackboard_links(replay: BlackboardReplay, messages: Iterable[AgentMessage]) -> None:
    """Cross-check publication notices and source messages in both directions."""
    message_list = list(messages)
    by_message = {message.message_id: message for message in message_list}
    by_entry = {entry.entry_id: entry for entry in replay.entries}
    for entry in replay.entries:
        if entry.source_message_id is None:
            continue
        source = by_message.get(entry.source_message_id)
        if source is None:
            raise ValueError("blackboard publication references unknown message")
        if source.sender != entry.author or source.timestamp > entry.timestamp:
            raise ValueError("blackboard publication/source mismatch")
    for message in message_list:
        entry_id = message.content.get("blackboard_entry_id")
        if entry_id is None:
            continue
        entry = by_entry.get(str(entry_id))
        if entry is None:
            raise ValueError("message references unknown blackboard publication")
        if entry.author != message.sender or entry.timestamp > message.timestamp:
            raise ValueError("message/blackboard publication mismatch")
