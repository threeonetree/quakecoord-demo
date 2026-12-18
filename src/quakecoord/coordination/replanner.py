"""State-diff event detection, affected-task analysis and replayable plan versions."""

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, JsonValue, model_validator

from quakecoord.agents.base import AgentRole
from quakecoord.simulator.actions import Action
from quakecoord.simulator.base import Count, Model, PositiveCount
from quakecoord.simulator.city_map import RoadStatus
from quakecoord.simulator.hospital import FacilityStatus
from quakecoord.simulator.resource import ResourceStatus, ResourceType
from quakecoord.simulator.state import SimulationState
from quakecoord.tools.planning import PriorityPlanner

ChangeKind = Literal["ROAD", "HOSPITAL", "RESOURCE", "NEW_INCIDENT"]
PlanTrigger = Literal["INITIAL", "EVENT", "RETRY"]

PLAN_FILE = "plans.jsonl"
REPLAN_FILE = "replans.jsonl"
MANIFEST_FILE = "plan_manifest.json"


class ObservedChange(Model):
    """One operational state transition inferred without reading future events."""

    change_id: str = Field(pattern=r"^C[0-9]{6,}$")
    sequence: PositiveCount
    detected_at: Count
    kind: ChangeKind
    entity_id: str = Field(min_length=1)
    before: JsonValue
    after: JsonValue

    @model_validator(mode="after")
    def valid_identity(self) -> "ObservedChange":
        if self.change_id != f"C{self.sequence:06d}":
            raise ValueError("change_id must match sequence")
        if self.before == self.after:
            raise ValueError("change must alter operational state")
        return self


class ChangeBatch(Model):
    """All independently observed changes at a single visible simulation tick."""

    replan_id: str = Field(pattern=r"^R[0-9]{6,}$")
    sequence: PositiveCount
    detected_at: Count
    cause: Literal["road", "hospital", "resource", "new_incident", "compound"]
    changes: tuple[ObservedChange, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_batch(self) -> "ChangeBatch":
        if self.replan_id != f"R{self.sequence:06d}":
            raise ValueError("replan_id must match sequence")
        if any(change.detected_at != self.detected_at for change in self.changes):
            raise ValueError("batch changes must share a detection tick")
        return self


class ImpactAnalysis(Model):
    """Tasks and roles that must reconsider a plan after a change batch."""

    affected_task_ids: tuple[str, ...]
    affected_incident_ids: tuple[str, ...]
    roles: tuple[AgentRole, ...]
    reasons: dict[str, tuple[str, ...]]


class PlanVersion(Model):
    """Immutable, parent-linked plan snapshot."""

    plan_id: str = Field(pattern=r"^P[0-9]{6,}$")
    version: PositiveCount
    parent_plan_id: str | None = Field(default=None, pattern=r"^P[0-9]{6,}$")
    created_at: Count
    trigger: PlanTrigger
    replan_id: str | None = Field(default=None, pattern=r"^R[0-9]{6,}$")
    source_change_ids: tuple[str, ...] = ()
    affected_task_ids: tuple[str, ...] = ()
    actions: tuple[dict[str, JsonValue], ...] = ()
    status: Literal["ACTIVE", "PENDING"] = "ACTIVE"

    @model_validator(mode="after")
    def valid_version(self) -> "PlanVersion":
        if self.plan_id != f"P{self.version:06d}":
            raise ValueError("plan_id must match version")
        if self.version == 1 and self.parent_plan_id is not None:
            raise ValueError("initial plan cannot have a parent")
        if self.version > 1 and self.parent_plan_id != f"P{self.version - 1:06d}":
            raise ValueError("plan parent must be the preceding version")
        if self.trigger == "INITIAL" and self.replan_id is not None:
            raise ValueError("initial plan cannot reference a replan")
        if self.trigger != "INITIAL" and self.replan_id is None:
            raise ValueError("replanned version requires replan_id")
        return self


class ReplanAudit(Model):
    """A complete event-to-message-to-plan evidence chain."""

    replan_id: str = Field(pattern=r"^R[0-9]{6,}$")
    sequence: PositiveCount
    detected_at: Count
    cause: str = Field(min_length=1)
    changes: tuple[ObservedChange, ...] = Field(min_length=1)
    affected_task_ids: tuple[str, ...]
    affected_incident_ids: tuple[str, ...]
    alert_message_ids: tuple[str, ...] = Field(min_length=1)
    replan_message_ids: tuple[str, ...] = Field(min_length=1)
    plan_id: str = Field(pattern=r"^P[0-9]{6,}$")
    planned_actions: tuple[dict[str, JsonValue], ...]
    pending_task_ids: tuple[str, ...]

    @model_validator(mode="after")
    def valid_identity(self) -> "ReplanAudit":
        if self.replan_id != f"R{self.sequence:06d}":
            raise ValueError("replan_id must match sequence")
        if any(change.detected_at != self.detected_at for change in self.changes):
            raise ValueError("audit changes must share the detection tick")
        return self


class PlanManifest(Model):
    """Tamper-evident plan/replan timeline manifest."""

    schema_version: Literal["phase6-v1"] = "phase6-v1"
    plan_file: Literal["plans.jsonl"] = PLAN_FILE
    replan_file: Literal["replans.jsonl"] = REPLAN_FILE
    plan_count: Count
    replan_count: Count
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    replan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class PlanReplay(Model):
    """Schema-validated replay result for the complete plan lineage."""

    plans: tuple[PlanVersion, ...]
    replans: tuple[ReplanAudit, ...]


class StateChangeDetector:
    """Compare only current operational facts; scheduled future events are ignored."""

    def __init__(self) -> None:
        self._previous: dict[str, Any] | None = None
        self._change_sequence = 0
        self._batch_sequence = 0

    @staticmethod
    def _signature(state: SimulationState) -> dict[str, Any]:
        return {
            "roads": {"--".join(road.key): road.status.value for road in state.city.roads},
            "hospitals": {
                hospital.id: {
                    "capacity": hospital.capacity,
                    "status": hospital.status.value,
                }
                for hospital in state.hospitals.values()
            },
            # Normal travel/work transitions are intentionally excluded.
            "resources": {
                resource.id: resource.status == ResourceStatus.BROKEN
                for resource in state.resources.values()
            },
            "incidents": sorted(state.incidents),
        }

    def detect(self, state: SimulationState) -> ChangeBatch | None:
        """Return changes visible now, never the environment's future event schedule."""
        current = self._signature(state)
        previous = self._previous
        self._previous = current
        if previous is None:
            return None
        raw: list[tuple[ChangeKind, str, JsonValue, JsonValue]] = []
        for entity_id, after in sorted(current["roads"].items()):
            before = previous["roads"].get(entity_id)
            if before != after:
                raw.append(("ROAD", entity_id, before, after))
        for entity_id, after in sorted(current["hospitals"].items()):
            before = previous["hospitals"].get(entity_id)
            if before != after:
                raw.append(("HOSPITAL", entity_id, before, after))
        for entity_id, after in sorted(current["resources"].items()):
            before = previous["resources"].get(entity_id)
            if before != after:
                raw.append(("RESOURCE", entity_id, before, after))
        previous_incidents = set(previous["incidents"])
        for entity_id in sorted(set(current["incidents"]) - previous_incidents):
            raw.append(("NEW_INCIDENT", entity_id, None, {"present": True}))
        if not raw:
            return None
        changes = []
        for kind, entity_id, before, after in raw:
            self._change_sequence += 1
            changes.append(
                ObservedChange(
                    change_id=f"C{self._change_sequence:06d}",
                    sequence=self._change_sequence,
                    detected_at=state.tick,
                    kind=kind,
                    entity_id=entity_id,
                    before=before,
                    after=after,
                )
            )
        self._batch_sequence += 1
        cause = changes[0].kind.lower() if len(changes) == 1 else "compound"
        return ChangeBatch(
            replan_id=f"R{self._batch_sequence:06d}",
            sequence=self._batch_sequence,
            detected_at=state.tick,
            cause=cause,
            changes=tuple(changes),
        )


def _task_roles(state: SimulationState, task_id: str) -> set[AgentRole]:
    task = state.tasks[task_id]
    roles = {AgentRole.MEDICAL if task.kind == "transport" else AgentRole.RESCUE}
    for resource_id in task.resource_ids:
        resource_type = state.resources[resource_id].type
        if resource_type in {ResourceType.EXCAVATOR, ResourceType.FIRE_TRUCK}:
            roles.add(AgentRole.LOGISTICS)
    return roles


def analyze_impact(state: SimulationState, batch: ChangeBatch) -> ImpactAnalysis:
    """Identify affected active tasks from current assignments and route suffixes."""
    task_reasons: dict[str, set[str]] = {}
    incident_ids: set[str] = set()
    roles: set[AgentRole] = set()
    for change in batch.changes:
        if change.kind == "ROAD":
            roles.add(AgentRole.TRAFFIC)
            edge = tuple(change.entity_id.split("--"))
            if change.after != RoadStatus.BLOCKED.value:
                continue
            for task in state.tasks.values():
                if not task.active:
                    continue
                for resource_id in task.resource_ids:
                    resource = state.resources[resource_id]
                    path = [resource.location, *resource.route]
                    route_edges = {
                        tuple(sorted((source, target)))
                        for source, target in zip(path, path[1:], strict=False)
                    }
                    if tuple(sorted(edge)) in route_edges:
                        task_reasons.setdefault(task.id, set()).add(change.change_id)
        elif change.kind == "HOSPITAL":
            roles.add(AgentRole.MEDICAL)
            for task in state.tasks.values():
                if (
                    task.active
                    and task.kind == "transport"
                    and task.hospital_id == change.entity_id
                ):
                    hospital = state.hospitals[change.entity_id]
                    if hospital.status != FacilityStatus.OPEN or not task.bed_reserved:
                        task_reasons.setdefault(task.id, set()).add(change.change_id)
        elif change.kind == "RESOURCE":
            resource = state.resources[change.entity_id]
            if resource.type == ResourceType.AMBULANCE:
                roles.add(AgentRole.MEDICAL)
            elif resource.type == ResourceType.RESCUE_TEAM:
                roles.add(AgentRole.RESCUE)
            else:
                roles.add(AgentRole.LOGISTICS)
            if change.after is True and resource.task_id:
                task_reasons.setdefault(resource.task_id, set()).add(change.change_id)
        else:
            incident = state.incidents[change.entity_id]
            incident_ids.add(incident.id)
            if incident.required_resources or incident.trapped_people:
                roles.add(AgentRole.RESCUE)
            if incident.injured_people:
                roles.add(AgentRole.MEDICAL)
    for task_id in task_reasons:
        task = state.tasks[task_id]
        if task.incident_id:
            incident_ids.add(task.incident_id)
        roles.update(_task_roles(state, task_id))
    return ImpactAnalysis(
        affected_task_ids=tuple(sorted(task_reasons)),
        affected_incident_ids=tuple(sorted(incident_ids)),
        roles=tuple(sorted(roles, key=lambda role: role.value)),
        reasons={key: tuple(sorted(value)) for key, value in sorted(task_reasons.items())},
    )


def repair_actions(state: SimulationState, task_ids: set[str]) -> list[Action]:
    """Use deterministic feasibility logic to repair the requested active tasks."""
    active = sorted(
        task_id
        for task_id in task_ids
        if state.tasks.get(task_id) is not None and state.tasks[task_id].active
    )
    if not active:
        return []
    plan = PriorityPlanner(state.model_copy(deep=True)).repair(active)
    return [action.model_copy(deep=True) for action in plan.actions]


def task_is_disrupted(state: SimulationState, task_id: str) -> bool:
    """Whether an active task still needs a future repair attempt."""
    task = state.tasks.get(task_id)
    if task is None or not task.active:
        return False
    resources = [state.resources[resource_id] for resource_id in task.resource_ids]
    if any(resource.status == ResourceStatus.BROKEN for resource in resources):
        return True
    if any(
        resource.route
        and state.city.road(resource.location, resource.route[0]).status == RoadStatus.BLOCKED
        for resource in resources
    ):
        return True
    if task.kind == "transport":
        hospital = state.hospitals[task.hospital_id]
        return not task.bed_reserved or hospital.status != FacilityStatus.OPEN
    return False


def new_plan(
    plans: list[PlanVersion],
    *,
    tick: int,
    trigger: PlanTrigger,
    actions: list[Action],
    batch: ChangeBatch | None = None,
    affected_task_ids: tuple[str, ...] = (),
    pending: bool = False,
) -> PlanVersion:
    """Append a strictly sequential immutable plan version."""
    version = len(plans) + 1
    plan = PlanVersion(
        plan_id=f"P{version:06d}",
        version=version,
        parent_plan_id=f"P{version - 1:06d}" if version > 1 else None,
        created_at=tick,
        trigger=trigger,
        replan_id=batch.replan_id if batch else None,
        source_change_ids=tuple(change.change_id for change in batch.changes) if batch else (),
        affected_task_ids=affected_task_ids,
        actions=tuple(action.model_dump(mode="json") for action in actions),
        status="PENDING" if pending else "ACTIVE",
    )
    plans.append(plan)
    return plan


def _jsonl(models: list[Model]) -> bytes:
    return "".join(
        json.dumps(model.model_dump(mode="json"), sort_keys=True, ensure_ascii=False) + "\n"
        for model in models
    ).encode()


def write_plan_timeline(
    directory: str | Path, plans: list[PlanVersion], replans: list[ReplanAudit]
) -> PlanManifest:
    """Write canonical plan evidence and a SHA256 manifest."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    plan_bytes = _jsonl(plans)
    replan_bytes = _jsonl(replans)
    (root / PLAN_FILE).write_bytes(plan_bytes)
    (root / REPLAN_FILE).write_bytes(replan_bytes)
    manifest = PlanManifest(
        plan_count=len(plans),
        replan_count=len(replans),
        plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
        replan_sha256=hashlib.sha256(replan_bytes).hexdigest(),
    )
    (root / MANIFEST_FILE).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest


def replay_plans(directory: str | Path) -> PlanReplay:
    """Revalidate hashes, schemas, lineage and all replan-to-plan links."""
    root = Path(directory)
    manifest = PlanManifest.model_validate_json((root / MANIFEST_FILE).read_text())
    plan_bytes = (root / manifest.plan_file).read_bytes()
    replan_bytes = (root / manifest.replan_file).read_bytes()
    if hashlib.sha256(plan_bytes).hexdigest() != manifest.plan_sha256:
        raise ValueError("plan hash mismatch")
    if hashlib.sha256(replan_bytes).hexdigest() != manifest.replan_sha256:
        raise ValueError("replan hash mismatch")
    plans = [PlanVersion.model_validate_json(line) for line in plan_bytes.splitlines()]
    replans = [ReplanAudit.model_validate_json(line) for line in replan_bytes.splitlines()]
    if len(plans) != manifest.plan_count or len(replans) != manifest.replan_count:
        raise ValueError("plan timeline count mismatch")
    for version, plan in enumerate(plans, start=1):
        if plan.version != version:
            raise ValueError("non-contiguous plan version")
    by_id = {plan.plan_id: plan for plan in plans}
    replan_ids = set()
    for sequence, audit in enumerate(replans, start=1):
        if audit.sequence != sequence:
            raise ValueError("non-contiguous replan sequence")
        if audit.replan_id in replan_ids:
            raise ValueError("duplicate replan id")
        replan_ids.add(audit.replan_id)
        plan = by_id.get(audit.plan_id)
        if plan is None or plan.replan_id != audit.replan_id:
            raise ValueError("replan references an unrelated plan")
        if plan.created_at != audit.detected_at:
            raise ValueError("replan plan tick mismatch")
        if tuple(plan.actions) != audit.planned_actions:
            raise ValueError("replan planned actions mismatch")
    return PlanReplay(plans=tuple(plans), replans=tuple(replans))
