"""Typed, reproducible fault plans and tamper-evident recovery timelines."""

from __future__ import annotations

import gzip
import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import Field, JsonValue, model_validator

from quakecoord.simulator.base import Count, Model, PositiveCount


class FaultType(StrEnum):
    """The six Phase 10 robustness treatments."""

    AGENT_TIMEOUT = "AGENT_TIMEOUT"
    INVALID_MODEL_OUTPUT = "INVALID_MODEL_OUTPUT"
    COMMUNICATION_DELAY = "COMMUNICATION_DELAY"
    MESSAGE_LOSS = "MESSAGE_LOSS"
    WRONG_OBSERVATION = "WRONG_OBSERVATION"
    TOOL_FAILURE = "TOOL_FAILURE"


class RecoveryOutcome(StrEnum):
    """Observable disposition of one injected fault."""

    PENDING = "PENDING"
    RECOVERED = "RECOVERED"
    SAFE_DEGRADED = "SAFE_DEGRADED"
    UNRECOVERED = "UNRECOVERED"


class FaultSpec(Model):
    """One deterministic, bounded injection point."""

    fault_id: str = Field(pattern=r"^F[0-9]{6,}$")
    type: FaultType
    trigger_tick: Count
    component: str = Field(min_length=1, max_length=80)
    retry_limit: Count = 1


class FaultPlan(Model):
    """A frozen plan; no random faults are hidden inside a benchmark run."""

    plan_id: str = Field(pattern=r"^FP-[A-Za-z0-9][A-Za-z0-9-]*$")
    faults: tuple[FaultSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_faults(self) -> FaultPlan:
        ids = [fault.fault_id for fault in self.faults]
        if len(ids) != len(set(ids)):
            raise ValueError("fault ids must be unique")
        return self


class FaultAudit(Model):
    """Replayable evidence for an injected fault and its disposition."""

    sequence: PositiveCount
    fault_id: str = Field(pattern=r"^F[0-9]{6,}$")
    type: FaultType
    injected_at: Count
    recovered_at: Count | None = None
    component: str
    outcome: RecoveryOutcome
    retries: Count = 0
    details: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_recovery_time(self) -> FaultAudit:
        if self.recovered_at is not None and self.recovered_at < self.injected_at:
            raise ValueError("recovery cannot precede injection")
        if self.outcome == RecoveryOutcome.PENDING and self.recovered_at is not None:
            raise ValueError("pending fault cannot have a recovery tick")
        if self.outcome != RecoveryOutcome.PENDING and self.recovered_at is None:
            raise ValueError("resolved fault requires a recovery tick")
        return self


class FaultManager:
    """Claim planned faults once and maintain their immutable-sequence audits."""

    def __init__(self, plan: FaultPlan) -> None:
        self.plan = plan.model_copy(deep=True)
        self._claimed: set[str] = set()
        self._audits: list[FaultAudit] = []

    @property
    def audits(self) -> list[FaultAudit]:
        """Return detached recovery evidence."""
        return [audit.model_copy(deep=True) for audit in self._audits]

    def claim(self, tick: int) -> FaultSpec | None:
        """Claim the first unconsumed fault scheduled for this exact tick."""
        for spec in self.plan.faults:
            if spec.trigger_tick == tick and spec.fault_id not in self._claimed:
                self._claimed.add(spec.fault_id)
                return spec.model_copy(deep=True)
        return None

    def begin(self, spec: FaultSpec, details: dict[str, JsonValue] | None = None) -> None:
        """Record injection before any retry or fallback executes."""
        if any(audit.fault_id == spec.fault_id for audit in self._audits):
            raise ValueError("fault already audited")
        self._audits.append(
            FaultAudit(
                sequence=len(self._audits) + 1,
                fault_id=spec.fault_id,
                type=spec.type,
                injected_at=spec.trigger_tick,
                component=spec.component,
                outcome=RecoveryOutcome.PENDING,
                details=details or {},
            )
        )

    def resolve(
        self,
        fault_id: str,
        *,
        tick: int,
        outcome: RecoveryOutcome,
        retries: int,
        details: dict[str, JsonValue] | None = None,
    ) -> None:
        """Resolve one pending audit without changing its sequence or identity."""
        if outcome == RecoveryOutcome.PENDING:
            raise ValueError("resolve requires a terminal outcome")
        for index, audit in enumerate(self._audits):
            if audit.fault_id != fault_id:
                continue
            if audit.outcome != RecoveryOutcome.PENDING:
                raise ValueError("fault already resolved")
            merged = {**audit.details, **(details or {})}
            self._audits[index] = audit.model_copy(
                update={
                    "recovered_at": tick,
                    "outcome": outcome,
                    "retries": retries,
                    "details": merged,
                }
            )
            return
        raise ValueError("unknown fault audit")

    def recover_pending(self, tick: int) -> None:
        """Complete deferred one-tick retries before the next decision turn."""
        for audit in self.audits:
            if audit.outcome == RecoveryOutcome.PENDING and tick > audit.injected_at:
                self.resolve(
                    audit.fault_id,
                    tick=tick,
                    outcome=RecoveryOutcome.RECOVERED,
                    retries=1,
                    details={"recovery": "next_tick_retry"},
                )

    def metadata(self) -> dict[str, Any]:
        """Summarize outcomes without hiding pending/unrecovered faults."""
        audits = self.audits
        handled = sum(
            audit.outcome in {RecoveryOutcome.RECOVERED, RecoveryOutcome.SAFE_DEGRADED}
            for audit in audits
        )
        return {
            "fault_plan": self.plan.model_dump(mode="json"),
            "injected_faults": len(audits),
            "recovered_faults": sum(audit.outcome == RecoveryOutcome.RECOVERED for audit in audits),
            "safe_degradations": sum(
                audit.outcome == RecoveryOutcome.SAFE_DEGRADED for audit in audits
            ),
            "unrecovered_faults": len(audits) - handled,
            "reliability_recovery_rate": handled / len(audits) if audits else None,
        }


def _canonical_fault_lines(audits: list[FaultAudit]) -> bytes:
    return b"".join(
        (
            json.dumps(
                audit.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode()
        for audit in audits
    )


def write_fault_timeline(output: Path, audits: list[FaultAudit]) -> None:
    """Write canonical gzip JSONL plus a checksum manifest."""
    canonical = _canonical_fault_lines(audits)
    with gzip.GzipFile(filename=output / "faults.jsonl.gz", mode="wb", mtime=0) as file:
        file.write(canonical)
    manifest = {
        "schema_version": "1.0",
        "count": len(audits),
        "sha256": hashlib.sha256(canonical).hexdigest(),
    }
    (output / "faults.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def replay_fault_timeline(output: Path) -> list[FaultAudit]:
    """Validate checksum, schema, order and uniqueness of a saved fault trace."""
    manifest = json.loads((output / "faults.manifest.json").read_text(encoding="utf-8"))
    with gzip.open(output / "faults.jsonl.gz", "rb") as file:
        canonical = file.read()
    if hashlib.sha256(canonical).hexdigest() != manifest.get("sha256"):
        raise ValueError("fault timeline hash mismatch")
    audits = [
        FaultAudit.model_validate(json.loads(line))
        for line in canonical.decode().splitlines()
        if line
    ]
    if manifest.get("count") != len(audits):
        raise ValueError("fault timeline count mismatch")
    if [audit.sequence for audit in audits] != list(range(1, len(audits) + 1)):
        raise ValueError("fault timeline sequence mismatch")
    if len({audit.fault_id for audit in audits}) != len(audits):
        raise ValueError("duplicate fault audit")
    return audits
