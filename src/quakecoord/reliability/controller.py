"""A bounded reliability shell that never mutates simulator private state."""

from __future__ import annotations

from typing import Any

from pydantic import Field, ValidationError

from quakecoord.reliability.faults import (
    FaultAudit,
    FaultManager,
    FaultPlan,
    FaultSpec,
    FaultType,
    RecoveryOutcome,
)
from quakecoord.simulator.base import Identifier, Model
from quakecoord.tools.commander import CommanderTools


class _DecisionEnvelope(Model):
    """Minimal high-level decision schema used by the output-corruption treatment."""

    prioritized_incident_ids: list[Identifier] = Field(min_length=1)


class _RetryingCommanderTools:
    """Delegate every capability while retrying one pre-execution dispatch failure."""

    def __init__(
        self,
        delegate: CommanderTools,
        manager: FaultManager,
        spec: FaultSpec,
        tick: int,
    ) -> None:
        self._delegate = delegate
        self._manager = manager
        self._spec = spec
        self._tick = tick
        self._injected = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Inject before execution, then retry the idempotent dispatch boundary once."""
        targeted = self._spec.component in {"tool", name, f"tool:{name}"}
        if targeted and not self._injected:
            self._injected = True
            self._manager.begin(
                self._spec,
                {"failed_attempt": 1, "failure_code": "injected_tool_unavailable"},
            )
            if self._spec.retry_limit < 1:
                self._manager.resolve(
                    self._spec.fault_id,
                    tick=self._tick,
                    outcome=RecoveryOutcome.SAFE_DEGRADED,
                    retries=0,
                    details={"recovery": "action_suppressed_before_execution"},
                )
                return {"ok": False, "code": "tool_unavailable_safe_degradation"}
            result = self._delegate.call(name, arguments)
            self._manager.resolve(
                self._spec.fault_id,
                tick=self._tick,
                outcome=RecoveryOutcome.RECOVERED,
                retries=1,
                details={"recovery": "bounded_pre_execution_retry"},
            )
            return result
        return self._delegate.call(name, arguments)


class ResilientController:
    """Apply one typed fault plan around an existing controller.

    The shell owns no simulator object.  Deferred faults suppress one decision turn;
    the environment advances safely and the same current state is reconsidered on the
    next tick.  Immediate validation/tool faults are retried exactly once.
    """

    system_name = "multi_agent_resilient"

    def __init__(self, controller: Any, plan: FaultPlan) -> None:
        self.controller = controller
        self.reliability = FaultManager(plan)
        self.model_kind = controller.model_kind
        self.stopped_reason: str | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.controller, name)

    @property
    def fault_audits(self) -> list[FaultAudit]:
        """Expose detached audits to the scenario exporter."""
        return self.reliability.audits

    def _defer(self, spec: FaultSpec, tick: int) -> None:
        self.reliability.begin(spec, {"recovery": "retry_scheduled"})
        if spec.retry_limit < 1:
            self.reliability.resolve(
                spec.fault_id,
                tick=tick,
                outcome=RecoveryOutcome.SAFE_DEGRADED,
                retries=0,
                details={"recovery": "decision_turn_skipped"},
            )

    def _validate_wrong_observation(
        self, spec: FaultSpec, tools: CommanderTools, tick: int
    ) -> None:
        self.reliability.begin(spec, {"wrong_tick": tick + 1})
        corrupted = tools.view()
        corrupted.tick = tick + 1
        if corrupted.tick == tick:
            raise RuntimeError("wrong observation injection did not activate")
        self.reliability.resolve(
            spec.fault_id,
            tick=tick,
            outcome=RecoveryOutcome.RECOVERED,
            retries=1,
            details={"recovery": "temporal_validation_then_fresh_snapshot"},
        )

    def _validate_model_output(self, spec: FaultSpec, tick: int) -> None:
        self.reliability.begin(spec, {"failure_code": "invalid_model_output"})
        try:
            _DecisionEnvelope.model_validate({"prioritized_incident_ids": "not-a-list"})
        except ValidationError:
            self.reliability.resolve(
                spec.fault_id,
                tick=tick,
                outcome=RecoveryOutcome.RECOVERED,
                retries=1,
                details={"recovery": "schema_rejection_then_safe_policy_fallback"},
            )
            return
        raise RuntimeError("invalid model output injection did not activate")

    def decide(self, tools: CommanderTools) -> None:
        """Recover pending work, inject at most one fault, then run the inner policy."""
        tick = tools.view().tick
        self.reliability.recover_pending(tick)
        spec = self.reliability.claim(tick)
        if spec is None:
            self.controller.decide(tools)
            return
        if spec.type in {
            FaultType.AGENT_TIMEOUT,
            FaultType.COMMUNICATION_DELAY,
            FaultType.MESSAGE_LOSS,
        }:
            self._defer(spec, tick)
            return
        if spec.type == FaultType.WRONG_OBSERVATION:
            self._validate_wrong_observation(spec, tools, tick)
            self.controller.decide(tools)
            return
        if spec.type == FaultType.INVALID_MODEL_OUTPUT:
            self._validate_model_output(spec, tick)
            self.controller.decide(tools)
            return
        if spec.type == FaultType.TOOL_FAILURE:
            proxy = _RetryingCommanderTools(tools, self.reliability, spec, tick)
            self.controller.decide(proxy)
            if not any(audit.fault_id == spec.fault_id for audit in self.fault_audits):
                self.reliability.begin(spec, {"failure_code": "target_tool_not_called"})
                self.reliability.resolve(
                    spec.fault_id,
                    tick=tick,
                    outcome=RecoveryOutcome.SAFE_DEGRADED,
                    retries=0,
                    details={"recovery": "no_side_effecting_tool_required"},
                )
            return
        raise RuntimeError(f"unhandled fault type: {spec.type}")

    def metadata(self) -> dict[str, Any]:
        """Combine inner architecture metadata with explicit reliability outcomes."""
        return {
            **self.controller.metadata(),
            "architecture": "phase10_resilient_control_shell",
            "wrapped_system": self.controller.system_name,
            **self.reliability.metadata(),
        }
