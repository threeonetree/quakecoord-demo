"""One bounded scenario execution with separate simulator, tool and decision traces."""

import gzip
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Protocol

from quakecoord.coordination.blackboard import (
    replay_blackboard,
    validate_blackboard_links,
    write_blackboard_timeline,
)
from quakecoord.coordination.negotiation import (
    replay_negotiations,
    write_negotiation_timeline,
)
from quakecoord.coordination.replanner import replay_plans, write_plan_timeline
from quakecoord.coordination.replay import replay_communication, write_communication_timeline
from quakecoord.evaluation.dynamic import ground_truth_record
from quakecoord.evaluation.metrics import usage_totals
from quakecoord.reliability.faults import (
    RecoveryOutcome,
    replay_fault_timeline,
    write_fault_timeline,
)
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.scenario import Scenario
from quakecoord.tools.commander import CommanderTools

EXPECTED_INFEASIBLE_TOOL_OUTCOMES = frozenset(
    {"deadline_infeasible", "no_route", "no_transportable_patients", "resource_unavailable"}
)


class Controller(Protocol):
    """Each scenario receives a fresh controller with no cross-scenario state."""

    system_name: str
    model_kind: str

    def decide(self, tools: CommanderTools) -> None:
        """Dispatch a bounded set of structured actions into a per-tick workspace."""
        ...

    def metadata(self) -> dict[str, Any]:
        """Return reproducibility metadata without credentials."""
        ...


def run_scenario(
    scenario: Scenario, controller: Controller, output: Path, decision_interval: int = 1
) -> dict[str, Any]:
    """Run to completion/horizon; contain controller errors, but report engine crashes."""
    if decision_interval < 1:
        raise ValueError("decision_interval must be positive")
    output.mkdir(parents=True, exist_ok=True)
    env = EarthquakeEnv(scenario=scenario)
    errors: list[dict[str, Any]] = []
    tool_count = 0
    tool_errors = 0
    normalizations = 0
    action_rejections = 0
    status = "completed"
    dynamic_ground_truth: list[dict[str, object]] = []
    start = time.perf_counter()
    tool_path = output / "tools.jsonl.gz"
    with gzip.open(tool_path, "wt", encoding="utf-8") as trace:
        try:
            while not env.done:
                gateway = CommanderTools(env.snapshot())
                if env.tick % decision_interval == 0:
                    try:
                        controller.decide(gateway)
                    except Exception as error:
                        errors.append(
                            {
                                "tick": env.tick,
                                "code": "controller_error",
                                "exception_type": type(error).__name__,
                            }
                        )
                for record in gateway.records:
                    trace.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
                tool_count += len(gateway.records)
                tool_errors += sum(not record["result"].get("ok") for record in gateway.records)
                normalizations += sum(
                    len(record["result"].get("normalizations", [])) for record in gateway.records
                )
                result = env.step(gateway.actions())
                action_rejections += sum(not r.accepted for r in result.action_results)
                post_event_state = env.snapshot()
                dynamic_ground_truth.extend(
                    ground_truth_record(post_event_state, event) for event in result.events
                )
        except Exception as error:
            status = "crashed"
            errors.append(
                {
                    "tick": env.tick,
                    "code": "simulation_error",
                    "exception_type": type(error).__name__,
                }
            )
    errors.extend(getattr(controller, "errors", []))
    role_tool_records = getattr(controller, "role_tool_records", [])
    message_trace = getattr(controller, "message_trace", [])
    decision_audits = getattr(controller, "decision_audits", [])
    negotiation_audits = getattr(controller, "negotiation_audits", [])
    plan_versions = getattr(controller, "plan_versions", [])
    replan_audits = getattr(controller, "replan_audits", [])
    blackboard_entries = getattr(controller, "blackboard_trace", [])
    blackboard_reads = getattr(controller, "blackboard_reads", [])
    fault_audits = getattr(controller, "fault_audits", [])
    role_tool_infeasible = sum(
        not record["result"].get("ok")
        and record["result"].get("code") in EXPECTED_INFEASIBLE_TOOL_OUTCOMES
        for record in role_tool_records
    )
    role_tool_errors = sum(
        not record["result"].get("ok")
        and record["result"].get("code") not in EXPECTED_INFEASIBLE_TOOL_OUTCOMES
        for record in role_tool_records
    )
    tool_count += len(role_tool_records)
    tool_errors += role_tool_errors
    if status != "crashed" and (errors or tool_errors or action_rejections):
        status = "degraded"
    metrics = env.metrics.model_dump(mode="json")
    controller_metadata = controller.metadata()
    model = getattr(controller, "model", None)
    receipts = getattr(model, "receipts", [])
    model_metadata = model.metadata() if model is not None else {}
    model_configuration = {
        key: value for key, value in model_metadata.items() if key not in {"model_kind", "protocol"}
    }
    model_configuration_sha256 = (
        hashlib.sha256(
            json.dumps(model_configuration, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if model_configuration.get("provider") and model_configuration.get("model")
        else None
    )
    provider_models = sorted(
        {
            receipt.provider_model
            for receipt in receipts
            if receipt.status == "success" and receipt.provider_model
        }
    )
    detected_ticks = {audit.detected_at for audit in replan_audits}
    detected_events = [item for item in dynamic_ground_truth if int(item["tick"]) in detected_ticks]
    expected_pairs = {
        (int(item["tick"]), task_id)
        for item in dynamic_ground_truth
        for task_id in item["expected_affected_task_ids"]
    }
    identified_pairs = {
        (audit.detected_at, task_id)
        for audit in replan_audits
        for task_id in audit.affected_task_ids
    }
    detection_delays = [
        min(
            audit.detected_at - int(item["tick"])
            for audit in replan_audits
            if audit.detected_at >= int(item["tick"])
        )
        for item in dynamic_ground_truth
        if any(audit.detected_at >= int(item["tick"]) for audit in replan_audits)
    ]
    final_state = env.snapshot()
    active_owners = [
        resource_id
        for task in final_state.tasks.values()
        if task.active
        for resource_id in task.resource_ids
    ]
    duplicate_after_replan = len(active_owners) - len(set(active_owners))
    pending_replans = getattr(controller, "pending_replan_tasks", set())
    untreated_people = sum(
        incident.trapped_people + incident.injured_people + incident.in_transit
        for incident in final_state.incidents.values()
    )
    fatalities = sum(incident.fatalities for incident in final_state.incidents.values())
    dynamic_recovery_success = bool(dynamic_ground_truth) and (
        len(detected_events) == len(dynamic_ground_truth)
        and not pending_replans
        and untreated_people == 0
        and fatalities == 0
        and status != "crashed"
        and action_rejections == 0
    )
    replanning_success = bool(dynamic_ground_truth) and (
        len(detected_events) == len(dynamic_ground_truth)
        and not pending_replans
        and status != "crashed"
        and action_rejections == 0
        and duplicate_after_replan == 0
    )
    recovered_faults = sum(audit.outcome == RecoveryOutcome.RECOVERED for audit in fault_audits)
    safe_degradations = sum(
        audit.outcome == RecoveryOutcome.SAFE_DEGRADED for audit in fault_audits
    )
    unrecovered_faults = len(fault_audits) - recovered_faults - safe_degradations
    row: dict[str, Any] = {
        "scenario_id": scenario.id,
        "scenario_sha256": hashlib.sha256(scenario.model_dump_json().encode()).hexdigest(),
        "seed": scenario.seed,
        "difficulty": scenario.difficulty,
        "system": controller.system_name,
        "model_kind": controller.model_kind,
        "agent_count": controller_metadata.get("agent_count", 1),
        "agent_profile": controller_metadata.get("agent_profile", "single"),
        "observation_mode": controller_metadata.get("observation_mode", "full"),
        "structured_communication_enabled": controller_metadata.get(
            "structured_communication_enabled", False
        ),
        "inter_agent_messages": controller_metadata.get("inter_agent_messages", 0),
        "model_provider": model_metadata.get("provider"),
        "requested_model": model_metadata.get("model"),
        "provider_model": provider_models[0] if len(provider_models) == 1 else None,
        "provider_models": provider_models,
        "model_configuration_sha256": model_configuration_sha256,
        "status": status,
        "decision_interval": decision_interval,
        "wall_time_seconds": time.perf_counter() - start,
        **metrics,
        "tool_calls": tool_count,
        "tool_errors": tool_errors,
        "infeasible_tool_outcomes": role_tool_infeasible,
        "tool_argument_normalizations": normalizations,
        "stopped_reason": getattr(controller, "stopped_reason", None),
        "controller_errors": len(errors),
        "model_decisions": getattr(controller, "model_decisions", None),
        "skipped_unchanged_decisions": getattr(controller, "skipped_unchanged_decisions", None),
        "skipped_safe_progress_decisions": getattr(
            controller, "skipped_safe_progress_decisions", None
        ),
        "automatic_priority_replans": getattr(controller, "automatic_priority_replans", None),
        "communication_messages": len(message_trace),
        "coordination_strategy": (
            controller.strategy.value if hasattr(controller, "strategy") else None
        ),
        "blackboard_entries": len(blackboard_entries),
        "blackboard_reads": len(blackboard_reads),
        "blackboard_categories": sorted(
            {entry.content.category.value for entry in blackboard_entries}
        ),
        "important_decisions": len(decision_audits),
        "negotiation_rounds": len(negotiation_audits),
        "conflicts_detected": sum(audit.result.conflict_detected for audit in negotiation_audits),
        "valid_conflict_resolutions": len(negotiation_audits),
        "duplicate_resource_allocations": sum(
            audit.result.duplicate_allocation_count for audit in negotiation_audits
        ),
        "non_fcfs_allocations": sum(
            allocation.bid_id in {bid.id for bid in audit.bids if bid.submitted_order > 1}
            for audit in negotiation_audits
            for allocation in audit.result.allocations
        ),
        "role_tool_calls": len(role_tool_records),
        "dynamic_events": len(dynamic_ground_truth),
        "dynamic_events_detected": len(detected_events),
        "dynamic_events_replanned": len(detected_events),
        "max_detection_delay": max(detection_delays) if detection_delays else None,
        "expected_affected_tasks": len(expected_pairs),
        "identified_affected_tasks": len(expected_pairs & identified_pairs),
        "automatic_replans": len(replan_audits),
        "plan_versions": len(plan_versions),
        "max_plan_version": max((plan.version for plan in plan_versions), default=0),
        "pending_replan_tasks": len(pending_replans),
        "dynamic_recovery_success": dynamic_recovery_success,
        "replanning_success": replanning_success,
        "post_replan_duplicate_allocations": duplicate_after_replan,
        "injected_faults": len(fault_audits),
        "fault_types": sorted({audit.type.value for audit in fault_audits}),
        "recovered_faults": recovered_faults,
        "safe_degradations": safe_degradations,
        "unrecovered_faults": unrecovered_faults,
        "reliability_recovery_rate": (
            (recovered_faults + safe_degradations) / len(fault_audits) if fault_audits else None
        ),
        "resilience_success": (
            bool(fault_audits) and status != "crashed" and unrecovered_faults == 0
        ),
        "model_budget_exhausted": any("budget_exhausted" in error["code"] for error in errors),
        "execution_rejections": action_rejections,
        "untreated_people": untreated_people,
        **usage_totals(receipts, controller.model_kind),
    }
    env.export_run(output)
    (output / "dynamic_ground_truth.json").write_text(
        json.dumps(dynamic_ground_truth, indent=2) + "\n", encoding="utf-8"
    )
    (output / "result.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    (output / "controller.json").write_text(
        json.dumps(
            {
                "metadata": controller_metadata,
                "errors": errors,
                "receipts": [r.model_dump(mode="json") for r in receipts],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with gzip.open(output / "decisions.jsonl.gz", "wt", encoding="utf-8") as trace:
        for decision in getattr(controller, "decisions", []):
            trace.write(json.dumps(decision, sort_keys=True, ensure_ascii=False) + "\n")
    if role_tool_records:
        with gzip.open(output / "role_tools.jsonl.gz", "wt", encoding="utf-8") as trace:
            for record in role_tool_records:
                trace.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
    write_communication_timeline(output, message_trace, decision_audits)
    communication = replay_communication(output)
    write_blackboard_timeline(output, blackboard_entries, blackboard_reads)
    blackboard = replay_blackboard(output)
    validate_blackboard_links(blackboard, communication.messages)
    write_negotiation_timeline(output, negotiation_audits)
    replay_negotiations(output)
    write_plan_timeline(output, plan_versions, replan_audits)
    replay_plans(output)
    write_fault_timeline(output, fault_audits)
    replay_fault_timeline(output)
    row["communication_replay_valid"] = True
    row["blackboard_replay_valid"] = True
    row["negotiation_replay_valid"] = True
    row["plan_replay_valid"] = True
    row["fault_replay_valid"] = True
    (output / "result.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    return row
