"""Run outcomes and aggregate evaluation without dropping failed/missing runs."""

from typing import Any

from quakecoord.agents.model import RequestReceipt
from quakecoord.evaluation.phase8 import summarize_phase8


def usage_totals(receipts: list[RequestReceipt], model_kind: str) -> dict[str, Any]:
    """Report provider counters only; a partially missing usage total stays unknown."""
    result: dict[str, Any] = {
        "model_calls": len(receipts),
        "successful_model_responses": sum(r.status == "success" for r in receipts),
        "token_cost_usd": None,
    }
    for field in ("input_tokens", "output_tokens", "cached_tokens"):
        known = [getattr(r, field) for r in receipts if getattr(r, field) is not None]
        result["reported_" + field] = sum(known)
        result[field] = (
            sum(known)
            if receipts and len(known) == len(receipts)
            else 0
            if model_kind == "none"
            else None
        )
    result["usage_complete"] = bool(receipts) and all(
        r.input_tokens is not None and r.output_tokens is not None for r in receipts
    )
    if model_kind not in ("live_llm", "none"):
        for field in ("input_tokens", "output_tokens", "cached_tokens"):
            result[field] = None
            result["reported_" + field] = None
        result["usage_complete"] = False
    result["total_tokens"] = (
        result["input_tokens"] + result["output_tokens"]
        if result["input_tokens"] is not None and result["output_tokens"] is not None
        else None
    )
    return result


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Stratify by system/difficulty, explicitly retaining missing and crashed counts."""
    groups = []
    metric_names = (
        "rescue_rate",
        "casualty_rate",
        "average_response_time",
        "resource_utilization",
        "total_completion_time",
        "tool_calls",
        "total_tokens",
        "communication_messages",
        "conflicts_detected",
        "automatic_replans",
        "dynamic_recovery_success",
        "fatalities",
        "untreated_people",
    )
    for system in sorted({r["system"] for r in rows}):
        for difficulty in ["all", "easy", "medium", "hard", "extreme"]:
            selected = [
                r
                for r in rows
                if r["system"] == system and (difficulty == "all" or r["difficulty"] == difficulty)
            ]
            if not selected:
                continue
            ran = [r for r in selected if r["status"] != "not_run"]
            completed = [r for r in ran if r["status"] in ("completed", "degraded")]
            group: dict[str, Any] = {
                "system": system,
                "difficulty": difficulty,
                "requested": len(selected),
                "attempted": len(ran),
                "completed": len(completed),
                "normal_completed": sum(r["status"] == "completed" for r in ran),
                "not_run": len(selected) - len(ran),
                "crashed": sum(r["status"] == "crashed" for r in ran),
                "degraded": sum(r["status"] == "degraded" for r in ran),
                "non_crash_rate": len(completed) / len(ran) if ran else None,
                "failure_rate": (
                    sum(r["status"] != "completed" for r in selected) / len(selected)
                    if selected
                    else None
                ),
                "conflict_case_rate": (
                    sum(r.get("conflicts_detected", 0) > 0 for r in ran) / len(ran) if ran else None
                ),
            }
            dynamic = [r for r in ran if r.get("dynamic_events", 0) > 0]
            group["replanning_success_rate"] = (
                sum(
                    r.get("replanning_success", r.get("dynamic_recovery_success")) is True
                    for r in dynamic
                )
                / len(dynamic)
                if dynamic
                else None
            )
            for metric in metric_names:
                values = [r[metric] for r in completed if r.get(metric) is not None]
                group["mean_" + metric] = sum(values) / len(values) if values else None
                group["n_" + metric] = len(values)
            groups.append(group)
    live = [r for r in rows if r["system"] == "single_llm"]
    rules = [r for r in rows if r["system"] == "rule_based"]
    live_ok = [
        r
        for r in live
        if r["status"] in ("completed", "degraded")
        and r.get("successful_model_responses", 0) > 0
        and r["model_kind"] == "live_llm"
        and not r.get("model_budget_exhausted", False)
        and r.get("controller_errors", 0) == 0
    ]
    rules_ok = [r for r in rules if r["status"] in ("completed", "degraded")]
    accepted = (
        len(rules) >= 20
        and len(live) >= 20
        and len(rules_ok) / len(rules) >= 0.95
        and len(live_ok) / len(live) >= 0.95
    )
    connected = {
        row["scenario_id"]: row for row in rows if row["system"] == "multi_agent_centralized"
    }
    isolated = {
        row["scenario_id"]: row for row in rows if row["system"] == "multi_agent_no_communication"
    }
    dependency_ids = sorted(set(connected) & set(isolated))
    phase3_accepted = len(dependency_ids) >= 3 and all(
        connected[scenario_id]["status"] == "completed"
        and connected[scenario_id].get("tool_errors", 0) == 0
        and connected[scenario_id].get("controller_errors", 0) == 0
        and connected[scenario_id].get("communication_messages", 0) > 0
        and isolated[scenario_id].get("communication_messages", 0) == 0
        and connected[scenario_id].get("treated_people", 0)
        > isolated[scenario_id].get("treated_people", 0)
        and connected[scenario_id].get("casualty_rate", 1)
        < isolated[scenario_id].get("casualty_rate", 1)
        for scenario_id in dependency_ids
    )
    phase4_accepted = len(connected) >= 3 and all(
        row["status"] == "completed"
        and row.get("communication_messages", 0) > 0
        and row.get("important_decisions", 0) > 0
        and row.get("communication_replay_valid") is True
        for row in connected.values()
    )
    conflict_cases = [
        row for row in connected.values() if row["scenario_id"].startswith("conflict-")
    ]
    detected_cases = [row for row in conflict_cases if row.get("conflicts_detected", 0) > 0]
    valid_conflict_cases = [
        row
        for row in conflict_cases
        if row["status"] == "completed"
        and row.get("conflicts_detected", 0) > 0
        and row.get("valid_conflict_resolutions", 0) >= row.get("conflicts_detected", 0)
        and row.get("duplicate_resource_allocations", 0) == 0
        and row.get("negotiation_replay_valid") is True
    ]
    conflict_count = len(conflict_cases)
    detection_rate = len(detected_cases) / conflict_count if conflict_count else None
    resolution_rate = len(valid_conflict_cases) / conflict_count if conflict_count else None
    duplicate_allocations = sum(
        row.get("duplicate_resource_allocations", 0) for row in conflict_cases
    )
    non_fcfs_cases = sum(row.get("non_fcfs_allocations", 0) > 0 for row in conflict_cases)
    phase5_accepted = (
        conflict_count >= 20
        and detection_rate == 1.0
        and resolution_rate is not None
        and resolution_rate >= 0.95
        and duplicate_allocations == 0
        and non_fcfs_cases >= 20
    )
    dynamic_cases = [row for row in connected.values() if row["scenario_id"].startswith("dynamic-")]
    dynamic_event_count = sum(row.get("dynamic_events", 0) for row in dynamic_cases)
    dynamic_detected_count = sum(row.get("dynamic_events_detected", 0) for row in dynamic_cases)
    phase6_detection_rate = (
        dynamic_detected_count / dynamic_event_count if dynamic_event_count else None
    )
    expected_affected = sum(row.get("expected_affected_tasks", 0) for row in dynamic_cases)
    identified_affected = sum(row.get("identified_affected_tasks", 0) for row in dynamic_cases)
    phase6_identification_rate = (
        identified_affected / expected_affected if expected_affected else None
    )
    replanned_events = sum(row.get("dynamic_events_replanned", 0) for row in dynamic_cases)
    phase6_trigger_rate = replanned_events / dynamic_event_count if dynamic_event_count else None
    recovered = sum(row.get("dynamic_recovery_success") is True for row in dynamic_cases)
    phase6_recovery_rate = recovered / len(dynamic_cases) if dynamic_cases else None
    dynamic_duplicates = sum(
        row.get("post_replan_duplicate_allocations", 0) for row in dynamic_cases
    )
    compound_cases = [
        row for row in dynamic_cases if row["scenario_id"].startswith("dynamic-compound-")
    ]
    category_counts = {
        category: sum(
            row["scenario_id"].startswith(f"dynamic-{category}-") for row in dynamic_cases
        )
        for category in ("road", "hospital", "resource", "aftershock", "compound")
    }
    phase6_accepted = (
        len(dynamic_cases) >= 30
        and category_counts["road"] >= 10
        and all(category_counts[key] >= 5 for key in category_counts if key != "road")
        and phase6_detection_rate == 1.0
        and all(
            row.get("max_detection_delay") is not None and row["max_detection_delay"] <= 1
            for row in dynamic_cases
        )
        and phase6_identification_rate is not None
        and phase6_identification_rate >= 0.95
        and phase6_trigger_rate is not None
        and phase6_trigger_rate >= 0.95
        and phase6_recovery_rate is not None
        and phase6_recovery_rate >= 0.80
        and dynamic_duplicates == 0
        and all(row.get("plan_replay_valid") is True for row in dynamic_cases)
        and len(compound_cases) >= 5
        and all(row.get("max_plan_version", 0) >= 3 for row in compound_cases)
    )
    blackboard_rows = {
        row["scenario_id"]: row for row in rows if row["system"] == "multi_agent_blackboard"
    }
    phase7_ids = sorted(set(connected) & set(blackboard_rows))
    required_blackboard_categories = {
        "ACTIVE_INCIDENTS",
        "RESOURCE_REQUESTS",
        "ACCEPTED_PLANS",
        "CURRENT_ASSIGNMENTS",
        "ALERTS",
        "PENDING_CONFLICTS",
    }
    observed_blackboard_categories = {
        category
        for row in blackboard_rows.values()
        for category in row.get("blackboard_categories", [])
    }
    equivalent_outcome_pairs = sum(
        connected[scenario_id].get("treated_people")
        == blackboard_rows[scenario_id].get("treated_people")
        and connected[scenario_id].get("fatalities")
        == blackboard_rows[scenario_id].get("fatalities")
        and connected[scenario_id].get("untreated_people")
        == blackboard_rows[scenario_id].get("untreated_people")
        for scenario_id in phase7_ids
    )
    phase7_accepted = (
        len(phase7_ids) >= 6
        and observed_blackboard_categories == required_blackboard_categories
        and equivalent_outcome_pairs == len(phase7_ids)
        and all(
            connected[scenario_id]["scenario_sha256"]
            == blackboard_rows[scenario_id]["scenario_sha256"]
            and connected[scenario_id]["status"] == "completed"
            and blackboard_rows[scenario_id]["status"] == "completed"
            and connected[scenario_id].get("blackboard_entries", 0) == 0
            and blackboard_rows[scenario_id].get("blackboard_entries", 0) > 0
            and blackboard_rows[scenario_id].get("blackboard_reads", 0) > 0
            and blackboard_rows[scenario_id].get("blackboard_replay_valid") is True
            and blackboard_rows[scenario_id].get("communication_replay_valid") is True
            and blackboard_rows[scenario_id].get("controller_errors", 0) == 0
            and blackboard_rows[scenario_id].get("tool_errors", 0) == 0
            for scenario_id in phase7_ids
        )
    )
    result = {
        "groups": groups,
        "phase2_accepted": accepted,
        "phase3_dependency_accepted": phase3_accepted,
        "phase3_connected_runs": len(connected),
        "phase3_ablation_pairs": len(dependency_ids),
        "phase4_communication_accepted": phase4_accepted,
        "phase4_replayable_runs": sum(
            row.get("communication_replay_valid") is True for row in connected.values()
        ),
        "phase5_negotiation_accepted": phase5_accepted,
        "phase5_conflict_cases": conflict_count,
        "phase5_conflict_detection_rate": detection_rate,
        "phase5_valid_resolution_rate": resolution_rate,
        "phase5_duplicate_resource_allocations": duplicate_allocations,
        "phase5_non_fcfs_cases": non_fcfs_cases,
        "phase6_replanning_accepted": phase6_accepted,
        "phase6_dynamic_cases": len(dynamic_cases),
        "phase6_category_counts": category_counts,
        "phase6_dynamic_events": dynamic_event_count,
        "phase6_change_detection_rate": phase6_detection_rate,
        "phase6_affected_task_identification_rate": phase6_identification_rate,
        "phase6_automatic_replan_rate": phase6_trigger_rate,
        "phase6_feasible_recovery_rate": phase6_recovery_rate,
        "phase6_duplicate_allocations_after_replan": dynamic_duplicates,
        "phase6_plan_v3_cases": sum(row.get("max_plan_version", 0) >= 3 for row in compound_cases),
        "phase7_coordination_accepted": phase7_accepted,
        "phase7_strategy_pairs": len(phase7_ids),
        "phase7_blackboard_replayable_runs": sum(
            row.get("blackboard_replay_valid") is True and row.get("blackboard_entries", 0) > 0
            for row in blackboard_rows.values()
        ),
        "phase7_blackboard_categories": sorted(observed_blackboard_categories),
        "phase7_equivalent_outcome_pairs": equivalent_outcome_pairs,
        "phase7_centralized_messages": sum(
            connected[scenario_id].get("communication_messages", 0) for scenario_id in phase7_ids
        ),
        "phase7_blackboard_messages": sum(
            blackboard_rows[scenario_id].get("communication_messages", 0)
            for scenario_id in phase7_ids
        ),
        "phase7_blackboard_entries": sum(
            blackboard_rows[scenario_id].get("blackboard_entries", 0) for scenario_id in phase7_ids
        ),
        "phase7_blackboard_reads": sum(
            blackboard_rows[scenario_id].get("blackboard_reads", 0) for scenario_id in phase7_ids
        ),
        "live_llm_valid_runs": len(live_ok),
        "rule_based_completed_runs": len(rules_ok),
        "requested_runs_complete": all(
            r["status"] in ("completed", "degraded")
            and not r.get("stopped_reason")
            and not r.get("controller_errors", 0)
            for r in rows
        ),
        "notes": [
            "Mock runs never satisfy the live Single-Agent acceptance gate.",
            "Phase 3 acceptance requires at least three paired communication ablations.",
            "Phase 4 acceptance requires at least three structured, decision-linked replays.",
            "Phase 5 acceptance requires 20 conflicts, full detection, at least 95% valid "
            "resolution, zero duplicate allocation, and non-FCFS winners.",
            "Phase 6 acceptance requires 30 categorized dynamic cases, detection within one "
            "tick, at least 95% impact/trigger rates, at least 80% recovery, replayable plan "
            "lineage, and zero post-replan duplicate allocation.",
            "Phase 7 acceptance requires at least six identical-scenario Centralized/Blackboard "
            "pairs, all six public collections, replayable publications, zero controller/tool "
            "errors, and equivalent deterministic outcomes.",
            "Means use completed/degraded runs; failed and not-run counts are shown explicitly.",
            "Low casualty rate at horizon is not proof of completion; inspect untreated people.",
        ],
    }
    result.update(summarize_phase8(rows))
    return result
