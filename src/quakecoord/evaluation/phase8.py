"""Phase 8 system comparison, paired deltas, and machine-readable artifacts."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PHASE8_SYSTEMS = (
    "rule_based",
    "single_llm",
    "multi_agent_basic",
    "multi_agent_centralized",
)
PHASE8_SYSTEM_LABELS = {
    "rule_based": "A_rule_based",
    "single_llm": "B_single_llm",
    "multi_agent_basic": "C_basic_multi_agent",
    "multi_agent_centralized": "D_full_multi_agent",
}
PHASE8_METRICS = (
    "rescue_rate",
    "casualty_rate",
    "average_response_time",
    "resource_utilization",
    "total_completion_time",
    "communication_messages",
    "tool_calls",
    "total_tokens",
)


def _mean(rows: Iterable[dict[str, Any]], field: str) -> float | None:
    values = [row[field] for row in rows if row.get(field) is not None]
    return sum(values) / len(values) if values else None


def _normal_run(row: dict[str, Any]) -> bool:
    return (
        row.get("status") == "completed"
        and not row.get("stopped_reason")
        and row.get("controller_errors", 0) == 0
        and row.get("tool_errors", 0) == 0
        and row.get("execution_rejections", 0) == 0
    )


def _live_valid(row: dict[str, Any]) -> bool:
    return (
        _normal_run(row)
        and row.get("model_kind") == "live_llm"
        and isinstance(row.get("model_provider"), str)
        and isinstance(row.get("requested_model"), str)
        and isinstance(row.get("provider_model"), str)
        and isinstance(row.get("model_configuration_sha256"), str)
        and row.get("successful_model_responses", 0) > 0
        and not row.get("model_budget_exhausted", False)
    )


def summarize_phase8(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate A/B/C/D coverage without treating missing live runs as zero-valued runs."""
    relevant = [row for row in rows if row.get("system") in PHASE8_SYSTEMS]
    scenario_meta: dict[str, tuple[str, str]] = {}
    inconsistent_scenarios: set[str] = set()
    for row in relevant:
        identity = (str(row.get("difficulty")), str(row.get("scenario_sha256")))
        prior = scenario_meta.setdefault(str(row["scenario_id"]), identity)
        if prior != identity:
            inconsistent_scenarios.add(str(row["scenario_id"]))

    difficulty_counts = {
        difficulty: sum(meta[0] == difficulty for meta in scenario_meta.values())
        for difficulty in ("easy", "medium", "hard", "extreme")
    }
    scenario_ids = set(scenario_meta)
    system_stats: dict[str, dict[str, Any]] = {}
    system_rows: dict[str, dict[str, dict[str, Any]]] = {}
    for system in PHASE8_SYSTEMS:
        selected = [row for row in relevant if row["system"] == system]
        by_id = {str(row["scenario_id"]): row for row in selected}
        system_rows[system] = by_id
        attempted = [row for row in selected if row.get("status") != "not_run"]
        completed = [row for row in selected if row.get("status") in ("completed", "degraded")]
        dynamic = [row for row in attempted if row.get("dynamic_events", 0) > 0]
        recovered = [row for row in dynamic if row.get("replanning_success") is True]
        system_stats[system] = {
            "label": PHASE8_SYSTEM_LABELS[system],
            "requested": len(selected),
            "unique_scenarios": len(by_id),
            "attempted": len(attempted),
            "normal_completed": sum(_normal_run(row) for row in selected),
            "completed_or_degraded": len(completed),
            "not_run": sum(row.get("status") == "not_run" for row in selected),
            "degraded": sum(row.get("status") == "degraded" for row in selected),
            "crashed": sum(row.get("status") == "crashed" for row in selected),
            "failure_rate": (
                sum(not _normal_run(row) for row in selected) / len(selected) if selected else None
            ),
            "conflict_case_rate": (
                sum(row.get("conflicts_detected", 0) > 0 for row in attempted) / len(attempted)
                if attempted
                else None
            ),
            "replanning_success_rate": len(recovered) / len(dynamic) if dynamic else None,
            "live_valid_runs": sum(_live_valid(row) for row in selected),
            **{f"mean_{metric}": _mean(completed, metric) for metric in PHASE8_METRICS},
        }

    paired: list[dict[str, Any]] = []
    full = system_rows["multi_agent_centralized"]
    for baseline in ("rule_based", "single_llm", "multi_agent_basic"):
        other = system_rows[baseline]
        common_ids = sorted(set(full) & set(other))
        for difficulty in ("all", "easy", "medium", "hard", "extreme"):
            ids = [
                scenario_id
                for scenario_id in common_ids
                if difficulty == "all" or scenario_meta[scenario_id][0] == difficulty
            ]
            valid_ids = [
                scenario_id
                for scenario_id in ids
                if full[scenario_id].get("status") in ("completed", "degraded")
                and other[scenario_id].get("status") in ("completed", "degraded")
            ]
            record: dict[str, Any] = {
                "target": "multi_agent_centralized",
                "baseline": baseline,
                "difficulty": difficulty,
                "paired_runs": len(valid_ids),
            }
            for metric in PHASE8_METRICS:
                deltas = [
                    full[scenario_id][metric] - other[scenario_id][metric]
                    for scenario_id in valid_ids
                    if full[scenario_id].get(metric) is not None
                    and other[scenario_id].get(metric) is not None
                ]
                record[f"mean_delta_{metric}"] = sum(deltas) / len(deltas) if deltas else None
                record[f"n_delta_{metric}"] = len(deltas)
            paired.append(record)

    manifest_ready = (
        len(scenario_ids) >= 100
        and all(difficulty_counts[difficulty] >= 25 for difficulty in difficulty_counts)
        and not inconsistent_scenarios
    )
    offline_systems = ("rule_based", "multi_agent_basic", "multi_agent_centralized")
    offline_complete = manifest_ready and all(
        set(system_rows[system]) == scenario_ids
        and all(_normal_run(row) for row in system_rows[system].values())
        for system in offline_systems
    )
    live_rows = system_rows["single_llm"]
    live_valid_runs = sum(_live_valid(row) for row in live_rows.values())
    live_model_providers = sorted(
        {row["model_provider"] for row in live_rows.values() if row.get("model_provider")}
    )
    live_requested_models = sorted(
        {row["requested_model"] for row in live_rows.values() if row.get("requested_model")}
    )
    live_provider_models = sorted(
        {row["provider_model"] for row in live_rows.values() if row.get("provider_model")}
    )
    live_configuration_sha256 = sorted(
        {
            row["model_configuration_sha256"]
            for row in live_rows.values()
            if row.get("model_configuration_sha256")
        }
    )
    live_model_consistent = bool(live_rows) and all(
        len(values) == 1
        for values in (
            live_model_providers,
            live_requested_models,
            live_provider_models,
            live_configuration_sha256,
        )
    )
    live_complete = (
        manifest_ready
        and set(live_rows) == scenario_ids
        and live_model_consistent
        and live_valid_runs / len(scenario_ids) >= 0.95
    )
    return {
        "phase8_engineering_accepted": offline_complete,
        "phase8_accepted": offline_complete and live_complete,
        "phase8_scenario_count": len(scenario_ids),
        "phase8_difficulty_counts": difficulty_counts,
        "phase8_required_systems": list(PHASE8_SYSTEMS),
        "phase8_inconsistent_scenarios": sorted(inconsistent_scenarios),
        "phase8_offline_systems_complete": offline_complete,
        "phase8_live_valid_runs": live_valid_runs,
        "phase8_live_required_runs": len(scenario_ids),
        "phase8_live_model_consistent": live_model_consistent,
        "phase8_live_model_providers": live_model_providers,
        "phase8_live_requested_models": live_requested_models,
        "phase8_live_provider_models": live_provider_models,
        "phase8_live_configuration_sha256": live_configuration_sha256,
        "phase8_system_stats": system_stats,
        "phase8_paired_comparisons": paired,
    }


def write_phase8_artifacts(
    rows: list[dict[str, Any]], summary: dict[str, Any], output: Path
) -> None:
    """Write per-scenario wide comparisons and aggregate system tables."""
    by_key = {(str(row["scenario_id"]), row["system"]): row for row in rows}
    scenario_rows = [row for row in rows if row.get("system") in PHASE8_SYSTEMS]
    scenario_ids = sorted({str(row["scenario_id"]) for row in scenario_rows})
    wide_rows: list[dict[str, Any]] = []
    for scenario_id in scenario_ids:
        first = next(row for row in scenario_rows if str(row["scenario_id"]) == scenario_id)
        wide: dict[str, Any] = {
            "scenario_id": scenario_id,
            "difficulty": first["difficulty"],
            "scenario_sha256": first["scenario_sha256"],
        }
        for system in PHASE8_SYSTEMS:
            label = PHASE8_SYSTEM_LABELS[system]
            row = by_key.get((scenario_id, system), {})
            wide[f"{label}_status"] = row.get("status", "missing")
            for metric in PHASE8_METRICS:
                wide[f"{label}_{metric}"] = row.get(metric)
        wide_rows.append(wide)
    _write_csv(output / "phase8_scenario_comparison.csv", wide_rows)

    stats = []
    for system in PHASE8_SYSTEMS:
        stats.append({"system": system, **summary["phase8_system_stats"][system]})
    _write_csv(output / "phase8_system_summary.csv", stats)
    _write_csv(output / "phase8_paired_deltas.csv", summary["phase8_paired_comparisons"])
    (output / "phase8_summary.md").write_text(render_phase8_summary(summary), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({field for row in rows for field in row})
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render_phase8_summary(summary: dict[str, Any]) -> str:
    """Render honest PASS/PENDING labels and avoid a synthetic superiority claim."""
    lines = [
        "# Phase 8 benchmark summary",
        "",
        f"Engineering gate: **{'PASS' if summary['phase8_engineering_accepted'] else 'PENDING'}**.",
        f"Full A/B/C/D gate: **{'PASS' if summary['phase8_accepted'] else 'PENDING'}**.",
        f"Scenarios: **{summary['phase8_scenario_count']}**; difficulty counts: "
        f"`{json.dumps(summary['phase8_difficulty_counts'], sort_keys=True)}`.",
        "",
        "| System | Normal/requested | Failure rate | Rescue | Casualty | Messages | Tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def value(stats: dict[str, Any], field: str) -> str:
        item = stats.get(field)
        return "N/A" if item is None else f"{item:.4f}"

    for system in PHASE8_SYSTEMS:
        stats = summary["phase8_system_stats"][system]
        lines.append(
            f"| {stats['label']} | {stats['normal_completed']}/{stats['requested']} | "
            f"{value(stats, 'failure_rate')} | {value(stats, 'mean_rescue_rate')} | "
            f"{value(stats, 'mean_casualty_rate')} | "
            f"{value(stats, 'mean_communication_messages')} | "
            f"{value(stats, 'mean_total_tokens')} |"
        )
    lines += [
        "",
        "Paired deltas are written to `phase8_paired_deltas.csv`. Positive rescue-rate deltas "
        "and negative casualty/response-time deltas favour the full multi-agent system, but the "
        "files report observed values rather than asserting that one architecture must win.",
        "",
    ]
    return "\n".join(lines)
