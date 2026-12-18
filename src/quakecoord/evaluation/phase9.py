"""Phase 9 ablation aggregation, paired comparisons and structured analysis."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quakecoord.evaluation.benchmark import load_benchmark
from quakecoord.evaluation.provenance import provenance

PHASE9_SYSTEMS = (
    "multi_agent_centralized",
    "multi_agent_no_negotiation",
    "multi_agent_no_replanning",
    "multi_agent_full_observation",
    "multi_agent_no_structured_communication",
    "multi_agent_three_agent",
    "single_llm",
)
PHASE9_ENGINEERING_SYSTEMS = PHASE9_SYSTEMS[:-1]
PHASE9_LABELS = {
    "multi_agent_centralized": "Full QuakeCoord",
    "multi_agent_no_negotiation": "No Negotiation",
    "multi_agent_no_replanning": "No Replanning",
    "multi_agent_full_observation": "Full Observation",
    "multi_agent_no_structured_communication": "No Structured Communication",
    "multi_agent_three_agent": "Three-Agent Consolidation",
    "single_llm": "Single LLM Agent",
}
PHASE9_METRICS = (
    "rescue_rate",
    "casualty_rate",
    "average_response_time",
    "resource_utilization",
    "total_completion_time",
    "communication_messages",
    "inter_agent_messages",
    "tool_calls",
    "total_tokens",
)


def _normalize_phase9_row(row: dict[str, Any]) -> dict[str, Any]:
    """Add Phase 9 metadata to valid results produced before the ablation schema.

    Phase 8 evidence remains immutable.  These defaults describe architectural
    facts of the already-recorded systems; they do not alter outcomes or metrics.
    """
    normalized = dict(row)
    system = normalized.get("system")
    if system == "single_llm":
        normalized.setdefault("agent_count", 1)
        normalized.setdefault("agent_profile", "single_commander")
        normalized.setdefault("observation_mode", "full")
        normalized.setdefault("structured_communication_enabled", False)
        normalized.setdefault("inter_agent_messages", 0)
    elif system == "multi_agent_centralized":
        normalized.setdefault("agent_count", 5)
        normalized.setdefault("agent_profile", "five_role")
        normalized.setdefault("observation_mode", "partial")
        normalized.setdefault("structured_communication_enabled", True)
        normalized.setdefault("inter_agent_messages", normalized.get("communication_messages"))
    return normalized


def _normal(row: dict[str, Any]) -> bool:
    return (
        row.get("status") == "completed"
        and not row.get("stopped_reason")
        and row.get("controller_errors", 0) == 0
        and row.get("tool_errors", 0) == 0
        and row.get("execution_rejections", 0) == 0
    )


def _live_valid(row: dict[str, Any]) -> bool:
    return (
        _normal(row)
        and row.get("model_kind") == "live_llm"
        and row.get("successful_model_responses", 0) > 0
        and not row.get("model_budget_exhausted", False)
        and isinstance(row.get("provider_model"), str)
        and isinstance(row.get("model_configuration_sha256"), str)
    )


def _mean(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [row[field] for row in rows if row.get(field) is not None]
    return sum(values) / len(values) if values else None


def summarize_phase9(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute paired ablations without replacing missing live evidence with zeros."""
    selected = [row for row in rows if row.get("system") in PHASE9_SYSTEMS]
    scenario_meta = {
        str(row["scenario_id"]): (str(row["difficulty"]), str(row["scenario_sha256"]))
        for row in selected
    }
    scenario_ids = set(scenario_meta)
    difficulty_counts = {
        difficulty: sum(meta[0] == difficulty for meta in scenario_meta.values())
        for difficulty in ("easy", "medium", "hard", "extreme")
    }
    by_system: dict[str, dict[str, dict[str, Any]]] = {}
    system_stats: dict[str, dict[str, Any]] = {}
    for system in PHASE9_SYSTEMS:
        system_rows = [row for row in selected if row["system"] == system]
        indexed = {str(row["scenario_id"]): row for row in system_rows}
        by_system[system] = indexed
        completed = [row for row in system_rows if row.get("status") in ("completed", "degraded")]
        counts = sorted({row.get("agent_count") for row in system_rows if row.get("agent_count")})
        system_stats[system] = {
            "label": PHASE9_LABELS[system],
            "requested": len(system_rows),
            "normal_completed": sum(_normal(row) for row in system_rows),
            "live_valid_runs": sum(_live_valid(row) for row in system_rows),
            "degraded": sum(row.get("status") == "degraded" for row in system_rows),
            "not_run": sum(row.get("status") == "not_run" for row in system_rows),
            "failure_rate": (
                sum(not _normal(row) for row in system_rows) / len(system_rows)
                if system_rows
                else None
            ),
            "agent_count": counts[0] if len(counts) == 1 else None,
            **{f"mean_{metric}": _mean(completed, metric) for metric in PHASE9_METRICS},
        }

    full = by_system["multi_agent_centralized"]
    comparisons: list[dict[str, Any]] = []
    for baseline in PHASE9_SYSTEMS[1:]:
        other = by_system[baseline]
        common = sorted(set(full) & set(other))
        for difficulty in ("all", "easy", "medium", "hard", "extreme"):
            paired_ids = [
                scenario_id
                for scenario_id in common
                if difficulty == "all" or scenario_meta[scenario_id][0] == difficulty
            ]
            valid_ids = [
                scenario_id
                for scenario_id in paired_ids
                if full[scenario_id].get("status") in ("completed", "degraded")
                and other[scenario_id].get("status") in ("completed", "degraded")
            ]
            record: dict[str, Any] = {
                "target": "multi_agent_centralized",
                "baseline": baseline,
                "difficulty": difficulty,
                "paired_runs": len(valid_ids),
            }
            for metric in PHASE9_METRICS:
                values = [
                    full[scenario_id][metric] - other[scenario_id][metric]
                    for scenario_id in valid_ids
                    if full[scenario_id].get(metric) is not None
                    and other[scenario_id].get(metric) is not None
                ]
                record[f"mean_delta_{metric}"] = sum(values) / len(values) if values else None
                record[f"n_delta_{metric}"] = len(values)
            comparisons.append(record)

    manifest_ready = len(scenario_ids) >= 100 and all(
        difficulty_counts[difficulty] >= 25 for difficulty in difficulty_counts
    )
    engineering_complete = manifest_ready and all(
        set(by_system[system]) == scenario_ids
        and all(_normal(row) for row in by_system[system].values())
        for system in PHASE9_ENGINEERING_SYSTEMS
    )
    live = by_system["single_llm"]
    live_valid = sum(_live_valid(row) for row in live.values())
    live_models = sorted(
        {row["provider_model"] for row in live.values() if row.get("provider_model")}
    )
    live_configs = sorted(
        {
            row["model_configuration_sha256"]
            for row in live.values()
            if row.get("model_configuration_sha256")
        }
    )
    live_complete = (
        manifest_ready
        and set(live) == scenario_ids
        and len(live_models) == 1
        and len(live_configs) == 1
        and live_valid / len(scenario_ids) >= 0.95
    )
    overall = {(record["baseline"], record["difficulty"]): record for record in comparisons}
    agent_count_points = [
        {
            "system": system,
            "agent_count": system_stats[system]["agent_count"],
            "mean_rescue_rate": system_stats[system]["mean_rescue_rate"],
            "mean_casualty_rate": system_stats[system]["mean_casualty_rate"],
            "mean_inter_agent_messages": system_stats[system]["mean_inter_agent_messages"],
        }
        for system in (
            "single_llm",
            "multi_agent_three_agent",
            "multi_agent_centralized",
        )
        if system_stats[system]["requested"]
    ]
    return {
        "phase9_engineering_accepted": engineering_complete,
        "phase9_accepted": engineering_complete and live_complete,
        "phase9_scenario_count": len(scenario_ids),
        "phase9_difficulty_counts": difficulty_counts,
        "phase9_required_systems": list(PHASE9_SYSTEMS),
        "phase9_live_valid_runs": live_valid,
        "phase9_live_models": live_models,
        "phase9_system_stats": system_stats,
        "phase9_paired_comparisons": comparisons,
        "phase9_agent_count_points": agent_count_points,
        "phase9_key_effects": {
            "negotiation": overall.get(("multi_agent_no_negotiation", "all")),
            "replanning": overall.get(("multi_agent_no_replanning", "all")),
            "partial_observation": overall.get(("multi_agent_full_observation", "all")),
            "structured_communication": overall.get(
                ("multi_agent_no_structured_communication", "all")
            ),
            "three_vs_five_agents": overall.get(("multi_agent_three_agent", "all")),
            "multi_vs_single": overall.get(("single_llm", "all")),
        },
    }


def aggregate_ablations(manifest: Path, inputs: list[Path], output: Path) -> dict[str, Any]:
    """Merge disjoint Phase 8/9 evidence and write the Phase 9 analysis package."""
    if not inputs or len(set(inputs)) != len(inputs):
        raise ValueError("select distinct input directories")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output must be empty; ablation evidence is never overwritten")
    scenarios = load_benchmark(manifest)
    expected = {
        scenario.id: (
            scenario.difficulty,
            hashlib.sha256(scenario.model_dump_json().encode()).hexdigest(),
        )
        for scenario in scenarios
    }
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for directory in inputs:
        result_path = directory / "evaluation_results.json"
        compressed_path = directory / "evaluation_results.json.gz"
        if result_path.is_file():
            result_text = result_path.read_text(encoding="utf-8")
        elif compressed_path.is_file():
            result_text = gzip.decompress(compressed_path.read_bytes()).decode("utf-8")
        else:
            raise ValueError(f"missing evaluation_results.json: {directory}")
        payload = json.loads(result_text)
        if not isinstance(payload, list):
            raise ValueError(f"invalid result list: {directory}")
        for raw in payload:
            if not isinstance(raw, dict) or raw.get("system") not in PHASE9_SYSTEMS:
                continue
            row = _normalize_phase9_row(raw)
            scenario_id = row.get("scenario_id")
            system = row.get("system")
            if scenario_id not in expected:
                raise ValueError(f"row outside Phase 9 design: {scenario_id}/{system}")
            difficulty, digest = expected[scenario_id]
            if row.get("difficulty") != difficulty or row.get("scenario_sha256") != digest:
                raise ValueError(f"scenario identity mismatch: {scenario_id}")
            key = (str(system), str(scenario_id))
            if key in seen:
                raise ValueError(f"duplicate result row: {system}/{scenario_id}")
            seen.add(key)
            row["source_output"] = str(directory)
            rows.append(row)

    summary = summarize_phase9(rows)
    summary.update(
        {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "python": platform.python_version(),
            "provenance": provenance(manifest),
            "aggregate_inputs": [str(path) for path in inputs],
        }
    )
    output.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda row: (PHASE9_SYSTEMS.index(row["system"]), row["scenario_id"]))
    (output / "evaluation_results.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(output / "evaluation_results.csv", rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_artifacts(rows, summary, output)
    return summary


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({field for row in rows for field in row})
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_artifacts(rows: list[dict[str, Any]], summary: dict[str, Any], output: Path) -> None:
    stats = [
        {"system": system, **summary["phase9_system_stats"][system]} for system in PHASE9_SYSTEMS
    ]
    _write_csv(output / "phase9_system_summary.csv", stats)
    _write_csv(output / "phase9_paired_deltas.csv", summary["phase9_paired_comparisons"])
    _write_csv(output / "phase9_agent_count.csv", summary["phase9_agent_count_points"])
    by_key = {(row["scenario_id"], row["system"]): row for row in rows}
    scenario_rows = []
    for scenario_id in sorted({row["scenario_id"] for row in rows}):
        first = next(row for row in rows if row["scenario_id"] == scenario_id)
        record: dict[str, Any] = {
            "scenario_id": scenario_id,
            "difficulty": first["difficulty"],
            "scenario_sha256": first["scenario_sha256"],
        }
        for system in PHASE9_SYSTEMS:
            row = by_key.get((scenario_id, system), {})
            record[f"{system}_status"] = row.get("status", "missing")
            for metric in PHASE9_METRICS:
                record[f"{system}_{metric}"] = row.get(metric)
        scenario_rows.append(record)
    _write_csv(output / "phase9_scenario_comparison.csv", scenario_rows)
    (output / "phase9_summary.md").write_text(render_phase9_summary(summary), encoding="utf-8")


def render_phase9_summary(summary: dict[str, Any]) -> str:
    """Describe observed effects without claiming that an ablation must help."""

    def number(value: Any) -> str:
        return "N/A" if value is None else f"{value:.4f}"

    lines = [
        "# Phase 9 ablation summary",
        "",
        f"Engineering gate: **{'PASS' if summary['phase9_engineering_accepted'] else 'PENDING'}**.",
        f"Full gate with Single LLM: **{'PASS' if summary['phase9_accepted'] else 'PENDING'}**.",
        "",
        "| System | Agents | Normal/requested | Rescue | Casualty | Inter-agent messages |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for system in PHASE9_SYSTEMS:
        stats = summary["phase9_system_stats"][system]
        lines.append(
            f"| {stats['label']} | {stats['agent_count'] or 'N/A'} | "
            f"{stats['normal_completed']}/{stats['requested']} | "
            f"{number(stats['mean_rescue_rate'])} | {number(stats['mean_casualty_rate'])} | "
            f"{number(stats['mean_inter_agent_messages'])} |"
        )
    lines += [
        "",
        "All deltas are Full QuakeCoord minus the named ablation. Positive rescue deltas and "
        "negative casualty/response-time deltas favour Full QuakeCoord. The tables preserve "
        "zero or negative effects rather than asserting that coordination must win.",
        "",
        "`phase9_paired_deltas.csv` contains overall and difficulty-stratified effects; "
        "`phase9_agent_count.csv` contains the 1/3/5-agent comparison when live evidence is "
        "available.",
        "",
    ]
    return "\n".join(lines)
