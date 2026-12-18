"""Phase 10 deterministic fault matrix and acceptance aggregation."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quakecoord.evaluation.benchmark import load_benchmark
from quakecoord.evaluation.provenance import provenance
from quakecoord.evaluation.runner import run_scenario
from quakecoord.reliability import (
    FaultPlan,
    FaultSpec,
    FaultType,
    ResilientController,
)
from quakecoord.workflows.graph import MultiAgentController


def _balanced_scenarios(scenarios: list[Any], count: int) -> list[Any]:
    """Select deterministic round-robin cases across all four difficulties."""
    by_difficulty: dict[str, list[Any]] = defaultdict(list)
    for scenario in scenarios:
        by_difficulty[scenario.difficulty].append(scenario)
    difficulties = ("easy", "medium", "hard", "extreme")
    if any(not by_difficulty[difficulty] for difficulty in difficulties):
        raise ValueError("robustness manifest must contain all four difficulties")
    selected = []
    offsets = defaultdict(int)
    for index in range(count):
        difficulty = difficulties[index % len(difficulties)]
        bucket = by_difficulty[difficulty]
        selected.append(bucket[offsets[difficulty] % len(bucket)])
        offsets[difficulty] += 1
    return selected


def _component(fault_type: FaultType) -> str:
    return {
        FaultType.AGENT_TIMEOUT: "traffic_agent",
        FaultType.INVALID_MODEL_OUTPUT: "coordinator_decision",
        FaultType.COMMUNICATION_DELAY: "message_bus",
        FaultType.MESSAGE_LOSS: "message_bus",
        FaultType.WRONG_OBSERVATION: "traffic_observation",
        FaultType.TOOL_FAILURE: "dispatch",
    }[fault_type]


def summarize_robustness(rows: list[dict[str, Any]], cases_per_fault: int) -> dict[str, Any]:
    """Compute category coverage and the predeclared 80% recovery gate."""
    category_counts = {
        fault_type.value: sum(row.get("fault_type") == fault_type.value for row in rows)
        for fault_type in FaultType
    }
    continued = sum(row.get("status") != "crashed" for row in rows)
    handled = sum(
        row.get("injected_faults") == 1
        and row.get("unrecovered_faults") == 0
        and row.get("fault_replay_valid") is True
        for row in rows
    )
    safe = sum(
        row.get("status") != "crashed"
        and row.get("execution_rejections", 0) == 0
        and row.get("duplicate_resource_allocations", 0) == 0
        and row.get("post_replan_duplicate_allocations", 0) == 0
        for row in rows
    )
    recovery_rate = handled / len(rows) if rows else None
    continued_rate = continued / len(rows) if rows else None
    safe_rate = safe / len(rows) if rows else None
    accepted = (
        len(rows) >= len(FaultType) * 5
        and all(count >= 5 for count in category_counts.values())
        and continued_rate == 1.0
        and recovery_rate is not None
        and recovery_rate >= 0.8
        and safe_rate is not None
        and safe_rate >= 0.8
    )
    category_stats = []
    for fault_type in FaultType:
        subset = [row for row in rows if row.get("fault_type") == fault_type.value]
        category_stats.append(
            {
                "fault_type": fault_type.value,
                "cases": len(subset),
                "continued": sum(row.get("status") != "crashed" for row in subset),
                "handled": sum(row.get("unrecovered_faults") == 0 for row in subset),
                "safe": sum(
                    row.get("execution_rejections", 0) == 0
                    and row.get("duplicate_resource_allocations", 0) == 0
                    and row.get("post_replan_duplicate_allocations", 0) == 0
                    for row in subset
                ),
                "mean_rescue_rate": (
                    sum(row["rescue_rate"] for row in subset) / len(subset) if subset else None
                ),
                "mean_casualty_rate": (
                    sum(row["casualty_rate"] for row in subset) / len(subset) if subset else None
                ),
            }
        )
    return {
        "phase10_accepted": accepted,
        "phase10_fault_cases": len(rows),
        "phase10_cases_per_fault_requested": cases_per_fault,
        "phase10_category_counts": category_counts,
        "phase10_continued_runs": continued,
        "phase10_handled_faults": handled,
        "phase10_safe_runs": safe,
        "phase10_continued_rate": continued_rate,
        "phase10_recovery_rate": recovery_rate,
        "phase10_safe_operation_rate": safe_rate,
        "phase10_category_stats": category_stats,
        "notes": [
            "Recovered and safe-degraded faults count as handled; pending/unrecovered "
            "faults do not.",
            "The invalid-output matrix treatment exercises schema rejection at the control plane; "
            "the HTTP adapter has a separate malformed-provider-response retry regression.",
            "No live provider is called by the Phase 10 fault matrix.",
        ],
    }


def run_robustness(
    manifest: Path,
    output: Path,
    cases_per_fault: int = 5,
) -> dict[str, Any]:
    """Run a balanced six-category matrix and save checkpointed evidence."""
    if cases_per_fault < 5:
        raise ValueError("Phase 10 acceptance requires at least five cases per fault")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output must be empty; fault evidence is never overwritten")
    scenarios = load_benchmark(manifest)
    selected = _balanced_scenarios(scenarios, cases_per_fault)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    case_number = 0
    for fault_type in FaultType:
        for scenario in selected:
            case_number += 1
            case_id = f"P10-{fault_type.value.lower().replace('_', '-')}-{scenario.id}"
            spec = FaultSpec(
                fault_id=f"F{case_number:06d}",
                type=fault_type,
                trigger_tick=0,
                component=_component(fault_type),
                retry_limit=1,
            )
            plan = FaultPlan(plan_id=f"FP-{case_id}", faults=(spec,))
            controller = ResilientController(MultiAgentController(), plan)
            row = run_scenario(scenario, controller, output / "runs" / case_id)
            row.update(fault_case_id=case_id, fault_type=fault_type.value)
            rows.append(row)
            (output / "robustness_results.json").write_text(
                json.dumps(rows, indent=2) + "\n", encoding="utf-8"
            )

    summary = summarize_robustness(rows, cases_per_fault)
    summary.update(
        {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "python": platform.python_version(),
            "provenance": provenance(manifest),
        }
    )
    fields = sorted({field for row in rows for field in row})
    with (output / "robustness_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output / "phase10_fault_summary.csv").open("w", newline="", encoding="utf-8") as file:
        stats = summary["phase10_category_stats"]
        writer = csv.DictWriter(file, fieldnames=list(stats[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "summary.md").write_text(render_robustness_summary(summary), encoding="utf-8")
    return summary


def render_robustness_summary(summary: dict[str, Any]) -> str:
    """Render the acceptance threshold and every category without embellishment."""
    lines = [
        "# Phase 10 robustness summary",
        "",
        f"Acceptance: **{'PASS' if summary['phase10_accepted'] else 'NOT PASSED'}**.",
        f"Handled recovery rate: **{summary['phase10_recovery_rate']:.1%}** (target >=80%).",
        f"Non-crash continuation rate: **{summary['phase10_continued_rate']:.1%}**.",
        f"Safe-operation rate: **{summary['phase10_safe_operation_rate']:.1%}**.",
        "",
        "| Fault | Cases | Continued | Handled | Safe | Rescue | Casualty |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summary["phase10_category_stats"]:
        lines.append(
            f"| {item['fault_type']} | {item['cases']} | {item['continued']} | "
            f"{item['handled']} | {item['safe']} | {item['mean_rescue_rate']:.4f} | "
            f"{item['mean_casualty_rate']:.4f} |"
        )
    lines += ["", *summary["notes"], ""]
    return "\n".join(lines)
