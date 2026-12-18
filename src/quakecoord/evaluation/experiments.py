"""End-to-end baseline suite orchestration with explicit missing-model rows."""

import csv
import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from quakecoord.agents.llm_config import LLMSettings, MissingModelConfiguration
from quakecoord.agents.single import SingleCommander
from quakecoord.baselines.heuristic import HeuristicCommander
from quakecoord.evaluation.benchmark import load_benchmark, run_directory
from quakecoord.evaluation.metrics import summarize
from quakecoord.evaluation.phase8 import write_phase8_artifacts
from quakecoord.evaluation.provenance import provenance
from quakecoord.evaluation.runner import run_scenario


def run_experiments(
    manifest: Path,
    output: Path,
    systems: list[str],
    decision_interval: int = 1,
    llm_settings: LLMSettings | None = None,
) -> dict[str, Any]:
    """Run requested systems, save all outcomes, and return an honest acceptance summary."""
    supported = {
        "rule_based",
        "single_llm",
        "multi_agent_centralized",
        "multi_agent_blackboard",
        "multi_agent_no_communication",
        "multi_agent_basic",
        "multi_agent_no_negotiation",
        "multi_agent_no_replanning",
        "multi_agent_full_observation",
        "multi_agent_no_structured_communication",
        "multi_agent_three_agent",
    }
    if not systems or set(systems) - supported or len(systems) != len(set(systems)):
        raise ValueError("select distinct supported systems")
    if decision_interval < 1:
        raise ValueError("decision interval must be positive")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output must be empty; previous experiment evidence is never overwritten")
    scenarios = load_benchmark(manifest)
    output.mkdir(parents=True, exist_ok=True)
    config_error = None
    if "single_llm" in systems and llm_settings is None:
        try:
            llm_settings = LLMSettings.from_env()
        except MissingModelConfiguration as error:
            config_error = str(error)
        except ValidationError:
            config_error = "invalid_llm_configuration"
    rows = []
    for system in systems:
        for scenario in scenarios:
            print(f"[benchmark] {system} {scenario.id}", file=sys.stderr, flush=True)
            folder = run_directory(output, system, scenario)
            if system == "single_llm" and config_error:
                row = {
                    "scenario_id": scenario.id,
                    "scenario_sha256": hashlib.sha256(
                        scenario.model_dump_json().encode()
                    ).hexdigest(),
                    "seed": scenario.seed,
                    "difficulty": scenario.difficulty,
                    "system": system,
                    "model_kind": "unavailable",
                    "status": "not_run",
                    "reason": config_error,
                    "model_calls": 0,
                    "successful_model_responses": 0,
                    "token_cost_usd": None,
                    "decision_interval": decision_interval,
                }
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "result.json").write_text(json.dumps(row, indent=2) + "\n")
            elif system == "rule_based":
                row = run_scenario(scenario, HeuristicCommander(), folder, decision_interval)
            elif system.startswith("multi_agent_"):
                from quakecoord.workflows.graph import CoordinationStrategy, MultiAgentController

                basic = system == "multi_agent_basic"
                row = run_scenario(
                    scenario,
                    MultiAgentController(
                        communication_enabled=system != "multi_agent_no_communication",
                        strategy=(
                            CoordinationStrategy.BLACKBOARD
                            if system == "multi_agent_blackboard"
                            else CoordinationStrategy.CENTRALIZED
                        ),
                        negotiation_enabled=system != "multi_agent_no_negotiation" and not basic,
                        replanning_enabled=system != "multi_agent_no_replanning" and not basic,
                        full_observation=system == "multi_agent_full_observation",
                        no_structured_communication=(
                            system == "multi_agent_no_structured_communication"
                        ),
                        agent_profile=(
                            "three_group" if system == "multi_agent_three_agent" else "five_role"
                        ),
                    ),
                    folder,
                    decision_interval,
                )
            else:
                # Optional dependency is loaded only for explicit real-LLM execution.
                from quakecoord.agents.http_model import HTTPChatModel

                client = HTTPChatModel(llm_settings)
                try:
                    controller = SingleCommander(
                        client, llm_settings.max_rounds, llm_settings.max_tool_calls_per_turn
                    )
                    row = run_scenario(scenario, controller, folder, decision_interval)
                    if row.get("stopped_reason"):
                        config_error = f"suite_stopped_after:{scenario.id}:{row['stopped_reason']}"
                finally:
                    client.close()
            rows.append(row)
            print(
                f"[benchmark] {row['status']} "
                f"{row.get('stopped_reason') or row.get('reason') or ''}",
                file=sys.stderr,
                flush=True,
            )
            # Checkpoint after every run, including failures/not-run rows.
            (output / "evaluation_results.json").write_text(
                json.dumps(rows, indent=2) + "\n", encoding="utf-8"
            )
    summary = summarize(rows)
    summary["generated_at_utc"] = datetime.now(UTC).isoformat()
    summary["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    summary["python"] = platform.python_version()
    summary["provenance"] = provenance(manifest)
    summary["decision_interval"] = decision_interval
    summary["model_configuration"] = llm_settings.model_dump(mode="json") if llm_settings else None
    fields = sorted({key for row in rows for key in row})
    with (output / "evaluation_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "summary.md").write_text(render_summary(summary), encoding="utf-8")
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    if manifest_data.get("version") == "phase8-v1":
        write_phase8_artifacts(rows, summary, output)
    return summary


def render_summary(summary: dict[str, Any]) -> str:
    """Render missing evidence as not run, never as zero-cost successful rescue."""
    lines = [
        "# QuakeCoord benchmark summary",
        "",
        f"Phase 2 acceptance: **{'PASS' if summary['phase2_accepted'] else 'NOT PASSED'}**.",
        f"Phase 3 dependency acceptance: "
        f"**{'PASS' if summary['phase3_dependency_accepted'] else 'NOT PASSED'}**.",
        f"Phase 4 communication acceptance: "
        f"**{'PASS' if summary['phase4_communication_accepted'] else 'NOT PASSED'}**.",
        f"Phase 5 negotiation acceptance: "
        f"**{'PASS' if summary['phase5_negotiation_accepted'] else 'NOT PASSED'}**.",
        f"Phase 6 dynamic replanning acceptance: "
        f"**{'PASS' if summary['phase6_replanning_accepted'] else 'NOT PASSED'}**.",
        f"Phase 7 coordination strategy acceptance: "
        f"**{'PASS' if summary['phase7_coordination_accepted'] else 'NOT PASSED'}**.",
        f"Phase 8 engineering acceptance: "
        f"**{'PASS' if summary['phase8_engineering_accepted'] else 'NOT PASSED'}**.",
        f"Phase 8 full A/B/C/D acceptance: "
        f"**{'PASS' if summary['phase8_accepted'] else 'NOT PASSED'}**.",
        "",
        "| System | Difficulty | Attempted/requested | Normal | Degraded | Not run | Crashed | "
        "Rescue rate | Casualty rate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for g in summary["groups"]:

        def number(value: float | None) -> str:
            return f"{value:.4f}" if value is not None else "N/A"

        lines.append(
            f"| {g['system']} | {g['difficulty']} | {g['attempted']}/{g['requested']} | "
            f"{g['normal_completed']} | {g['degraded']} | {g['not_run']} | {g['crashed']} | "
            f"{number(g['mean_rescue_rate'])} | {number(g['mean_casualty_rate'])} |"
        )
    lines += [
        "",
        *summary["notes"],
        "",
        "Full quantitative metrics and sample counts: summary.json.",
        "",
    ]
    return "\n".join(lines)
