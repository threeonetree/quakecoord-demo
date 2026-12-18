"""Merge immutable benchmark shards into one validated Phase 8 comparison."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quakecoord.evaluation.benchmark import load_benchmark
from quakecoord.evaluation.experiments import render_summary
from quakecoord.evaluation.metrics import summarize
from quakecoord.evaluation.phase8 import PHASE8_SYSTEMS, write_phase8_artifacts
from quakecoord.evaluation.provenance import provenance


def _configuration_fingerprint(configuration: dict[str, Any]) -> str:
    """Identify a credential-free model configuration across benchmark shards."""
    encoded = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _provider_models_from_runs(directory: Path) -> dict[str, list[str]]:
    """Recover provider-returned model IDs from pre-provenance run artifacts."""
    recovered: dict[str, list[str]] = {}
    run_root = directory / "runs" / "single_llm"
    if not run_root.is_dir():
        return recovered
    for run in run_root.iterdir():
        result_path = run / "result.json"
        controller_path = run / "controller.json"
        if not result_path.is_file() or not controller_path.is_file():
            continue
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            controller = json.loads(controller_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        scenario_id = result.get("scenario_id")
        receipts = controller.get("receipts")
        if not isinstance(scenario_id, str) or not isinstance(receipts, list):
            continue
        models = sorted(
            {
                receipt.get("provider_model")
                for receipt in receipts
                if isinstance(receipt, dict)
                and receipt.get("status") == "success"
                and isinstance(receipt.get("provider_model"), str)
            }
        )
        if models:
            recovered[scenario_id] = models
    return recovered


def aggregate_experiments(manifest: Path, inputs: list[Path], output: Path) -> dict[str, Any]:
    """Validate and combine disjoint A/B/C/D result shards without rerunning providers."""
    if not inputs or len(set(inputs)) != len(inputs):
        raise ValueError("select distinct input directories")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output must be empty; aggregate evidence is never overwritten")
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    if manifest_data.get("version") != "phase8-v1":
        raise ValueError("aggregate requires a phase8-v1 manifest")
    scenarios = load_benchmark(manifest)
    expected = {
        scenario.id: {
            "sha256": hashlib.sha256(scenario.model_dump_json().encode()).hexdigest(),
            "difficulty": scenario.difficulty,
        }
        for scenario in scenarios
    }
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    live_configurations: dict[str, dict[str, Any]] = {}
    for directory in inputs:
        result_path = directory / "evaluation_results.json"
        if not result_path.is_file():
            raise ValueError(f"missing evaluation_results.json: {directory}")
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"invalid result list: {directory}")
        has_live_rows = any(
            isinstance(item, dict) and item.get("system") == "single_llm" for item in payload
        )
        configuration: dict[str, Any] | None = None
        configuration_sha256: str | None = None
        recovered_models: dict[str, list[str]] = {}
        if has_live_rows:
            summary_path = directory / "summary.json"
            if not summary_path.is_file():
                raise ValueError(f"missing live model configuration: {directory}")
            shard_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            raw_configuration = shard_summary.get("model_configuration")
            if not isinstance(raw_configuration, dict):
                raise ValueError(f"invalid live model configuration: {directory}")
            configuration = raw_configuration
            configuration_sha256 = _configuration_fingerprint(configuration)
            live_configurations[str(directory)] = configuration
            recovered_models = _provider_models_from_runs(directory)
        for raw in payload:
            if not isinstance(raw, dict):
                raise ValueError(f"invalid result row: {directory}")
            row = dict(raw)
            scenario_id = row.get("scenario_id")
            system = row.get("system")
            if scenario_id not in expected or system not in PHASE8_SYSTEMS:
                raise ValueError(f"row outside Phase 8 design: {scenario_id}/{system}")
            if row.get("scenario_sha256") != expected[scenario_id]["sha256"]:
                raise ValueError(f"scenario hash mismatch: {scenario_id}")
            if row.get("difficulty") != expected[scenario_id]["difficulty"]:
                raise ValueError(f"scenario difficulty mismatch: {scenario_id}")
            if system == "single_llm" and configuration is not None:
                row["model_provider"] = configuration.get("provider")
                row["requested_model"] = configuration.get("model")
                row["model_configuration_sha256"] = configuration_sha256
                recovered = recovered_models.get(str(scenario_id), [])
                recorded = row.get("provider_models")
                if not isinstance(recorded, list):
                    recorded = [row["provider_model"]] if row.get("provider_model") else []
                provider_models = sorted(
                    {model for model in [*recorded, *recovered] if isinstance(model, str) and model}
                )
                row["provider_models"] = provider_models
                row["provider_model"] = provider_models[0] if len(provider_models) == 1 else None
            key = (str(system), str(scenario_id))
            if key in seen:
                raise ValueError(f"duplicate result row: {system}/{scenario_id}")
            seen.add(key)
            row["source_output"] = str(directory)
            rows.append(row)

    distinct_live_configurations = {
        _configuration_fingerprint(configuration) for configuration in live_configurations.values()
    }
    if len(distinct_live_configurations) > 1:
        raise ValueError("single_llm model configuration mismatch across shards")

    output.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda row: (PHASE8_SYSTEMS.index(row["system"]), row["scenario_id"]))
    summary = summarize(rows)
    summary.update(
        {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "python": platform.python_version(),
            "provenance": provenance(manifest),
            "aggregate_inputs": [str(path) for path in inputs],
            "live_model_configurations": live_configurations,
        }
    )
    (output / "evaluation_results.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    fields = sorted({field for row in rows for field in row})
    with (output / "evaluation_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "summary.md").write_text(render_summary(summary), encoding="utf-8")
    write_phase8_artifacts(rows, summary, output)
    return summary
