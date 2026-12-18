"""Frozen fixture loading and filesystem-safe benchmark output identity."""

import hashlib
import json
from pathlib import Path

from quakecoord.simulator.scenario import Scenario


def load_benchmark(manifest: str | Path) -> list[Scenario]:
    """Verify pinned fixture bytes after CRLF-to-LF normalization on all platforms."""
    path = Path(manifest)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") not in {
        "phase2-v1",
        "phase3-v1",
        "phase4-v1",
        "phase5-v1",
        "phase6-v1",
        "phase7-v1",
        "phase8-v1",
    } or not data.get("cases"):
        raise ValueError("invalid benchmark manifest")
    scenarios = []
    for case in data["cases"]:
        fixture = path.parent / case["path"]
        # Git may convert LF to CRLF on Windows. Normalize only this representation
        # difference; content, whitespace, and JSON value changes still fail.
        actual = hashlib.sha256(fixture.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != case["sha256"]:
            raise ValueError(f"benchmark fixture hash mismatch: {case['path']}")
        scenarios.append(Scenario.load(fixture))
    if len({s.id for s in scenarios}) != len(scenarios):
        raise ValueError("duplicate benchmark scenario ID")
    return scenarios


def run_directory(root: Path, system: str, scenario: Scenario) -> Path:
    """Use a digest as a directory name, never an untrusted scenario ID."""
    digest = hashlib.sha256(scenario.model_dump_json().encode()).hexdigest()[:16]
    if system not in (
        "rule_based",
        "single_llm",
        "single_agent_mock",
        "multi_agent_centralized",
        "multi_agent_blackboard",
        "multi_agent_no_communication",
        "multi_agent_basic",
        "multi_agent_no_negotiation",
        "multi_agent_no_replanning",
        "multi_agent_full_observation",
        "multi_agent_no_structured_communication",
        "multi_agent_three_agent",
    ):
        raise ValueError("unknown system label")
    return root / "runs" / system / digest
