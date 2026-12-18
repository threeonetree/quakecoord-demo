"""Replay integrity and installed command-line smoke tests."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from quakecoord.simulator.actions import RescueAction, TransportAction
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.events import ResourceEvent
from quakecoord.simulator.replay import replay_run
from quakecoord.simulator.scenario import Scenario


def test_successful_run_replay_and_tamper_detection(scenario: Scenario, tmp_path: Path) -> None:
    env = EarthquakeEnv(scenario=scenario)
    env.step([RescueAction(incident_id="I", resource_ids=["R", "E"])])
    env.step([])
    env.schedule_event(ResourceEvent(id="repair", tick=4, resource_id="F", broken=False))
    env.step([])
    env.step([TransportAction(incident_id="I", resource_id="M", hospital_id="H", patients=3)])
    while not env.done:
        env.step([])
    env.export_run(tmp_path)
    assert replay_run(tmp_path).snapshot() == env.snapshot()
    timeline = env.trace()
    timeline[0]["metrics"]["fatalities"] = 100
    assert env.trace()[0]["metrics"]["fatalities"] == 0
    lines = (tmp_path / "trace.jsonl").read_text().splitlines()
    record = json.loads(lines[0])
    record["metrics"]["fatalities"] = 100
    lines[0] = json.dumps(record)
    (tmp_path / "trace.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="replay mismatch"):
        replay_run(tmp_path)


def test_cli_run_and_replay(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    command = [
        sys.executable,
        "-m",
        "quakecoord.cli",
        "run",
        "--scenario",
        str(root / "examples" / "rescue_transport.json"),
        "--actions",
        str(root / "examples" / "rescue_transport_actions.json"),
        "--output",
        str(tmp_path),
    ]
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    metrics = json.loads(result.stdout)
    assert metrics["treated_people"] == 3 and metrics["fatalities"] == 0
    replay = subprocess.run(
        [sys.executable, "-m", "quakecoord.cli", "replay", str(tmp_path)],
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(replay.stdout) == metrics
