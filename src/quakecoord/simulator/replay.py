"""Replay simulator actions and, when present, structured Agent communication."""

import json
from pathlib import Path

from quakecoord.coordination.blackboard import (
    MANIFEST_FILE as BLACKBOARD_MANIFEST_FILE,
)
from quakecoord.coordination.blackboard import replay_blackboard, validate_blackboard_links
from quakecoord.coordination.negotiation import (
    NEGOTIATION_MANIFEST_FILE,
    replay_negotiations,
)
from quakecoord.coordination.replanner import (
    MANIFEST_FILE as PLAN_MANIFEST_FILE,
)
from quakecoord.coordination.replanner import (
    replay_plans,
)
from quakecoord.coordination.replay import MANIFEST_FILE, replay_communication
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.scenario import Scenario


def replay_run(directory: str | Path) -> EarthquakeEnv:
    """Re-execute saved commands and reject mismatches in any recorded tick output."""
    root = Path(directory)
    communication = replay_communication(root) if (root / MANIFEST_FILE).exists() else None
    if (root / BLACKBOARD_MANIFEST_FILE).exists():
        blackboard = replay_blackboard(root)
        if communication is not None:
            validate_blackboard_links(blackboard, communication.messages)
    if (root / NEGOTIATION_MANIFEST_FILE).exists():
        replay_negotiations(root)
    if (root / PLAN_MANIFEST_FILE).exists():
        replay_plans(root)
    env = EarthquakeEnv(scenario=Scenario.load(root / "scenario.json"))
    for line in (root / "trace.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        result = env.step(record["actions"])
        actual = {"actions": record["actions"], **result.model_dump(mode="json")}
        if actual != record:
            raise ValueError(f"replay mismatch at tick {result.tick}")
    expected = json.loads((root / "final_state.json").read_text(encoding="utf-8"))
    if env.snapshot().model_dump(mode="json") != expected:
        raise ValueError("replay final state mismatch")
    expected_metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    if env.metrics.model_dump(mode="json") != expected_metrics:
        raise ValueError("replay metrics mismatch")
    return env
