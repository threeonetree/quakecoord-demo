"""Twenty fixed scenarios plus bounded mixed-action invariant stress tests."""

import json
import random
from pathlib import Path

import pytest

from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.scenario import Scenario, generate_scenario, generate_suite

CASES = [
    (difficulty, 42 + level * 100 + idx)
    for level, difficulty in enumerate(["easy", "medium", "hard", "extreme"])
    for idx in range(5)
]


@pytest.mark.parametrize("difficulty,seed", CASES)
def test_twenty_fixed_scenarios_reproducible_without_llm(difficulty: str, seed: int) -> None:
    path = (
        Path(__file__).resolve().parents[2] / "scenarios" / difficulty / f"{difficulty}-{seed}.json"
    )
    scenario = Scenario.load(path)
    assert scenario == generate_scenario(seed, difficulty)
    a, b = EarthquakeEnv(scenario=scenario), EarthquakeEnv(scenario=scenario)
    while not a.done:
        assert a.step([]) == b.step([])
        assert a.tick <= scenario.max_ticks
    assert b.done and a.snapshot() == b.snapshot()
    assert a.trace() == b.trace()
    assert a.metrics.total_people == a.metrics.fatalities


@pytest.mark.parametrize("difficulty,seed", CASES)
def test_mixed_action_stress_preserves_invariants(difficulty: str, seed: int) -> None:
    env = EarthquakeEnv(seed=seed, difficulty=difficulty)
    twin = EarthquakeEnv(seed=seed, difficulty=difficulty)
    rng = random.Random(seed)
    while not env.done:
        snapshot = env.snapshot()
        incident = rng.choice(list(snapshot.incidents.values()))
        resource = rng.choice(list(snapshot.resources.values()))
        hospital = rng.choice(list(snapshot.hospitals.values()))
        kind = rng.choice(["move", "rescue", "transport", "cancel", "reroute"])
        if kind == "move":
            action = {
                "kind": kind,
                "resource_id": resource.id,
                "destination": rng.choice(snapshot.city.nodes),
            }
        elif kind == "rescue":
            ids = []
            for resource_type in incident.required_resources:
                ids.extend(
                    r.id
                    for r in list(snapshot.resources.values())
                    if r.type == resource_type and r.status == "AVAILABLE"
                )
            action = {"kind": kind, "incident_id": incident.id, "resource_ids": ids}
        elif kind == "transport":
            action = {
                "kind": kind,
                "incident_id": incident.id,
                "resource_id": resource.id,
                "hospital_id": hospital.id,
                "patients": 1,
            }
        else:
            action = {"kind": kind, "task_id": rng.choice(list(snapshot.tasks) or ["missing"])}
            if kind == "reroute":
                action["hospital_id"] = hospital.id
        assert env.step([action, action]) == twin.step([action, action])
        # Repeated identical commands never duplicate ownership.
        env.check_invariants()
    assert env.snapshot() == twin.snapshot()
    assert env.trace() == twin.trace()
    assert env.tick <= 120
    assert 0 <= (env.metrics.resource_utilization or 0) <= 1


def test_suite_generator_count_and_roundtrip(tmp_path: Path) -> None:
    paths = generate_suite(tmp_path)
    assert len(paths) == 20
    assert len({Scenario.load(p).id for p in paths}) == 20
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest["scenarios"]) == 20
    with pytest.raises(ValueError):
        generate_suite(tmp_path, per_difficulty=0)
