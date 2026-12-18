"""Generate the pinned 100-scenario Phase 8 benchmark and difficulty shards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from quakecoord.simulator.city_map import RoadStatus
from quakecoord.simulator.events import AftershockEvent, RoadEvent
from quakecoord.simulator.scenario import Difficulty, generate_scenario

ROOT = Path(__file__).parents[1]
SCENARIO_ROOT = ROOT / "scenarios" / "phase8"
BENCHMARK_ROOT = ROOT / "benchmark"
DIFFICULTIES: tuple[Difficulty, ...] = ("easy", "medium", "hard", "extreme")
BASE_SEED = 8042
PER_DIFFICULTY = 25


def _manifest(cases: list[dict[str, str]], scope: str) -> dict[str, object]:
    return {
        "version": "phase8-v1",
        "scope": scope,
        "generator": "quakecoord.simulator.scenario.generate_scenario",
        "base_seed": BASE_SEED,
        "per_difficulty": PER_DIFFICULTY,
        "cases": cases,
    }


def _make_dynamic_events_effective(scenario: Any) -> None:
    """Prevent scheduled road failures from becoming undetectable no-op events."""
    for event in scenario.events:
        edges: list[tuple[str, str]] = []
        if isinstance(event, RoadEvent) and event.status == RoadStatus.BLOCKED:
            edges.append((event.source, event.target))
        elif isinstance(event, AftershockEvent):
            edges.extend(event.blocked_roads)
        for source, target in edges:
            scenario.city.road(source, target).status = RoadStatus.OPEN


def main() -> None:
    """Write realized fixtures first, then hash their normalized repository bytes."""
    all_cases: list[dict[str, str]] = []
    by_difficulty: dict[str, list[dict[str, str]]] = {}
    for offset, difficulty in enumerate(DIFFICULTIES):
        cases = []
        for index in range(PER_DIFFICULTY):
            seed = BASE_SEED + offset * 100 + index
            scenario = generate_scenario(seed, difficulty)
            _make_dynamic_events_effective(scenario)
            fixture = SCENARIO_ROOT / difficulty / f"{scenario.id}.json"
            scenario.save(fixture)
            digest = hashlib.sha256(fixture.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            case = {
                "path": (Path("..") / fixture.relative_to(ROOT)).as_posix(),
                "sha256": digest,
            }
            cases.append(case)
            all_cases.append(case)
        by_difficulty[difficulty] = cases

    (BENCHMARK_ROOT / "phase8.json").write_text(
        json.dumps(_manifest(all_cases, "all"), indent=2) + "\n", encoding="utf-8"
    )
    for difficulty, cases in by_difficulty.items():
        (BENCHMARK_ROOT / f"phase8-{difficulty}.json").write_text(
            json.dumps(_manifest(cases, difficulty), indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
