"""Generate the 20 pinned Phase 5 scarce-resource simulator scenarios."""

import hashlib
import json
from pathlib import Path

from quakecoord.simulator.scenario import Scenario

ROOT = Path(__file__).parents[1]
SCENARIO_ROOT = ROOT / "scenarios/conflicts"
MANIFEST = ROOT / "benchmark/phase5-conflicts.json"


def conflict_scenario(index: int) -> Scenario:
    """Create a feasible two-task case where the first bid must lose on score."""
    offset = index % 4
    collapse = index < 10
    resource_type = "EXCAVATOR" if collapse else "FIRE_TRUCK"
    label = "excavator" if collapse else "fire-truck"
    first_people = 4 + offset
    best_people = 6 + offset
    first_deadline = 5 * first_people
    best_deadline = 4 * best_people
    incident_type = "COLLAPSE" if collapse else "FIRE"
    first_requirements = {resource_type: 1}
    best_requirements = {resource_type: 1}
    resources = [
        {"id": f"{label}-0", "type": resource_type, "location": "BASE", "capacity": 1},
        {"id": "ambulance-0", "type": "AMBULANCE", "location": "BASE", "capacity": 10},
        {"id": "ambulance-1", "type": "AMBULANCE", "location": "BASE", "capacity": 10},
    ]
    if collapse:
        first_requirements["RESCUE_TEAM"] = 1
        best_requirements["RESCUE_TEAM"] = 1
        resources.extend(
            [
                {
                    "id": "rescue-team-0",
                    "type": "RESCUE_TEAM",
                    "location": "BASE",
                    "capacity": 1,
                },
                {
                    "id": "rescue-team-1",
                    "type": "RESCUE_TEAM",
                    "location": "BASE",
                    "capacity": 1,
                },
            ]
        )
    return Scenario.model_validate(
        {
            "id": f"conflict-{label}-{index + 1:02d}",
            "seed": 5000 + index,
            "difficulty": "medium",
            "max_ticks": 60,
            "city": {
                "nodes": ["BASE", "FIRST", "BEST", "HOSPITAL"],
                "roads": [
                    {"source": "BASE", "target": "FIRST", "travel_time": 1},
                    {"source": "BASE", "target": "BEST", "travel_time": 1},
                    {"source": "FIRST", "target": "BEST", "travel_time": 1},
                    {"source": "FIRST", "target": "HOSPITAL", "travel_time": 1},
                    {"source": "BEST", "target": "HOSPITAL", "travel_time": 1},
                ],
            },
            "incidents": [
                {
                    "id": "incident-first",
                    "location": "FIRST",
                    "type": incident_type,
                    "severity": 5,
                    "trapped_people": first_people,
                    "injured_people": 0,
                    "required_resources": first_requirements,
                    "deadline": first_deadline,
                    "work_remaining": 8 + offset,
                },
                {
                    "id": "incident-best",
                    "location": "BEST",
                    "type": incident_type,
                    "severity": 4,
                    "trapped_people": best_people,
                    "injured_people": 0,
                    "required_resources": best_requirements,
                    "deadline": best_deadline,
                    "work_remaining": 1,
                },
            ],
            "resources": resources,
            "hospitals": [{"id": "H0", "location": "HOSPITAL", "capacity": 50}],
            "shelters": [],
            "events": [],
        }
    )


def main() -> None:
    """Write normalized fixtures and their byte hashes."""
    SCENARIO_ROOT.mkdir(parents=True, exist_ok=True)
    cases = []
    for index in range(20):
        scenario = conflict_scenario(index)
        path = SCENARIO_ROOT / f"{scenario.id}.json"
        scenario.save(path)
        cases.append(
            {
                "path": f"../scenarios/conflicts/{path.name}",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    MANIFEST.write_text(
        json.dumps({"version": "phase5-v1", "cases": cases}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
