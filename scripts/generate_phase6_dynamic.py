"""Generate 30 pinned Phase 6 dynamic-event and replanning scenarios."""

import hashlib
import json
from pathlib import Path

from quakecoord.simulator.scenario import Scenario

ROOT = Path(__file__).parents[1]
SCENARIO_ROOT = ROOT / "scenarios/dynamic"
MANIFEST = ROOT / "benchmark/phase6-dynamic.json"


def _base_payload(case_id: str, index: int, *, support: bool = False) -> dict:
    requirements = {"RESCUE_TEAM": 1}
    resources = [
        {"id": "rescue-team-0", "type": "RESCUE_TEAM", "location": "BASE"},
        {"id": "rescue-team-1", "type": "RESCUE_TEAM", "location": "BASE"},
        {"id": "ambulance-0", "type": "AMBULANCE", "location": "BASE", "capacity": 4},
        {"id": "ambulance-1", "type": "AMBULANCE", "location": "BASE", "capacity": 4},
    ]
    if support:
        requirements["EXCAVATOR"] = 1
        resources.extend(
            [
                {"id": "excavator-0", "type": "EXCAVATOR", "location": "BASE"},
                {"id": "excavator-1", "type": "EXCAVATOR", "location": "BASE"},
            ]
        )
    return {
        "id": case_id,
        "seed": 6000 + index,
        "difficulty": "hard",
        "max_ticks": 55,
        "city": {
            "nodes": ["BASE", "A", "B", "C", "D", "H0N", "H1N"],
            "roads": [
                {"source": "BASE", "target": "A", "travel_time": 1},
                {"source": "A", "target": "B", "travel_time": 1},
                {"source": "B", "target": "C", "travel_time": 1},
                {"source": "A", "target": "D", "travel_time": 1},
                {"source": "D", "target": "C", "travel_time": 1},
                {"source": "C", "target": "H0N", "travel_time": 1},
                {"source": "C", "target": "H1N", "travel_time": 2},
                {"source": "H0N", "target": "H1N", "travel_time": 1},
            ],
        },
        "incidents": [
            {
                "id": "I-main",
                "location": "C",
                "type": "COLLAPSE",
                "severity": 5,
                "trapped_people": 2 + index % 2,
                "injured_people": 3,
                "required_resources": requirements,
                "deadline": 45,
                "work_remaining": 4 + index % 2,
            }
        ],
        "resources": resources,
        "hospitals": [
            {"id": "H0", "location": "H0N", "capacity": 20},
            {"id": "H1", "location": "H1N", "capacity": 20},
        ],
        "shelters": [],
        "events": [],
    }


def dynamic_scenario(category: str, index: int) -> Scenario:
    """Build one feasible case with a deterministic initially assigned target."""
    case_id = f"dynamic-{category}-{index + 1:02d}"
    payload = _base_payload(
        case_id,
        index
        + {"road": 0, "hospital": 10, "resource": 15, "aftershock": 20, "compound": 25}[category],
        support=category == "aftershock",
    )
    if category == "road":
        payload["events"] = [
            {
                "id": "E-road",
                "kind": "road",
                "tick": 1,
                "source": "A",
                "target": "B",
                "status": "BLOCKED",
            }
        ]
    elif category == "hospital":
        payload["events"] = [
            {
                "id": "E-hospital",
                "kind": "hospital",
                "tick": 1,
                "hospital_id": "H0",
                "capacity": 0,
                "status": "FAILED",
            }
        ]
    elif category == "resource":
        payload["events"] = [
            {
                "id": "E-resource",
                "kind": "resource",
                "tick": 1,
                "resource_id": "rescue-team-0",
                "broken": True,
            }
        ]
    elif category == "aftershock":
        payload["events"] = [
            {
                "id": "E-aftershock",
                "kind": "aftershock",
                "tick": 1,
                "blocked_roads": [["A", "B"]],
                "hospital_capacities": {"H0": 0},
                "broken_resources": ["excavator-0"],
            }
        ]
    else:
        payload["events"] = [
            {
                "id": "E-road",
                "kind": "road",
                "tick": 1,
                "source": "A",
                "target": "B",
                "status": "BLOCKED",
            },
            {
                "id": "E-hospital",
                "kind": "hospital",
                "tick": 3,
                "hospital_id": "H0",
                "capacity": 0,
                "status": "FAILED",
            },
            {
                "id": "E-resource",
                "kind": "resource",
                "tick": 5,
                "resource_id": "rescue-team-0",
                "broken": True,
            },
            {
                "id": "E-new",
                "kind": "new_incident",
                "tick": 5,
                "incident": {
                    "id": "I-new",
                    "location": "D",
                    "type": "MEDICAL",
                    "severity": 4,
                    "injured_people": 1,
                    "deadline": 48,
                    "work_remaining": 0,
                },
            },
        ]
    return Scenario.model_validate(payload)


def main() -> None:
    """Write canonical fixtures and a content-addressed benchmark manifest."""
    SCENARIO_ROOT.mkdir(parents=True, exist_ok=True)
    cases = []
    counts = {"road": 10, "hospital": 5, "resource": 5, "aftershock": 5, "compound": 5}
    for category, count in counts.items():
        for index in range(count):
            scenario = dynamic_scenario(category, index)
            path = SCENARIO_ROOT / f"{scenario.id}.json"
            scenario.save(path)
            cases.append(
                {
                    "path": f"../scenarios/dynamic/{path.name}",
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    MANIFEST.write_text(
        json.dumps({"version": "phase6-v1", "cases": cases}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
