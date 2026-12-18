"""Full fixed-suite integration and fault containment; mock results stay separate."""

import importlib.util
import json
from pathlib import Path

import pytest

from quakecoord.agents.single import SingleCommander
from quakecoord.baselines.heuristic import HeuristicCommander
from quakecoord.evaluation.benchmark import load_benchmark
from quakecoord.evaluation.experiments import run_experiments
from quakecoord.evaluation.metrics import summarize
from quakecoord.evaluation.runner import run_scenario
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.hospital import FacilityStatus
from quakecoord.simulator.replay import replay_run
from quakecoord.simulator.resource import ResourceStatus
from quakecoord.simulator.scenario import Scenario
from quakecoord.simulator.state import SimulationState
from quakecoord.tools.commander import CommanderTools

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("phase2_fakes", Path(__file__).with_name("fakes.py"))
FAKES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FAKES)
CASES = load_benchmark(ROOT / "benchmark/phase2.json")


def test_easy42_diagnostic_manifest_is_the_frozen_first_case() -> None:
    cases = load_benchmark(ROOT / "benchmark/easy42.json")
    assert len(cases) == 1 and cases[0].id == "easy-42"
    assert cases[0].model_dump() == CASES[0].model_dump()


@pytest.mark.parametrize("scenario", CASES, ids=lambda s: s.id)
def test_rule_and_mock_complete_all_twenty(scenario: Scenario, tmp_path: Path) -> None:
    rule = run_scenario(scenario, HeuristicCommander(), tmp_path / "rule")
    mock = run_scenario(
        scenario,
        SingleCommander(FAKES.ScriptedModel(), priority_only=False),
        tmp_path / "mock",
    )
    assert rule["status"] == "completed"
    assert mock["status"] == "completed"
    assert mock["system"] == "single_agent_mock"
    assert mock["total_tokens"] is None
    assert rule["tool_calls"] > 0 and mock["tool_calls"] > 0
    for field in (
        "rescue_rate",
        "casualty_rate",
        "treated_people",
        "fatalities",
        "total_completion_time",
    ):
        assert rule[field] == mock[field]
    assert replay_run(tmp_path / "rule").done
    assert replay_run(tmp_path / "mock").done
    assert not summarize([rule, mock])["phase2_accepted"]


@pytest.mark.parametrize("scenario", CASES, ids=lambda s: s.id)
def test_priority_only_model_completes_without_low_level_errors(
    scenario: Scenario, tmp_path: Path
) -> None:
    """Exercise the live-model contract without a provider or scripted action IDs."""
    row = run_scenario(
        scenario,
        SingleCommander(FAKES.PriorityModel(), max_rounds=2),
        tmp_path / scenario.id,
    )
    assert row["status"] == "completed"
    assert row["tool_errors"] == 0
    assert row["controller_errors"] == 0
    assert row["stopped_reason"] is None
    assert row["model_calls"] <= 1 + len({event.tick for event in scenario.events})
    assert row["automatic_priority_replans"] > 0
    assert replay_run(tmp_path / scenario.id).done


def test_priority_observation_is_full_current_but_columnar() -> None:
    """Reduce repeated prompt keys without hiding infrastructure from the baseline."""
    scenario = Scenario.load(ROOT / "scenarios/phase8/extreme/extreme-8342.json")
    tools = CommanderTools(EarthquakeEnv(scenario=scenario).snapshot())
    full = tools.observation()
    compact = tools.priority_observation()

    assert compact["tick"] == full["tick"]
    reconstructed_incidents = {
        row[0]: dict(zip(compact["incident_fields"], row, strict=True))
        for row in compact["incidents"]
    }
    assert reconstructed_incidents == full["incidents"]
    assert compact["city_nodes"] == full["city"]["nodes"]
    assert len(compact["roads"]) == len(full["city"]["roads"])
    assert len(compact["resources"]) == len(full["resources"])
    assert len(compact["hospitals"]) == len(full["hospitals"])
    assert compact["events"] == full["events"] == []
    assert len(json.dumps(compact, separators=(",", ":"))) < len(
        json.dumps(full, separators=(",", ":"))
    )


def expected_safe_progress(state: SimulationState) -> bool:
    """Independent test oracle for the actionability gate over a current snapshot."""
    active = [task for task in state.tasks.values() if task.active]
    if not active:
        return False
    covered_rescues = {
        task.incident_id for task in active if task.kind == "rescue" and task.incident_id
    }
    if any(
        (incident.trapped_people > 0 and incident.id not in covered_rescues)
        or incident.injured_people > incident.reserved_patients
        for incident in state.incidents.values()
    ):
        return False
    for task in active:
        resources = [state.resources[key] for key in task.resource_ids]
        if any(resource.status == ResourceStatus.BROKEN for resource in resources):
            return False
        if any(
            resource.edge_remaining == 0
            and resource.route
            and state.city.road(resource.location, resource.route[0]).status == "BLOCKED"
            for resource in resources
        ):
            return False
        if task.kind == "transport":
            hospital = state.hospitals[task.hospital_id]
            if not task.bed_reserved or hospital.status != "OPEN":
                return False
    return True


@pytest.mark.parametrize("scenario", CASES, ids=lambda s: s.id)
def test_actionability_contract_on_every_tick_of_all_frozen_cases(scenario: Scenario) -> None:
    """Prevent a final-outcome-only test from missing incorrect decision wake-ups."""
    from quakecoord.simulator.environment import EarthquakeEnv

    env = EarthquakeEnv(scenario=scenario)
    rule = HeuristicCommander()
    while not env.done:
        state = env.snapshot()
        tools = CommanderTools(state)
        observation = tools.observation()
        active_rescues = {
            task.incident_id: task.id
            for task in state.tasks.values()
            if task.active and task.kind == "rescue" and task.incident_id
        }
        for incident_id, incident in state.incidents.items():
            derived = observation["incidents"][incident_id]
            physical_need = bool(
                incident.trapped_people and incident.work_remaining and incident.required_resources
            )
            assert derived["rescue_needed"] is physical_need
            assert derived["rescue_actionable"] is (
                physical_need and incident_id not in active_rescues
            )
            assert derived["active_rescue_task_id"] == active_rescues.get(incident_id)
            assert derived["transportable_patients"] == (
                incident.injured_people - incident.reserved_patients
            )
        assert SingleCommander._only_safe_progress_remains(state) is expected_safe_progress(state)

        rule.decide(tools)
        result = env.step(tools.actions())
        assert all(action.accepted for action in result.action_results)


def test_single_handles_bad_call_then_recovers(scenario: Scenario, tmp_path: Path) -> None:
    row = run_scenario(
        scenario,
        SingleCommander(FAKES.ScriptedModel(invalid_first=True), priority_only=False),
        tmp_path,
    )
    assert row["status"] == "degraded"
    assert row["tool_errors"] == 1
    assert row["treated_people"] == 3 and row["casualty_rate"] == 0


def test_priority_model_cannot_silently_replace_dispatch_with_text(
    scenario: Scenario, tmp_path: Path
) -> None:
    from quakecoord.agents.model import ModelReply

    class TextOnlyModel(FAKES.PriorityModel):
        def complete(self, messages, tools):
            self.receipts.append(FAKES.RequestReceipt(status="success"))
            return ModelReply(content="I would wait.")

    row = run_scenario(scenario, SingleCommander(TextOnlyModel()), tmp_path)
    assert row["status"] == "degraded"
    assert row["stopped_reason"] == "missing_priority_dispatch"
    assert row["model_calls"] == 3
    assert row["controller_errors"] == 3


def test_failed_task_replans_when_resource_later_reaches_a_node(scenario: Scenario) -> None:
    """A mid-edge task cannot be repaired yet, but its node arrival must change the gate."""
    env = EarthquakeEnv(scenario=scenario)
    setup = CommanderTools(env.snapshot())
    assert setup.call(
        "dispatch",
        {
            "actions": [
                {
                    "kind": "transport",
                    "incident_id": "I",
                    "resource_id": "M",
                    "hospital_id": "H2",
                    "patients": 1,
                }
            ],
            "end_turn": True,
        },
    )["ok"]
    failed_in_edge = setup.view()
    failed_in_edge.resources["M"].edge_remaining = 1
    failed_in_edge.hospitals["H2"].status = FacilityStatus.FAILED

    model = FAKES.PriorityModel()
    agent = SingleCommander(model)
    first = CommanderTools(failed_in_edge)
    agent.decide(first)
    assert len(model.receipts) == 1
    assert not any(action.kind == "cancel" for action in first.actions())

    reached_node = first.view()
    reached_node.resources["M"].edge_remaining = 0
    second = CommanderTools(reached_node)
    agent.decide(second)
    assert len(model.receipts) == 1
    assert agent.automatic_priority_replans == 1
    assert any(action.kind == "cancel" for action in second.actions())


def test_controller_failure_contained(scenario: Scenario, tmp_path: Path) -> None:
    class Broken(HeuristicCommander):
        def decide(self, tools):
            raise TimeoutError("should not appear in result")

    row = run_scenario(scenario, Broken(), tmp_path)
    assert row["status"] == "degraded"
    assert row["controller_errors"] > 0
    assert row["casualty_rate"] == 1
    assert "should not appear" not in (tmp_path / "controller.json").read_text()


def test_missing_model_saved_not_fabricated(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("QUAKECOORD_LLM_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    summary = run_experiments(ROOT / "benchmark/phase2.json", tmp_path, ["single_llm"])
    rows = json.loads((tmp_path / "evaluation_results.json").read_text())
    assert len(rows) == 20 and all(row["status"] == "not_run" for row in rows)
    assert not summary["phase2_accepted"] and summary["live_llm_valid_runs"] == 0
    assert (tmp_path / "evaluation_results.csv").is_file()
    assert all("rescue_rate" not in row for row in rows)
    with pytest.raises(ValueError, match="empty"):
        run_experiments(ROOT / "benchmark/phase2.json", tmp_path, ["single_llm"])


def test_manifest_hash_guard(tmp_path: Path) -> None:
    data = json.loads((ROOT / "benchmark/phase2.json").read_text())
    data["cases"] = [{"path": str(ROOT / "examples/rescue_transport.json"), "sha256": "bad"}]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="hash"):
        load_benchmark(manifest)


@pytest.mark.parametrize("failure", ["timeout", "round_budget", "tool_budget"])
def test_single_failure_is_observable_and_cannot_pass_live_gate(
    scenario: Scenario, tmp_path: Path, failure: str
) -> None:
    from quakecoord.agents.model import ModelError

    class TimeoutModel(FAKES.ScriptedModel):
        def complete(self, messages, tools):
            raise ModelError("provider_transport_error")

    class BudgetModel(FAKES.ScriptedModel):
        def __init__(self, calls):
            super().__init__()
            self.calls = calls

        def complete(self, messages, tools):
            self.receipts.append(FAKES.RequestReceipt(status="success"))
            return self._reply([("get_incidents", "{}") for _ in range(self.calls)])

    model = (
        TimeoutModel()
        if failure == "timeout"
        else BudgetModel(1 if failure == "round_budget" else 2)
    )
    agent = SingleCommander(
        model,
        max_rounds=1 if failure == "round_budget" else 6,
        max_tool_calls=1 if failure == "tool_budget" else 64,
    )
    row = run_scenario(scenario, agent, tmp_path)
    assert row["status"] == "degraded" and row["controller_errors"] > 0
    assert replay_run(tmp_path).done
    assert not summarize([row])["phase2_accepted"]


@pytest.mark.parametrize("line_ending", [b"\n", b"\r\n"])
def test_all_pinned_fixtures_accept_cross_platform_line_endings(tmp_path, line_ending):
    source = ROOT / "benchmark/phase2.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    for case in manifest["cases"]:
        original = source.parent / case["path"]
        raw = original.read_bytes().replace(b"\r\n", b"\n")
        copied = tmp_path / original.name
        copied.write_bytes(raw.replace(b"\n", line_ending))
        case["path"] = copied.name
    target = tmp_path / "manifest.json"
    target.write_bytes(json.dumps(manifest, indent=2).encode().replace(b"\n", line_ending))
    loaded = load_benchmark(target)
    assert [s.model_dump() for s in loaded] == [s.model_dump() for s in CASES]


def test_crlf_normalization_still_rejects_changed_scenario(tmp_path):
    source = ROOT / "benchmark/phase2.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    case = manifest["cases"][0]
    raw = (source.parent / case["path"]).read_bytes().replace(b"\r\n", b"\n")
    assert b'"seed": 42' in raw
    raw = raw.replace(b'"seed": 42', b'"seed": 999').replace(b"\n", b"\r\n")
    (tmp_path / "changed.json").write_bytes(raw)
    case["path"] = "changed.json"
    manifest["cases"] = [case]
    target = tmp_path / "manifest.json"
    target.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch: changed.json"):
        load_benchmark(target)
