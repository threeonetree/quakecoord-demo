"""Phase 10 fault recovery, live-adapter retry and acceptance tests."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from quakecoord.agents.http_model import HTTPChatModel
from quakecoord.agents.llm_config import LLMSettings
from quakecoord.agents.model import ModelError
from quakecoord.evaluation.benchmark import load_benchmark
from quakecoord.evaluation.robustness import run_robustness, summarize_robustness
from quakecoord.evaluation.runner import run_scenario
from quakecoord.reliability import (
    FaultPlan,
    FaultSpec,
    FaultType,
    RecoveryOutcome,
    ResilientController,
)
from quakecoord.reliability.faults import replay_fault_timeline
from quakecoord.workflows.graph import MultiAgentController

ROOT = Path(__file__).parents[2]


def _plan(fault_type: FaultType, retry_limit: int = 1) -> FaultPlan:
    return FaultPlan(
        plan_id=f"FP-test-{fault_type.value.lower().replace('_', '-')}",
        faults=(
            FaultSpec(
                fault_id="F000001",
                type=fault_type,
                trigger_tick=0,
                component="dispatch" if fault_type == FaultType.TOOL_FAILURE else "control-plane",
                retry_limit=retry_limit,
            ),
        ),
    )


def test_fault_plan_rejects_duplicate_ids() -> None:
    fault = FaultSpec(
        fault_id="F000001",
        type=FaultType.MESSAGE_LOSS,
        trigger_tick=0,
        component="message_bus",
    )
    with pytest.raises(ValidationError, match="unique"):
        FaultPlan(plan_id="FP-duplicate", faults=(fault, fault))


@pytest.mark.parametrize("fault_type", list(FaultType))
def test_each_fault_is_contained_recovered_and_replayable(
    fault_type: FaultType, tmp_path: Path
) -> None:
    scenario = load_benchmark(ROOT / "benchmark/phase3-dependencies.json")[0]
    controller = ResilientController(MultiAgentController(), _plan(fault_type))
    row = run_scenario(scenario, controller, tmp_path / fault_type.value.lower())

    assert row["status"] == "completed"
    assert row["injected_faults"] == row["recovered_faults"] == 1
    assert row["unrecovered_faults"] == 0
    assert row["resilience_success"] is True
    assert row["fault_replay_valid"] is True
    assert row["execution_rejections"] == 0
    assert row["duplicate_resource_allocations"] == 0
    assert row["treated_people"] == 3 and row["fatalities"] == 0
    audits = replay_fault_timeline(tmp_path / fault_type.value.lower())
    assert audits[0].type == fault_type
    assert audits[0].outcome == RecoveryOutcome.RECOVERED


def test_zero_retry_uses_explicit_safe_degradation(tmp_path: Path) -> None:
    scenario = load_benchmark(ROOT / "benchmark/phase3-dependencies.json")[0]
    controller = ResilientController(
        MultiAgentController(), _plan(FaultType.AGENT_TIMEOUT, retry_limit=0)
    )
    row = run_scenario(scenario, controller, tmp_path)

    assert row["status"] == "completed"
    assert row["safe_degradations"] == 1
    assert row["recovered_faults"] == row["unrecovered_faults"] == 0
    assert row["resilience_success"] is True


def _model_settings(**overrides) -> LLMSettings:
    return LLMSettings(
        base_url="https://example.invalid/v1",
        model="test-model",
        api_key="test-secret",
        **overrides,
    )


def _valid_model_body() -> dict:
    return {
        "model": "test-model-snapshot",
        "choices": [{"message": {"role": "assistant", "content": "safe", "tool_calls": []}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1},
    }


def test_http_adapter_retries_invalid_model_output_once(monkeypatch) -> None:
    monkeypatch.setattr("quakecoord.agents.http_model.time.sleep", lambda _: None)
    responses = iter([{"choices": []}, _valid_model_body()])
    client = HTTPChatModel(
        _model_settings(max_retries=1),
        httpx.MockTransport(lambda _: httpx.Response(200, json=next(responses))),
    )
    reply = client.complete([], [])

    assert reply.content == "safe"
    assert [receipt.status for receipt in client.receipts] == [
        "invalid_model_output",
        "success",
    ]
    assert client.recovery_events == [
        {"type": "INVALID_MODEL_OUTPUT", "attempt": 1, "outcome": "recovered"}
    ]
    assert client.metadata()["invalid_output_recoveries"] == 1
    client.close()


def test_persistent_invalid_model_output_is_bounded_and_sanitized(monkeypatch) -> None:
    monkeypatch.setattr("quakecoord.agents.http_model.time.sleep", lambda _: None)
    client = HTTPChatModel(
        _model_settings(max_retries=1),
        httpx.MockTransport(lambda _: httpx.Response(200, json={"secret": "must-not-escape"})),
    )
    with pytest.raises(ModelError, match="invalid_model_output") as error:
        client.complete([], [])
    assert len(client.receipts) == 2
    assert "must-not-escape" not in str(error.value)
    client.close()


def test_phase10_acceptance_requires_all_categories_and_eighty_percent() -> None:
    rows = []
    for fault_type in FaultType:
        for index in range(5):
            rows.append(
                {
                    "fault_type": fault_type.value,
                    "status": "completed",
                    "injected_faults": 1,
                    "unrecovered_faults": 0,
                    "fault_replay_valid": True,
                    "execution_rejections": 0,
                    "duplicate_resource_allocations": 0,
                    "post_replan_duplicate_allocations": 0,
                    "rescue_rate": 1.0,
                    "casualty_rate": 0.0,
                    "case": index,
                }
            )
    summary = summarize_robustness(rows, 5)
    assert summary["phase10_accepted"] is True
    assert summary["phase10_recovery_rate"] == 1.0

    for row in rows[:7]:
        row["unrecovered_faults"] = 1
    assert summarize_robustness(rows, 5)["phase10_accepted"] is False


def test_fault_trace_tampering_is_detected(tmp_path: Path) -> None:
    scenario = load_benchmark(ROOT / "benchmark/phase3-dependencies.json")[0]
    run_scenario(
        scenario,
        ResilientController(MultiAgentController(), _plan(FaultType.WRONG_OBSERVATION)),
        tmp_path,
    )
    manifest = json.loads((tmp_path / "faults.manifest.json").read_text())
    manifest["sha256"] = "0" * 64
    (tmp_path / "faults.manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="hash"):
        replay_fault_timeline(tmp_path)


def test_robustness_runner_writes_complete_checkpointed_evidence(
    monkeypatch, tmp_path: Path
) -> None:
    def fake_run_scenario(scenario, controller, output):
        assert isinstance(controller, ResilientController)
        return {
            "scenario_id": scenario.id,
            "status": "completed",
            "injected_faults": 1,
            "unrecovered_faults": 0,
            "fault_replay_valid": True,
            "execution_rejections": 0,
            "duplicate_resource_allocations": 0,
            "post_replan_duplicate_allocations": 0,
            "rescue_rate": 1.0,
            "casualty_rate": 0.0,
            "output": str(output),
        }

    monkeypatch.setattr("quakecoord.evaluation.robustness.run_scenario", fake_run_scenario)
    output = tmp_path / "evidence"
    summary = run_robustness(ROOT / "benchmark/phase8.json", output)

    assert summary["phase10_accepted"] is True
    assert summary["phase10_fault_cases"] == 30
    assert len(json.loads((output / "robustness_results.json").read_text())) == 30
    assert "Acceptance: **PASS**" in (output / "summary.md").read_text()
    assert (output / "robustness_results.csv").is_file()
    assert (output / "phase10_fault_summary.csv").is_file()

    with pytest.raises(ValueError, match="at least five"):
        run_robustness(ROOT / "benchmark/phase8.json", tmp_path / "small", 4)
    with pytest.raises(ValueError, match="must be empty"):
        run_robustness(ROOT / "benchmark/phase8.json", output)
