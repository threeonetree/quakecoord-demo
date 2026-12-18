"""Regressions derived from the user's failed live run, never labelled live evidence."""

import json
from pathlib import Path

import httpx
import pytest

from quakecoord.agents.http_model import HTTPChatModel
from quakecoord.agents.llm_config import LLMSettings
from quakecoord.agents.model import ModelError
from quakecoord.agents.single import SingleCommander
from quakecoord.evaluation.experiments import run_experiments
from quakecoord.evaluation.runner import run_scenario
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.replay import replay_run
from quakecoord.simulator.scenario import Scenario
from quakecoord.tools.commander import CommanderTools

ROOT = Path(__file__).resolve().parents[2]


def settings():
    return LLMSettings(base_url="https://example.invalid/v1", model="test", api_key="test-secret")


def test_actual_encoded_actions_can_be_dispatched_without_weakening_constraints():
    records = json.loads(
        Path(__file__).with_name("fixtures").joinpath("user_encoded_actions.json").read_text()
    )
    scenario = Scenario.load(ROOT / "scenarios/easy/easy-42.json")
    env = EarthquakeEnv(scenario=scenario)
    tools = CommanderTools(env.snapshot())
    for record in records[:3]:
        original = record["arguments"]
        allocation = tools.call("allocate_resource", original)
        assert allocation["ok"]
        assert allocation["normalizations"] == ["action_json_string"]
        assert tools.records[-1]["arguments"] == original
        assert tools.call("dispatch", {"allocation_id": allocation["allocation_id"]})["ok"]
    # The exact repeated resource reservation still fails.
    assert not tools.call("allocate_resource", records[0]["arguments"])["ok"]
    results = env.step(tools.actions()).action_results
    assert len(results) == 3 and all(r.accepted for r in results)
    env.check_invariants()


@pytest.mark.parametrize(
    "encoded",
    [
        "not-json",
        "[]",
        "null",
        '"still a string"',
        '{"kind":"rescue","incident_id":"I","resource_ids":["R","E"],"extra":1}',
    ],
)
def test_encoded_action_is_not_a_validation_bypass(scenario, encoded):
    tools = CommanderTools(EarthquakeEnv(scenario=scenario).snapshot())
    result = tools.call("allocate_resource", {"action": encoded})
    assert result["code"] == "invalid_tool_arguments"
    assert tools.actions() == []


def test_403_stops_scenario_requests_and_preserves_replay(scenario, tmp_path):
    requests = []

    def forbidden(request):
        requests.append(request)
        return httpx.Response(
            403,
            json={
                "error": {
                    "code": "AllocationQuota.FreeTierOnly",
                    "message": "secret body must not be recorded",
                }
            },
        )

    client = HTTPChatModel(settings(), httpx.MockTransport(forbidden))
    agent = SingleCommander(client)
    row = run_scenario(scenario, agent, tmp_path)
    assert row["status"] == "degraded" and row["stopped_reason"] == "http_403"
    assert row["model_calls"] == 1 and len(requests) == 1
    assert row["controller_errors"] == 1
    assert client.receipts[0].provider_error_code == "AllocationQuota.FreeTierOnly"
    with pytest.raises(ModelError) as error:
        client.complete([], [])
    assert error.value.fatal and len(requests) == 1
    assert "secret body" not in (tmp_path / "controller.json").read_text()
    assert replay_run(tmp_path).done
    client.close()


def test_403_stops_later_scenarios_in_suite(tmp_path, monkeypatch):
    requests = []
    actual = HTTPChatModel

    def factory(cfg):
        def forbidden(request):
            requests.append(request)
            return httpx.Response(403, json={"error": {"code": "AccessDenied"}})

        return actual(cfg, httpx.MockTransport(forbidden))

    monkeypatch.setattr("quakecoord.agents.http_model.HTTPChatModel", factory)
    summary = run_experiments(
        ROOT / "benchmark/phase2.json", tmp_path, ["single_llm"], llm_settings=settings()
    )
    rows = json.loads((tmp_path / "evaluation_results.json").read_text())
    assert len(requests) == 1
    assert rows[0]["stopped_reason"] == "http_403"
    assert all(r["status"] == "not_run" for r in rows[1:])
    assert all("suite_stopped_after" in r["reason"] for r in rows[1:])
    assert not summary["requested_runs_complete"] and not summary["phase2_accepted"]


def test_repeated_transport_failure_is_bounded(scenario, tmp_path, monkeypatch):
    requests = []
    monkeypatch.setattr("quakecoord.agents.http_model.time.sleep", lambda _: None)

    def timeout(request):
        requests.append(request)
        raise httpx.ReadTimeout("not logged", request=request)

    client = HTTPChatModel(settings(), httpx.MockTransport(timeout))
    row = run_scenario(scenario, SingleCommander(client), tmp_path)
    assert row["stopped_reason"] == "provider_transport_error"
    assert row["controller_errors"] == 3 and len(requests) == 6
    client.close()


def test_provider_error_body_cannot_echo_credential():
    client = HTTPChatModel(
        settings(),
        httpx.MockTransport(
            lambda _: httpx.Response(
                403, json={"error": {"code": "test-secret", "message": "test-secret"}}
            )
        ),
    )
    with pytest.raises(ModelError):
        client.complete([], [])
    assert client.receipts[0].provider_error_code is None
    assert "test-secret" not in client.receipts[0].model_dump_json()
    client.close()
