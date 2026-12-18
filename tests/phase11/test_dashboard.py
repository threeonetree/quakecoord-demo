"""Phase 11 dashboard runtime, manual event and rendering acceptance tests."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from quakecoord.coordination.message import MessageType
from quakecoord.evaluation.benchmark import load_benchmark
from quakecoord.frontend.models import DashboardFrame
from quakecoord.frontend.rendering import render_city_svg
from quakecoord.frontend.runtime import (
    DashboardSession,
    load_selected_scenario,
    scenario_catalog,
)

ROOT = Path(__file__).parents[2]
PHASE8 = ROOT / "benchmark/phase8.json"
DEPENDENCIES = ROOT / "benchmark/phase3-dependencies.json"


def test_catalog_exposes_all_frozen_scenarios_without_mutable_state() -> None:
    catalog = scenario_catalog(PHASE8)

    assert len(catalog) == 100
    assert {item.difficulty for item in catalog} == {"easy", "medium", "hard", "extreme"}
    selected = load_selected_scenario(PHASE8, catalog[0].id)
    selected.incidents.clear()
    assert load_selected_scenario(PHASE8, catalog[0].id).incidents
    with pytest.raises(ValueError, match="unknown"):
        load_selected_scenario(PHASE8, "not-a-scenario")


@pytest.mark.parametrize("strategy", ["centralized", "blackboard"])
def test_dashboard_runs_both_coordination_strategies_to_completion(strategy: str) -> None:
    scenario = load_benchmark(DEPENDENCIES)[0]
    session = DashboardSession(scenario, strategy)
    final = session.run_to_completion()

    assert final.done is True
    assert final.termination_reason == "all_incidents_terminal"
    assert final.metrics.treated_people == 3
    assert final.metrics.fatalities == 0
    assert len(session.frames) == final.tick + 1
    assert final.message_count > 0
    assert all(agent.status == "COMPLETED" for agent in final.agents)
    assert session.controller.metadata()["observation_mode"] == "partial"


def test_manual_aftershock_is_visible_and_automatically_replanned() -> None:
    scenario = load_benchmark(DEPENDENCIES)[0]
    session = DashboardSession(scenario)
    event = session.inject_aftershock()

    assert event.tick == 1
    session.step()
    detected = session.step()

    assert any(item.id == event.id and item.source == "MANUAL" for item in detected.events)
    assert detected.replan_count >= 1
    assert detected.current_plan is not None
    assert detected.current_plan.version >= 2
    message_types = {message.type for message in session.controller.message_trace}
    assert MessageType.ALERT in message_types
    assert MessageType.REPLAN in message_types
    assert any(road.status == "BLOCKED" for road in detected.roads)


def test_frames_are_historical_and_city_svg_encodes_operational_state() -> None:
    session = DashboardSession(load_benchmark(DEPENDENCIES)[0])
    initial = session.current_frame
    session.inject_aftershock()
    session.step()
    latest = session.current_frame

    assert initial.tick == 0
    assert not initial.events
    assert latest.tick == 1
    svg = render_city_svg(latest)
    assert svg.startswith("<svg")
    assert "Earthquake response city map" in svg
    assert "BLOCKED" in svg
    assert "resources" in svg
    with pytest.raises(ValueError, match="too small"):
        render_city_svg(latest, width=200)


def test_dashboard_frame_tables_and_export_are_json_portable() -> None:
    session = DashboardSession(load_benchmark(DEPENDENCIES)[1], "blackboard")
    session.step()
    frame: DashboardFrame = session.current_frame

    assert frame.table("resources")
    with pytest.raises(ValueError, match="tuple"):
        frame.table("tick")
    payload = session.export_trace()
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)

    assert decoded["schema_version"] == "phase11-v1"
    assert decoded["strategy"] == "blackboard"
    assert decoded["frames"][-1]["tick"] == 1
    assert decoded["communication"]
    assert decoded["plans"]


def test_aftershock_cannot_be_injected_after_termination() -> None:
    session = DashboardSession(load_benchmark(DEPENDENCIES)[0])
    session.run_to_completion()

    with pytest.raises(ValueError, match="after termination"):
        session.inject_aftershock()


def test_dashboard_contains_one_controller_failure_and_keeps_simulator_running(monkeypatch) -> None:
    session = DashboardSession(load_benchmark(DEPENDENCIES)[0])

    def fail_once(_gateway) -> None:
        raise RuntimeError("private diagnostic must not escape")

    monkeypatch.setattr(session.controller, "decide", fail_once)
    frame = session.step()

    assert frame.tick == 1
    assert frame.controller_errors == 1
    assert session.errors == [
        {"tick": 0, "code": "controller_error", "exception_type": "RuntimeError"}
    ]
    assert "private diagnostic" not in json.dumps(session.export_trace())


def test_repository_streamlit_entrypoint_imports_without_starting_server() -> None:
    path = ROOT / "frontend/app.py"
    spec = importlib.util.spec_from_file_location("quakecoord_dashboard_entrypoint", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert callable(module.render_app)


def test_streamlit_dashboard_renders_and_manual_aftershock_replans() -> None:
    app = AppTest.from_file(str(ROOT / "frontend/app.py"), default_timeout=20).run()
    assert not app.exception
    assert len(app.selectbox) == 2
    assert {tab.label for tab in app.tabs} == {
        "City & incidents",
        "Agents & allocation",
        "Events & replanning",
        "Trace & export",
    }

    shock = next(button for button in app.button if button.label == "Trigger aftershock")
    shock.click().run()

    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert int(metrics["Tick"]) >= 2
    assert int(metrics["Plan version"]) >= 2
