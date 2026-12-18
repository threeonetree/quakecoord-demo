"""Streamlit operator dashboard for deterministic QuakeCoord sessions."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from quakecoord.frontend.rendering import render_city_svg
from quakecoord.frontend.runtime import (
    DashboardSession,
    load_selected_scenario,
    scenario_catalog,
)
from quakecoord.workflows.graph import CoordinationStrategy


def _default_manifest() -> Path:
    """Resolve the frozen benchmark from a source checkout."""
    candidates = (
        Path.cwd() / "benchmark" / "phase8.json",
        Path(__file__).resolve().parents[3] / "benchmark" / "phase8.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "benchmark/phase8.json not found; run the dashboard from the repository"
    )


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _table_rows(items: tuple[Any, ...]) -> list[dict[str, Any]]:
    return [item.model_dump(mode="json") for item in items]


def _load_session(manifest: Path, scenario_id: str, strategy: str) -> DashboardSession:
    return DashboardSession(
        load_selected_scenario(manifest, scenario_id),
        CoordinationStrategy(strategy),
    )


def render_app() -> None:
    """Render the complete non-chat emergency coordination dashboard."""
    try:
        import streamlit as st
    except ImportError as error:  # pragma: no cover - exercised by the installed UI extra
        raise RuntimeError("Install the dashboard with: uv sync --extra ui") from error

    st.set_page_config(
        page_title="QuakeCoord Command Center",
        page_icon="🌐",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
        [data-testid="stMetric"] {background:#f8fafc; border:1px solid #e2e8f0;
            border-radius:14px; padding:12px 16px;}
        [data-testid="stSidebar"] {border-right:1px solid #e2e8f0;}
        .qc-kicker {font-size:.78rem; letter-spacing:.12em; color:#0284c7;
            font-weight:700; text-transform:uppercase;}
        .qc-title {font-size:2rem; font-weight:760; margin:.15rem 0 .2rem;}
        .qc-subtitle {color:#64748b; margin-bottom:1rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    manifest = _default_manifest()
    catalog = scenario_catalog(manifest)
    labels = {
        option.id: (
            f"{option.id} · {option.difficulty.title()} · "
            f"{option.incidents} incidents · {option.events} events"
        )
        for option in catalog
    }

    with st.sidebar:
        st.markdown("### Simulation Control")
        selected_id = st.selectbox(
            "Scenario",
            options=list(labels),
            format_func=labels.get,
            key="qc_selected_scenario",
        )
        strategy_labels = {
            CoordinationStrategy.CENTRALIZED.value: "Centralized Coordinator",
            CoordinationStrategy.BLACKBOARD.value: "Shared Blackboard",
        }
        selected_strategy = st.selectbox(
            "Coordination strategy",
            options=list(strategy_labels),
            format_func=strategy_labels.get,
            key="qc_selected_strategy",
        )
        load_clicked = st.button("Load / reset scenario", width="stretch")
        st.caption("All role agents retain their original observation and tool boundaries.")

    if "qc_session" not in st.session_state or load_clicked:
        st.session_state.qc_session = _load_session(manifest, selected_id, selected_strategy)
        st.session_state.qc_frame_index = 0
    session: DashboardSession = st.session_state.qc_session
    selection_matches = (
        session.scenario.id == selected_id and session.strategy.value == selected_strategy
    )

    st.markdown(
        '<div class="qc-kicker">Emergency operations dashboard</div>', unsafe_allow_html=True
    )
    st.markdown('<div class="qc-title">QuakeCoord Command Center</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="qc-subtitle">Inspect multi-agent coordination, inject disruptions and '
        "replay every operational tick.</div>",
        unsafe_allow_html=True,
    )
    if not selection_matches:
        st.warning("The selector differs from the loaded run. Click “Load / reset scenario” first.")

    latest = session.current_frame
    controls = st.columns([1, 1.25, 1.35, 1.2, 4])
    step_clicked = controls[0].button(
        "Step 1 tick", disabled=latest.done or not selection_matches, width="stretch"
    )
    run_clicked = controls[1].button(
        "Run to completion", disabled=latest.done or not selection_matches, width="stretch"
    )
    shock_clicked = controls[2].button(
        "Trigger aftershock",
        disabled=latest.done or not selection_matches,
        width="stretch",
    )
    reset_clicked = controls[3].button("Reset", width="stretch")

    if reset_clicked:
        st.session_state.qc_session = _load_session(manifest, selected_id, selected_strategy)
        session = st.session_state.qc_session
        st.session_state.qc_frame_index = 0
    elif step_clicked:
        session.step()
        st.session_state.qc_frame_index = len(session.frames) - 1
    elif run_clicked:
        with st.spinner("Running deterministic response workflow…"):
            session.run_to_completion()
        st.session_state.qc_frame_index = len(session.frames) - 1
    elif shock_clicked:
        event = session.inject_aftershock()
        session.step()  # apply the event
        if not session.env.done:
            session.step()  # expose the changed state and trigger REPLAN
        st.session_state.qc_frame_index = len(session.frames) - 1
        st.toast(f"{event.id} applied; affected agents completed the detection cycle.")

    max_frame = len(session.frames) - 1
    st.session_state.qc_frame_index = min(
        int(st.session_state.get("qc_frame_index", max_frame)), max_frame
    )
    if max_frame == 0:
        selected_index = 0
        st.caption("Timeline frame: 0 (initial state)")
    else:
        selected_index = st.slider(
            "Timeline frame",
            min_value=0,
            max_value=max_frame,
            format="Frame %d",
            key="qc_frame_index",
        )
    frame = session.frames[selected_index]

    metric_columns = st.columns(7)
    metric_columns[0].metric("Tick", frame.tick)
    metric_columns[1].metric("Rescue rate", _percent(frame.metrics.rescue_rate))
    metric_columns[2].metric("Casualty rate", _percent(frame.metrics.casualty_rate))
    metric_columns[3].metric("Treated", frame.metrics.treated_people)
    metric_columns[4].metric("Fatalities", frame.metrics.fatalities)
    metric_columns[5].metric("Messages", frame.message_count)
    metric_columns[6].metric(
        "Plan version", frame.current_plan.version if frame.current_plan else 0
    )

    overview, coordination, replanning, trace = st.tabs(
        ["City & incidents", "Agents & allocation", "Events & replanning", "Trace & export"]
    )
    with overview:
        map_col, state_col = st.columns([1.35, 1])
        with map_col:
            st.markdown("#### City map")
            st.markdown(render_city_svg(frame), unsafe_allow_html=True)
        with state_col:
            st.markdown("#### Active incidents")
            incidents = [row for row in _table_rows(frame.incidents) if row["status"] == "ACTIVE"]
            st.dataframe(incidents, width="stretch", hide_index=True)
            st.markdown("#### Facilities")
            st.dataframe(_table_rows(frame.facilities), width="stretch", hide_index=True)
        st.markdown("#### Resource locations")
        st.dataframe(_table_rows(frame.resources), width="stretch", hide_index=True)
        rates = {
            "Rescue rate": [
                item.metrics.rescue_rate if item.metrics.rescue_rate is not None else 0.0
                for item in session.frames[: selected_index + 1]
            ],
            "Casualty rate": [
                item.metrics.casualty_rate if item.metrics.casualty_rate is not None else 0.0
                for item in session.frames[: selected_index + 1]
            ],
        }
        st.markdown("#### Outcome trend")
        st.line_chart(rates)

    with coordination:
        left, right = st.columns([1, 1.2])
        with left:
            st.markdown("#### Agent status")
            st.dataframe(_table_rows(frame.agents), width="stretch", hide_index=True)
        with right:
            st.markdown("#### Resource allocation")
            st.dataframe(_table_rows(frame.tasks), width="stretch", hide_index=True)
        st.markdown("#### Structured communication timeline")
        messages = session.communication_rows(until_tick=frame.tick)
        if messages:
            st.dataframe(messages, width="stretch", hide_index=True)
        else:
            st.info("No inter-agent messages have been published at this frame.")

    with replanning:
        event_col, plan_col = st.columns(2)
        with event_col:
            st.markdown("#### Applied dynamic events")
            events = _table_rows(frame.events)
            st.dataframe(events, width="stretch", hide_index=True)
        with plan_col:
            st.markdown("#### Current plan")
            if frame.current_plan:
                st.json(frame.current_plan.model_dump(mode="json"), expanded=True)
            else:
                st.info("No plan has been committed at this frame.")
        st.markdown("#### Plan V1 / V2 / V3 lineage")
        st.dataframe(session.plan_rows(until_tick=frame.tick), width="stretch", hide_index=True)
        st.markdown("#### Replanning audit")
        replans = session.replan_rows(until_tick=frame.tick)
        if replans:
            st.dataframe(replans, width="stretch", hide_index=True)
        else:
            st.info("No state change has required replanning at this frame.")

    with trace:
        st.markdown("#### Reproducible run trace")
        export = json.dumps(session.export_trace(), indent=2, ensure_ascii=False)
        st.download_button(
            "Download complete JSON trace",
            data=export,
            file_name=f"{session.scenario.id}-{session.strategy.value}-trace.json",
            mime="application/json",
        )
        st.caption(
            f"Loaded {session.scenario.id} · {session.strategy.value} · "
            f"{len(session.frames)} frames · termination: "
            f"{session.current_frame.termination_reason or 'running'}"
        )
        st.json(
            {
                "metrics": frame.metrics.model_dump(mode="json"),
                "message_count": frame.message_count,
                "replan_count": frame.replan_count,
                "controller_errors": frame.controller_errors,
                "termination_reason": frame.termination_reason,
            },
            expanded=False,
        )


def launch() -> None:
    """Launch Streamlit through the installed console script."""
    try:
        from streamlit.web import cli as streamlit_cli
    except ImportError as error:  # pragma: no cover - depends on optional installation
        raise SystemExit("Install the dashboard with: uv sync --extra ui") from error
    options = sys.argv[1:]
    sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), *options]
    raise SystemExit(streamlit_cli.main())


if __name__ == "__main__":  # pragma: no cover - Streamlit executes this module as a script
    render_app()
