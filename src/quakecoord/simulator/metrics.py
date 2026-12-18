"""Metric definitions, excluding model/token metrics before LLM integration."""

from quakecoord.simulator.base import Model
from quakecoord.simulator.incident import Incident, IncidentStatus
from quakecoord.simulator.resource import Resource


class Metrics(Model):
    """Snapshot of deterministic metrics; zero denominators produce null."""

    tick: int
    total_people: int
    initial_trapped: int
    rescued_people: int
    treated_people: int
    fatalities: int
    rescue_rate: float | None
    casualty_rate: float | None
    average_response_time: float | None
    unresponded_incidents: int
    resource_utilization: float | None
    resolved_incidents: int
    expired_incidents: int
    accepted_actions: int
    rejected_actions: int
    total_completion_time: int | None
    termination_reason: str | None


def collect_metrics(
    tick: int,
    incidents: list[Incident],
    resources: list[Resource],
    accepted: int,
    rejected: int,
    reason: str | None,
) -> Metrics:
    """Aggregate disjoint people and alive-at-extraction rescue counts."""
    total = sum(i.initial_people for i in incidents)
    trapped = sum(i.initial_trapped for i in incidents)
    rescued = sum(i.rescued_people for i in incidents)
    fatalities = sum(i.fatalities for i in incidents)
    responses = [
        i.first_response_at - i.created_at for i in incidents if i.first_response_at is not None
    ]
    available = sum(r.available_ticks for r in resources)
    busy = sum(r.busy_ticks for r in resources)
    return Metrics(
        tick=tick,
        total_people=total,
        initial_trapped=trapped,
        rescued_people=rescued,
        treated_people=sum(i.treated_people for i in incidents),
        fatalities=fatalities,
        rescue_rate=rescued / trapped if trapped else None,
        casualty_rate=fatalities / total if total else None,
        average_response_time=sum(responses) / len(responses) if responses else None,
        unresponded_incidents=sum(i.first_response_at is None for i in incidents),
        resource_utilization=busy / available if available else None,
        resolved_incidents=sum(i.status == IncidentStatus.RESOLVED for i in incidents),
        expired_incidents=sum(i.status == IncidentStatus.EXPIRED for i in incidents),
        accepted_actions=accepted,
        rejected_actions=rejected,
        total_completion_time=tick if reason else None,
        termination_reason=reason,
    )
