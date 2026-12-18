"""Coordinator operating only on professional-agent reports."""

from quakecoord.agents.base import AgentRole, BaseRoleAgent
from quakecoord.agents.observations import CoordinatorObservation, FullObservation


class CoordinatorAgent(BaseRoleAgent):
    """Prioritize reported incidents without direct simulator observations or tools."""

    def __init__(self) -> None:
        super().__init__(AgentRole.COORDINATOR)

    def prioritize(self, observation: CoordinatorObservation) -> list[str]:
        """Combine reports using severity, affected people and deadline urgency."""
        self.observed(observation.tick)
        scores: dict[str, tuple[float, int, str]] = {}
        for report in observation.reports:
            if report.incident_id is None or report.severity is None or report.deadline is None:
                continue
            score = (
                report.severity
                * max(1, report.affected_people)
                / max(1, report.deadline - observation.tick)
            )
            candidate = (-score, report.deadline, report.incident_id)
            previous = scores.get(report.incident_id)
            if previous is None or candidate < previous:
                scores[report.incident_id] = candidate
        order = [incident_id for incident_id, _ in sorted(scores.items(), key=lambda item: item[1])]
        self.state.memory["last_priority_order"] = order
        return order

    def prioritize_full(self, observation: FullObservation) -> list[str]:
        """Prioritize directly from current global facts for the explicit ablation only."""
        self.observed(observation.tick)
        candidates = []
        for incident in observation.incidents:
            affected = incident.trapped_people + incident.injured_people + incident.in_transit
            if incident.status != "ACTIVE" or affected <= 0:
                continue
            score = incident.severity * affected / max(1, incident.deadline - observation.tick)
            candidates.append((-score, incident.deadline, incident.id))
        order = [incident_id for _, _, incident_id in sorted(candidates)]
        self.state.memory["last_priority_order"] = order
        return order
