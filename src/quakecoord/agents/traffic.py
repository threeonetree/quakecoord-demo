"""Traffic agent isolated to road state and route services."""

from quakecoord.agents.base import AgentRole, BaseRoleAgent
from quakecoord.agents.observations import TrafficObservation
from quakecoord.coordination.dependency import RouteOffer, RouteRequest, SituationReport
from quakecoord.tools.role_gateway import BoundRoleTools


class TrafficAgent(BaseRoleAgent):
    """Resolve endpoint requests without receiving incident or patient state."""

    def __init__(self) -> None:
        super().__init__(AgentRole.TRAFFIC)

    def report(self, observation: TrafficObservation) -> SituationReport:
        """Publish only an aggregate infrastructure alert to Coordinator."""
        self.observed(observation.tick)
        blocked = sum(road.status == "BLOCKED" for road in observation.roads)
        self.sent()
        return SituationReport(
            report_id=f"REP-traffic-{observation.tick}",
            sender="traffic",
            affected_people=0,
            capability=f"blocked_roads:{blocked}",
        )

    def resolve(self, request: RouteRequest, tools: BoundRoleTools) -> RouteOffer | None:
        """Compute and publish one current route offer."""
        self.received()
        result = tools.call("find_route", {"request_id": request.id})
        self.called_tool()
        if not result.ok or not isinstance(result.data, dict):
            return None
        offer = RouteOffer.model_validate(result.data)
        eta = tools.call("estimate_eta", {"offer_id": offer.id})
        self.called_tool()
        if not eta.ok:
            return None
        self.sent()
        return offer
