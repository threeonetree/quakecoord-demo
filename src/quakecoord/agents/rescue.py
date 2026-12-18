"""Rescue agent with local building/team information and explicit dependencies."""

from quakecoord.agents.base import AgentRole, BaseRoleAgent
from quakecoord.agents.observations import RescueObservation
from quakecoord.coordination.dependency import (
    RescueIntent,
    RouteOffer,
    RouteRequest,
    SituationReport,
    SupportGrant,
    SupportRequest,
)
from quakecoord.simulator.resource import ResourceStatus, ResourceType
from quakecoord.tools.role_gateway import BoundRoleTools


class RescueAgent(BaseRoleAgent):
    """Plan rescues but require Logistics grants and Traffic route offers."""

    def __init__(self) -> None:
        super().__init__(AgentRole.RESCUE)

    def reports(self, observation: RescueObservation) -> list[SituationReport]:
        """Publish only active, currently actionable building emergencies."""
        self.observed(observation.tick)
        reports = [
            SituationReport(
                report_id=f"REP-rescue-{observation.tick}-{incident.id}",
                sender="rescue",
                incident_id=incident.id,
                severity=incident.severity,
                affected_people=incident.trapped_people,
                deadline=incident.deadline,
                capability="building_rescue",
            )
            for incident in observation.incidents
            if incident.status == "ACTIVE"
            and incident.trapped_people > 0
            and incident.work_remaining > 0
            and not incident.rescue_task_active
        ]
        self.sent(len(reports))
        return reports

    def prepare(
        self, incident_id: str, observation: RescueObservation, tools: BoundRoleTools
    ) -> RescueIntent | None:
        """Select owned teams and create typed requests for every foreign resource."""
        incident = next((item for item in observation.incidents if item.id == incident_id), None)
        if incident is None or incident.rescue_task_active or incident.trapped_people <= 0:
            return None
        inspected = tools.call("inspect_building", {"incident_id": incident_id})
        self.called_tool()
        if not inspected.ok:
            return None
        needed_teams = incident.required_resources.get(ResourceType.RESCUE_TEAM, 0)
        teams = [
            team.id
            for team in observation.rescue_teams
            if team.status == ResourceStatus.AVAILABLE and team.task_id is None
        ][:needed_teams]
        if len(teams) != needed_teams:
            return None
        requests: list[SupportRequest] = []
        for resource_type, tool_name in (
            (ResourceType.EXCAVATOR, "request_excavator"),
            (ResourceType.FIRE_TRUCK, "request_fire_truck"),
        ):
            count = incident.required_resources.get(resource_type, 0)
            if not count:
                continue
            result = tools.call(tool_name, {"incident_id": incident.id, "count": count})
            self.called_tool()
            if not result.ok or not isinstance(result.data, dict):
                return None
            requests.append(SupportRequest.model_validate(result.data))
        self.sent(len(requests))
        return RescueIntent(
            incident_id=incident.id,
            destination=incident.location,
            rescue_team_ids=tuple(teams),
            support_requests=tuple(requests),
        )

    def route_requests(
        self,
        intent: RescueIntent,
        grants: list[SupportGrant],
        observation: RescueObservation,
    ) -> list[RouteRequest]:
        """Request routes after Logistics has disclosed granted resource locations."""
        locations = {
            team.id: team.location
            for team in observation.rescue_teams
            if team.id in intent.rescue_team_ids
        }
        for grant in grants:
            for resource in grant.resources:
                locations[resource.id] = resource.location
        requests = [
            RouteRequest(
                id=f"RR-rescue-{observation.tick}-{intent.incident_id}-{index}",
                requester=AgentRole.RESCUE,
                source=source,
                target=intent.destination,
                purpose="rescue",
                related_incident=intent.incident_id,
            )
            for index, source in enumerate(sorted(set(locations.values())), start=1)
        ]
        self.sent(len(requests))
        return requests

    def execute(
        self,
        intent: RescueIntent,
        grants: list[SupportGrant],
        offers: list[RouteOffer],
        tools: BoundRoleTools,
    ) -> bool:
        """Estimate then submit the complete authorized rescue group."""
        if len(grants) != len(intent.support_requests) or not offers:
            return False
        arguments = {
            "incident_id": intent.incident_id,
            "rescue_team_ids": list(intent.rescue_team_ids),
            "support_grant_ids": [grant.id for grant in grants],
            "route_offer_ids": [offer.id for offer in offers],
        }
        estimate = tools.call("estimate_rescue_time", arguments)
        self.called_tool()
        if not estimate.ok:
            return False
        result = tools.call("assign_rescue_team", arguments)
        self.called_tool()
        return result.ok
