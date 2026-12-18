"""Logistics agent owning excavator and fire-truck authorization."""

from quakecoord.agents.base import AgentRole, BaseRoleAgent
from quakecoord.agents.observations import LogisticsObservation
from quakecoord.coordination.dependency import SituationReport, SupportGrant, SupportRequest
from quakecoord.simulator.resource import ResourceStatus
from quakecoord.tools.role_gateway import BoundRoleTools


class LogisticsAgent(BaseRoleAgent):
    """Grant support resources without disclosing the whole simulator state."""

    def __init__(self) -> None:
        super().__init__(AgentRole.LOGISTICS)

    def report(self, observation: LogisticsObservation) -> SituationReport:
        """Publish aggregate support availability only."""
        self.observed(observation.tick)
        available = sum(
            item.status == ResourceStatus.AVAILABLE and item.task_id is None
            for item in observation.support_resources
        )
        self.sent()
        return SituationReport(
            report_id=f"REP-logistics-{observation.tick}",
            sender="logistics",
            affected_people=0,
            capability=f"available_support:{available}",
        )

    def authorize(
        self,
        request: SupportRequest,
        observation: LogisticsObservation,
        tools: BoundRoleTools,
        resource_ids: list[str] | None = None,
    ) -> SupportGrant | None:
        """Select an exact, available support set and issue a single-use grant."""
        self.received()
        inventory = tools.call("get_support_resources", {})
        self.called_tool()
        if not inventory.ok:
            return None
        visible = {
            resource.id
            for resource in observation.support_resources
            if resource.type == request.resource_type
            and resource.status == ResourceStatus.AVAILABLE
            and resource.task_id is None
        }
        selected = (
            list(resource_ids) if resource_ids is not None else sorted(visible)[: request.count]
        )
        if not set(selected).issubset(visible):
            return None
        if len(selected) != request.count:
            return None
        result = tools.call(
            "authorize_support", {"request_id": request.id, "resource_ids": selected}
        )
        self.called_tool()
        if not result.ok or not isinstance(result.data, dict):
            return None
        self.sent()
        return SupportGrant.model_validate(result.data)
