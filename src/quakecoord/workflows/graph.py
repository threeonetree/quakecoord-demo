"""Multi-agent workflow with selectable centralized or blackboard coordination."""

from enum import StrEnum
from typing import Any

from quakecoord.agents.base import AgentRole
from quakecoord.agents.coordinator import CoordinatorAgent
from quakecoord.agents.logistics import LogisticsAgent
from quakecoord.agents.medical import MedicalAgent
from quakecoord.agents.rescue import RescueAgent
from quakecoord.agents.traffic import TrafficAgent
from quakecoord.coordination.blackboard import (
    AcceptedPlanPost,
    ActiveIncidentPost,
    AlertPost,
    BlackboardCategory,
    BlackboardContent,
    BlackboardEntry,
    BlackboardRead,
    CurrentAssignmentPost,
    PendingConflictPost,
    ResourceRequestPost,
    SharedBlackboard,
)
from quakecoord.coordination.decision import DecisionAudit, DecisionKind
from quakecoord.coordination.dependency import (
    RouteOffer,
    RouteRequest,
    SituationReport,
    SupportGrant,
)
from quakecoord.coordination.message import AgentMessage, MessageType, StructuredMessageBus
from quakecoord.coordination.negotiation import AuctionAudit
from quakecoord.coordination.replanner import (
    ChangeBatch,
    ImpactAnalysis,
    PlanVersion,
    ReplanAudit,
    StateChangeDetector,
    analyze_impact,
    new_plan,
    repair_actions,
    task_is_disrupted,
)
from quakecoord.simulator.resource import ResourceStatus, ResourceType
from quakecoord.tools.auction import ResourceBid, ScoreAuction
from quakecoord.tools.commander import CommanderTools
from quakecoord.tools.role_gateway import ObservationFilter, RoleToolRouter


class CoordinationStrategy(StrEnum):
    """Phase 7 coordination modes sharing one simulator and role implementation."""

    CENTRALIZED = "centralized"
    BLACKBOARD = "blackboard"


class AgentProfile(StrEnum):
    """Deployment boundaries used by the Phase 9 agent-count comparison."""

    FIVE_ROLE = "five_role"
    THREE_GROUP = "three_group"


class MultiAgentController:
    """Coordinate isolated role policies exclusively through validated messages.

    The controller is trusted infrastructure, not an Agent. It may build filtered
    views from a detached gateway snapshot, but no professional Agent receives that
    snapshot or the CommanderTools object. Every cross-role dependency is accepted
    by the structured message bus before the receiving role may act on it.
    """

    model_kind = "none"

    def __init__(
        self,
        *,
        communication_enabled: bool = True,
        strategy: CoordinationStrategy | str = CoordinationStrategy.CENTRALIZED,
        negotiation_enabled: bool = True,
        replanning_enabled: bool = True,
        full_observation: bool = False,
        no_structured_communication: bool = False,
        agent_profile: AgentProfile | str = AgentProfile.FIVE_ROLE,
    ) -> None:
        if no_structured_communication and not communication_enabled:
            raise ValueError("select one communication ablation")
        self.no_structured_communication = no_structured_communication
        self.communication_enabled = communication_enabled and not no_structured_communication
        self.structured_communication_enabled = self.communication_enabled
        self.strategy = CoordinationStrategy(strategy)
        self.full_observation = full_observation
        self.agent_profile = AgentProfile(agent_profile)
        if not self.communication_enabled and self.strategy != CoordinationStrategy.CENTRALIZED:
            raise ValueError("communication-disabled ablation cannot use a blackboard")
        phase9_treatments = (
            full_observation,
            no_structured_communication,
            self.agent_profile != AgentProfile.FIVE_ROLE,
        )
        if sum(phase9_treatments) > 1:
            raise ValueError("select one Phase 9 architecture treatment")
        self.negotiation_enabled = self.communication_enabled and negotiation_enabled
        self.replanning_enabled = self.communication_enabled and replanning_enabled
        if no_structured_communication:
            self.system_name = "multi_agent_no_structured_communication"
        elif full_observation:
            self.system_name = "multi_agent_full_observation"
        elif self.agent_profile == AgentProfile.THREE_GROUP:
            self.system_name = "multi_agent_three_agent"
        elif not self.communication_enabled:
            self.system_name = "multi_agent_no_communication"
        elif self.negotiation_enabled and self.replanning_enabled:
            self.system_name = f"multi_agent_{self.strategy.value}"
        elif not self.negotiation_enabled and not self.replanning_enabled:
            self.system_name = "multi_agent_basic"
        elif not self.negotiation_enabled:
            self.system_name = "multi_agent_no_negotiation"
        else:
            self.system_name = "multi_agent_no_replanning"
        self.coordinator = CoordinatorAgent()
        self.rescue = RescueAgent()
        self.medical = MedicalAgent()
        self.traffic = TrafficAgent()
        self.logistics = LogisticsAgent()
        self.message_bus = StructuredMessageBus()
        self.blackboard = (
            SharedBlackboard() if self.strategy == CoordinationStrategy.BLACKBOARD else None
        )
        self.decision_audits: list[DecisionAudit] = []
        self.negotiation_audits: list[AuctionAudit] = []
        self.plan_versions: list[PlanVersion] = []
        self.replan_audits: list[ReplanAudit] = []
        self.change_detector = StateChangeDetector()
        self.pending_replan_tasks: set[str] = set()
        self._pending_batch: ChangeBatch | None = None
        self._pending_impact: ImpactAnalysis | None = None
        self.role_tool_records: list[dict[str, Any]] = []
        self.decisions: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []
        self.stopped_reason: str | None = None

    @property
    def agent_groups(self) -> dict[AgentRole, str]:
        """Map role modules to independently deployed logical agents."""
        if self.agent_profile == AgentProfile.THREE_GROUP:
            return {
                AgentRole.COORDINATOR: "coordinator",
                AgentRole.RESCUE: "operations",
                AgentRole.TRAFFIC: "operations",
                AgentRole.LOGISTICS: "operations",
                AgentRole.MEDICAL: "medical",
            }
        return {role: role.value for role in AgentRole}

    @property
    def agent_count(self) -> int:
        """Count independent deployment boundaries rather than policy modules."""
        return len(set(self.agent_groups.values()))

    @property
    def inter_agent_message_count(self) -> int:
        """Exclude structured handoffs internal to a consolidated deployment agent."""
        groups = self.agent_groups
        return sum(
            groups[message.sender] != groups[message.receiver] for message in self.message_trace
        )

    @staticmethod
    def _change_reporter(change: Any, state: Any) -> AgentRole:
        """Route each observed fact through its authoritative professional role."""
        if change.kind == "ROAD":
            return AgentRole.TRAFFIC
        if change.kind == "HOSPITAL":
            return AgentRole.MEDICAL
        if change.kind == "NEW_INCIDENT":
            incident = state.incidents[change.entity_id]
            return AgentRole.MEDICAL if incident.injured_people else AgentRole.RESCUE
        resource = state.resources[change.entity_id]
        if resource.type == ResourceType.AMBULANCE:
            return AgentRole.MEDICAL
        if resource.type == ResourceType.RESCUE_TEAM:
            return AgentRole.RESCUE
        return AgentRole.LOGISTICS

    def _role_agent(self, role: AgentRole) -> Any:
        """Resolve a role's isolated local-state owner for message accounting."""
        return {
            AgentRole.COORDINATOR: self.coordinator,
            AgentRole.RESCUE: self.rescue,
            AgentRole.MEDICAL: self.medical,
            AgentRole.TRAFFIC: self.traffic,
            AgentRole.LOGISTICS: self.logistics,
        }[role]

    def _dynamic_replan(
        self, state: Any
    ) -> tuple[ChangeBatch | None, ImpactAnalysis | None, list[Any], list[str], list[str]]:
        """Detect visible changes, publish alerts and plan deterministic task repairs."""
        batch = self.change_detector.detect(state)
        impact = analyze_impact(state, batch) if batch is not None else None
        alert_ids: list[str] = []
        replan_ids: list[str] = []
        if batch is not None and impact is not None:
            self.pending_replan_tasks.update(impact.affected_task_ids)
            self._pending_batch = batch
            self._pending_impact = impact
            related = (
                impact.affected_incident_ids[0]
                if impact.affected_incident_ids
                else batch.changes[0].entity_id
            )
            for change in batch.changes:
                reporter = self._change_reporter(change, state)
                board_entry = self._publish_board(
                    tick=state.tick,
                    author=reporter,
                    content=AlertPost(
                        alert_id=change.change_id,
                        alert_kind=change.kind,
                        entity_id=change.entity_id,
                        replan_id=batch.replan_id,
                        before=change.before,
                        after=change.after,
                    ),
                )
                alert = self._emit(
                    tick=state.tick,
                    sender=reporter,
                    receiver=AgentRole.COORDINATOR,
                    type=MessageType.ALERT,
                    priority=5,
                    content=(
                        {
                            "alert_kind": "blackboard_publication",
                            "blackboard_entry_id": board_entry.entry_id,
                            "replan_id": batch.replan_id,
                        }
                        if board_entry is not None
                        else {
                            "alert_kind": "operational_state_change",
                            "change": change.model_dump(mode="json"),
                            "replan_id": batch.replan_id,
                        }
                    ),
                    related_task=related,
                )
                self._role_agent(reporter).sent()
                self.coordinator.received()
                alert_ids.append(alert.message_id)
            target_roles = impact.roles or (AgentRole.RESCUE, AgentRole.MEDICAL)
            plan_entry = self._publish_board(
                tick=state.tick,
                author=AgentRole.COORDINATOR,
                content=AcceptedPlanPost(
                    plan_ref=batch.replan_id,
                    version=len(self.plan_versions) + 1,
                    trigger="EVENT",
                    incident_ids=impact.affected_incident_ids,
                ),
            )
            replan_messages = []
            for role in target_roles:
                message = self._emit(
                    tick=state.tick,
                    sender=AgentRole.COORDINATOR,
                    receiver=role,
                    type=MessageType.REPLAN,
                    priority=5,
                    content={
                        "replan_id": batch.replan_id,
                        "cause": batch.cause,
                        "affected_task_ids": list(impact.affected_task_ids),
                        "affected_incident_ids": list(impact.affected_incident_ids),
                        "source_alert_ids": alert_ids,
                        **(
                            {"blackboard_entry_id": plan_entry.entry_id}
                            if plan_entry is not None
                            else {}
                        ),
                    },
                    related_task=related,
                )
                self.coordinator.sent()
                self._role_agent(role).received()
                if plan_entry is not None:
                    self._read_board(
                        tick=state.tick,
                        reader=role,
                        categories=(
                            BlackboardCategory.ALERTS,
                            BlackboardCategory.ACCEPTED_PLANS,
                        ),
                    )
                replan_messages.append(message)
                replan_ids.append(message.message_id)
            self._audit(
                tick=state.tick,
                agent=AgentRole.COORDINATOR,
                kind="REPLAN",
                related_task=related,
                sources=alert_ids,
                decision_message=replan_messages[0],
                details={
                    "replan_id": batch.replan_id,
                    "cause": batch.cause,
                    "affected_task_ids": list(impact.affected_task_ids),
                },
            )

        self.pending_replan_tasks = {
            task_id for task_id in self.pending_replan_tasks if task_is_disrupted(state, task_id)
        }
        actions = repair_actions(state, self.pending_replan_tasks)
        return batch, impact, actions, alert_ids, replan_ids

    @property
    def message_trace(self) -> list[AgentMessage]:
        """Return a detached, sequence-ordered communication timeline."""
        return self.message_bus.messages()

    @property
    def blackboard_trace(self) -> list[BlackboardEntry]:
        """Return only facts explicitly published under the blackboard strategy."""
        return self.blackboard.entries() if self.blackboard is not None else []

    @property
    def blackboard_reads(self) -> list[BlackboardRead]:
        """Return auditable blackboard access receipts."""
        return self.blackboard.reads() if self.blackboard is not None else []

    def _publish_board(
        self,
        *,
        tick: int,
        author: AgentRole,
        content: BlackboardContent,
        source_message_id: str | None = None,
    ) -> BlackboardEntry | None:
        """Publish only when the selected strategy owns a shared blackboard."""
        if self.blackboard is None:
            return None
        entry = self.blackboard.publish(
            timestamp=tick,
            author=author,
            content=content,
            source_message_id=source_message_id,
        )
        self._role_agent(author).published()
        return entry

    def _read_board(
        self,
        *,
        tick: int,
        reader: AgentRole,
        categories: tuple[BlackboardCategory, ...],
    ) -> tuple[BlackboardEntry, ...]:
        """Read selected public collections without accessing simulator state."""
        if self.blackboard is None:
            return ()
        entries = self.blackboard.read(
            timestamp=tick,
            reader=reader,
            categories=categories,
        )
        self._role_agent(reader).read_blackboard()
        return entries

    def _emit(
        self,
        *,
        tick: int,
        sender: AgentRole,
        receiver: AgentRole,
        type: MessageType,
        priority: int,
        content: dict[str, Any],
        related_task: str | None = None,
        in_reply_to: str | None = None,
    ) -> AgentMessage:
        """Publish one schema- and semantics-validated message."""
        return self.message_bus.publish(
            sender=sender,
            receiver=receiver,
            type=type,
            timestamp=tick,
            priority=priority,
            content=content,
            related_task=related_task,
            in_reply_to=in_reply_to,
        )

    def _audit(
        self,
        *,
        tick: int,
        agent: AgentRole,
        kind: DecisionKind,
        related_task: str,
        sources: list[str],
        decision_message: AgentMessage,
        details: dict[str, Any],
    ) -> DecisionAudit:
        """Create a deterministic, message-linked important-decision record."""
        audit = DecisionAudit(
            decision_id=f"D{len(self.decision_audits) + 1:06d}",
            sequence=len(self.decision_audits) + 1,
            tick=tick,
            agent=agent,
            kind=kind,
            related_task=related_task,
            source_message_ids=tuple(sources),
            decision_message_id=decision_message.message_id,
            details=details,
        )
        self.decision_audits.append(audit)
        return audit

    def _resolve_route(
        self, tick: int, request: RouteRequest, router: RoleToolRouter
    ) -> tuple[RouteOffer | None, list[str]]:
        """Relay one route request and return Traffic's explicit proposal or rejection."""
        request_message = self._emit(
            tick=tick,
            sender=request.requester,
            receiver=AgentRole.TRAFFIC,
            type=MessageType.REQUEST,
            priority=4,
            content={"request_kind": "route", "request": request.model_dump(mode="json")},
            related_task=request.related_incident,
        )
        router.register_route_request(request)
        offer = self.traffic.resolve(request, router.bind(AgentRole.TRAFFIC))
        if offer is None:
            response = self._emit(
                tick=tick,
                sender=AgentRole.TRAFFIC,
                receiver=request.requester,
                type=MessageType.REJECT,
                priority=4,
                content={"request_kind": "route", "reason": "no_feasible_route"},
                related_task=request.related_incident,
                in_reply_to=request_message.message_id,
            )
        else:
            response = self._emit(
                tick=tick,
                sender=AgentRole.TRAFFIC,
                receiver=request.requester,
                type=MessageType.PROPOSAL,
                priority=4,
                content={"proposal_kind": "route", "offer": offer.model_dump(mode="json")},
                related_task=request.related_incident,
                in_reply_to=request_message.message_id,
            )
        if request.requester == AgentRole.RESCUE:
            self.rescue.received()
        else:
            self.medical.received()
        return offer, [request_message.message_id, response.message_id]

    def _grant_support(
        self,
        tick: int,
        request: Any,
        logistics_observation: Any,
        router: RoleToolRouter,
    ) -> tuple[SupportGrant | None, list[str]]:
        """Relay one support request and return Logistics' explicit grant or rejection."""
        board_request = self._publish_board(
            tick=tick,
            author=AgentRole.RESCUE,
            content=ResourceRequestPost(
                request_id=request.id,
                incident_id=request.incident_id,
                resource_type=request.resource_type,
                quantity=request.count,
                status="PENDING",
            ),
        )
        request_message = self._emit(
            tick=tick,
            sender=AgentRole.RESCUE,
            receiver=AgentRole.LOGISTICS,
            type=MessageType.REQUEST,
            priority=4,
            content={
                "request_kind": "support",
                "request": request.model_dump(mode="json"),
                **(
                    {"blackboard_entry_id": board_request.entry_id}
                    if board_request is not None
                    else {}
                ),
            },
            related_task=request.incident_id,
        )
        grant = self.logistics.authorize(
            request, logistics_observation, router.bind(AgentRole.LOGISTICS)
        )
        if grant is None:
            response = self._emit(
                tick=tick,
                sender=AgentRole.LOGISTICS,
                receiver=AgentRole.RESCUE,
                type=MessageType.REJECT,
                priority=4,
                content={"request_kind": "support", "reason": "resource_unavailable"},
                related_task=request.incident_id,
                in_reply_to=request_message.message_id,
            )
        else:
            response = self._emit(
                tick=tick,
                sender=AgentRole.LOGISTICS,
                receiver=AgentRole.RESCUE,
                type=MessageType.ACCEPT,
                priority=4,
                content={"request_kind": "support", "grant": grant.model_dump(mode="json")},
                related_task=request.incident_id,
                in_reply_to=request_message.message_id,
            )
        self._publish_board(
            tick=tick,
            author=AgentRole.LOGISTICS,
            content=ResourceRequestPost(
                request_id=request.id,
                incident_id=request.incident_id,
                resource_type=request.resource_type,
                quantity=request.count,
                status="ACCEPTED" if grant is not None else "REJECTED",
            ),
            source_message_id=response.message_id,
        )
        self.rescue.received()
        return grant, [request_message.message_id, response.message_id]

    def _support_bid(
        self,
        *,
        tick: int,
        request: Any,
        rescue_observation: Any,
        submitted_order: int,
    ) -> ResourceBid:
        """Build a bid from Rescue-visible facts without leaking roads or inventory."""
        incident = next(
            item for item in rescue_observation.incidents if item.id == request.incident_id
        )
        slack = max(1, incident.deadline - tick)
        needed_teams = incident.required_resources.get(ResourceType.RESCUE_TEAM, 0)
        available_teams = sum(
            team.status == ResourceStatus.AVAILABLE and team.task_id is None
            for team in rescue_observation.rescue_teams
        )
        team_probability = min(1.0, available_teams / needed_teams) if needed_teams else 1.0
        duration_probability = slack / (slack + 2 * max(1, incident.work_remaining))
        success_probability = max(0.01, min(1.0, team_probability * duration_probability))
        return ResourceBid(
            id=f"BID-{request.id}",
            task_id=incident.id,
            request_id=request.id,
            bidder=AgentRole.RESCUE,
            resource_type=request.resource_type,
            quantity=request.count,
            severity=incident.severity,
            affected_people=incident.trapped_people,
            urgency=1.0 / slack,
            expected_success_probability=success_probability,
            submitted_order=submitted_order,
        )

    def _negotiate_support(
        self,
        *,
        tick: int,
        requests: list[Any],
        rescue_observation: Any,
        logistics_observation: Any,
        router: RoleToolRouter,
    ) -> tuple[dict[str, SupportGrant], dict[str, list[str]]]:
        """Run one complete request/proposal/bid/decision round for a resource type."""
        resource_type = requests[0].resource_type
        if any(request.resource_type != resource_type for request in requests):
            raise ValueError("mixed negotiation resource types")
        available = sorted(
            resource.id
            for resource in logistics_observation.support_resources
            if resource.type == resource_type
            and resource.status == ResourceStatus.AVAILABLE
            and resource.task_id is None
        )
        conflict_id = f"CONFLICT-{len(self.negotiation_audits) + 1:06d}"
        conflict_entry = self._publish_board(
            tick=tick,
            author=AgentRole.LOGISTICS,
            content=PendingConflictPost(
                conflict_id=conflict_id,
                resource_type=resource_type,
                task_ids=tuple(request.incident_id for request in requests),
                requested=sum(request.count for request in requests),
                available=len(available),
                status="PENDING",
            ),
        )
        request_messages = []
        proposal_messages = []
        bid_messages = []
        bids = []
        for order, request in enumerate(requests, start=1):
            board_request = self._publish_board(
                tick=tick,
                author=AgentRole.RESCUE,
                content=ResourceRequestPost(
                    request_id=request.id,
                    incident_id=request.incident_id,
                    resource_type=request.resource_type,
                    quantity=request.count,
                    status="PENDING",
                ),
            )
            request_message = self._emit(
                tick=tick,
                sender=AgentRole.RESCUE,
                receiver=AgentRole.LOGISTICS,
                type=MessageType.REQUEST,
                priority=4,
                content={
                    "request_kind": "support_auction",
                    "request": request.model_dump(mode="json"),
                    **(
                        {"blackboard_entry_id": board_request.entry_id}
                        if board_request is not None
                        else {}
                    ),
                },
                related_task=request.incident_id,
            )
            proposal_message = self._emit(
                tick=tick,
                sender=AgentRole.LOGISTICS,
                receiver=AgentRole.RESCUE,
                type=MessageType.PROPOSAL,
                priority=4,
                content={
                    "proposal_kind": "call_for_bids",
                    "resource_type": resource_type.value,
                    "quantity": request.count,
                },
                related_task=request.incident_id,
                in_reply_to=request_message.message_id,
            )
            bid = self._support_bid(
                tick=tick,
                request=request,
                rescue_observation=rescue_observation,
                submitted_order=order,
            )
            bid_message = self._emit(
                tick=tick,
                sender=AgentRole.RESCUE,
                receiver=AgentRole.LOGISTICS,
                type=MessageType.BID,
                priority=5,
                content={"bid": bid.model_dump(mode="json")},
                related_task=request.incident_id,
                in_reply_to=proposal_message.message_id,
            )
            request_messages.append(request_message)
            proposal_messages.append(proposal_message)
            bid_messages.append(bid_message)
            bids.append(bid)

        if conflict_entry is not None:
            self._read_board(
                tick=tick,
                reader=AgentRole.LOGISTICS,
                categories=(
                    BlackboardCategory.RESOURCE_REQUESTS,
                    BlackboardCategory.PENDING_CONFLICTS,
                ),
            )
        result = ScoreAuction.resolve(resource_type, available, bids)
        allocations = {allocation.bid_id: allocation for allocation in result.allocations}
        grants: dict[str, SupportGrant] = {}
        message_ids: dict[str, list[str]] = {}
        response_messages = []
        for request, bid, request_message, proposal_message, bid_message in zip(
            requests,
            bids,
            request_messages,
            proposal_messages,
            bid_messages,
            strict=True,
        ):
            allocation = allocations.get(bid.id)
            if allocation is None:
                response = self._emit(
                    tick=tick,
                    sender=AgentRole.LOGISTICS,
                    receiver=AgentRole.RESCUE,
                    type=MessageType.REJECT,
                    priority=4,
                    content={
                        "decision_kind": "auction",
                        "reason": "outbid",
                        "priority_score": bid.priority_score,
                    },
                    related_task=request.incident_id,
                    in_reply_to=bid_message.message_id,
                )
            else:
                grant = self.logistics.authorize(
                    request,
                    logistics_observation,
                    router.bind(AgentRole.LOGISTICS),
                    list(allocation.resource_ids),
                )
                if grant is None:
                    raise RuntimeError("auction authorization failed")
                grants[request.id] = grant
                response = self._emit(
                    tick=tick,
                    sender=AgentRole.LOGISTICS,
                    receiver=AgentRole.RESCUE,
                    type=MessageType.ACCEPT,
                    priority=5,
                    content={
                        "decision_kind": "auction",
                        "grant": grant.model_dump(mode="json"),
                        "priority_score": bid.priority_score,
                    },
                    related_task=request.incident_id,
                    in_reply_to=bid_message.message_id,
                )
                self._audit(
                    tick=tick,
                    agent=AgentRole.LOGISTICS,
                    kind="RESOURCE_AUCTION",
                    related_task=request.incident_id,
                    sources=[
                        request_message.message_id,
                        proposal_message.message_id,
                        bid_message.message_id,
                    ],
                    decision_message=response,
                    details={
                        "resource_ids": list(allocation.resource_ids),
                        "priority_score": bid.priority_score,
                    },
                )
            response_messages.append(response)
            self._publish_board(
                tick=tick,
                author=AgentRole.LOGISTICS,
                content=ResourceRequestPost(
                    request_id=request.id,
                    incident_id=request.incident_id,
                    resource_type=request.resource_type,
                    quantity=request.count,
                    status="ACCEPTED" if allocation is not None else "REJECTED",
                ),
                source_message_id=response.message_id,
            )
            message_ids[request.id] = [
                request_message.message_id,
                proposal_message.message_id,
                bid_message.message_id,
                response.message_id,
            ]

        audit = AuctionAudit(
            auction_id=f"A{len(self.negotiation_audits) + 1:06d}",
            sequence=len(self.negotiation_audits) + 1,
            tick=tick,
            bids=tuple(bids),
            result=result,
            request_message_ids=tuple(message.message_id for message in request_messages),
            proposal_message_ids=tuple(message.message_id for message in proposal_messages),
            bid_message_ids=tuple(message.message_id for message in bid_messages),
            response_message_ids=tuple(message.message_id for message in response_messages),
        )
        self.negotiation_audits.append(audit)
        self._publish_board(
            tick=tick,
            author=AgentRole.LOGISTICS,
            content=PendingConflictPost(
                conflict_id=conflict_id,
                resource_type=resource_type,
                task_ids=tuple(request.incident_id for request in requests),
                requested=sum(request.count for request in requests),
                available=len(available),
                status="RESOLVED",
            ),
        )
        self.rescue.received(len(proposal_messages) + len(response_messages))
        return grants, message_ids

    def decide(self, tools: CommanderTools) -> None:
        """Run one bounded role turn and dispatch only jointly authorized actions."""
        state = tools.view()
        tick = state.tick
        observations = ObservationFilter(state)
        rescue_observation = observations.rescue()
        medical_observation = observations.medical()
        traffic_observation = observations.traffic()
        logistics_observation = observations.logistics()
        full_observation = observations.full() if self.full_observation else None
        if full_observation is not None:
            for agent in (
                self.coordinator,
                self.rescue,
                self.medical,
                self.traffic,
                self.logistics,
            ):
                agent.received_full_observation(full_observation)
        message_start = len(self.message_bus)
        audit_start = len(self.decision_audits)

        batch: ChangeBatch | None = None
        impact: ImpactAnalysis | None = None
        repair = []
        alert_ids: list[str] = []
        replan_message_ids: list[str] = []
        if self.communication_enabled and self.replanning_enabled:
            batch, impact, repair, alert_ids, replan_message_ids = self._dynamic_replan(state)
        else:
            # Keep the detector current without turning observations into hidden replanning.
            self.change_detector.detect(state)

        rescue_reports = self.rescue.reports(rescue_observation)
        medical_reports = self.medical.reports(medical_observation)
        reports: list[SituationReport] = [
            *rescue_reports,
            *medical_reports,
            self.traffic.report(traffic_observation),
            self.logistics.report(logistics_observation),
        ]

        if not self.communication_enabled:
            self.decisions.append(
                {
                    "tick": tick,
                    "communication_enabled": False,
                    "coordination_strategy": "none",
                    "priority_order": [],
                    "actions": [],
                    "message_ids": [],
                    "decision_ids": [],
                    "role_tools": [],
                }
            )
            return

        report_messages: list[AgentMessage] = []
        for report in reports:
            board_entry = None
            if (
                report.incident_id is not None
                and report.severity is not None
                and report.deadline is not None
            ):
                board_entry = self._publish_board(
                    tick=tick,
                    author=AgentRole(report.sender),
                    content=ActiveIncidentPost(
                        report_id=report.report_id,
                        incident_id=report.incident_id,
                        severity=report.severity,
                        affected_people=report.affected_people,
                        deadline=report.deadline,
                        capability=report.capability,
                    ),
                )
            report_messages.append(
                self._emit(
                    tick=tick,
                    sender=AgentRole(report.sender),
                    receiver=AgentRole.COORDINATOR,
                    type=MessageType.OBSERVATION,
                    priority=min(5, max(1, report.severity or 2)),
                    content=(
                        {
                            "observation_kind": "blackboard_publication",
                            "blackboard_entry_id": board_entry.entry_id,
                        }
                        if board_entry is not None
                        else {
                            "observation_kind": "situation_report",
                            "report": report.model_dump(mode="json"),
                        }
                    ),
                    related_task=report.incident_id or report.report_id,
                )
            )
        self.coordinator.received(len(reports))
        coordination_reports = reports
        if self.blackboard is not None:
            published = self._read_board(
                tick=tick,
                reader=AgentRole.COORDINATOR,
                categories=(BlackboardCategory.ACTIVE_INCIDENTS,),
            )
            coordination_reports = [
                SituationReport(
                    report_id=entry.content.report_id,
                    sender=entry.author,
                    incident_id=entry.content.incident_id,
                    severity=entry.content.severity,
                    affected_people=entry.content.affected_people,
                    deadline=entry.content.deadline,
                    capability=entry.content.capability,
                )
                for entry in published
                if entry.timestamp == tick and isinstance(entry.content, ActiveIncidentPost)
            ]
        priority_order = (
            self.coordinator.prioritize_full(full_observation)
            if full_observation is not None
            else self.coordinator.prioritize(observations.coordinator(tick, coordination_reports))
        )

        priority_plan = None
        if priority_order:
            priority_plan = self._publish_board(
                tick=tick,
                author=AgentRole.COORDINATOR,
                content=AcceptedPlanPost(
                    plan_ref=f"PRIORITY-{tick}",
                    version=tick + 1,
                    trigger="PRIORITY",
                    incident_ids=tuple(priority_order),
                ),
            )

        proposals: dict[tuple[AgentRole, str], AgentMessage] = {}
        for receiver in (AgentRole.RESCUE, AgentRole.MEDICAL):
            for rank, incident_id in enumerate(priority_order, start=1):
                proposal = self._emit(
                    tick=tick,
                    sender=AgentRole.COORDINATOR,
                    receiver=receiver,
                    type=MessageType.PROPOSAL,
                    priority=5 if rank == 1 else 4,
                    content={
                        "proposal_kind": "incident_priority",
                        "incident_id": incident_id,
                        "rank": rank,
                        "incident_ids": priority_order,
                        **(
                            {"blackboard_entry_id": priority_plan.entry_id}
                            if priority_plan is not None
                            else {}
                        ),
                    },
                    related_task=incident_id,
                )
                proposals[(receiver, incident_id)] = proposal
        self.coordinator.sent(len(proposals))
        self.rescue.received(len(priority_order))
        self.medical.received(len(priority_order))
        if priority_plan is not None:
            for role in (AgentRole.RESCUE, AgentRole.MEDICAL):
                self._read_board(
                    tick=tick,
                    reader=role,
                    categories=(BlackboardCategory.ACCEPTED_PLANS,),
                )

        if priority_order:
            first_incident = priority_order[0]
            first_proposal = proposals[(AgentRole.RESCUE, first_incident)]
            relevant_reports = [
                message.message_id
                for message in report_messages
                if message.related_task in priority_order
            ]
            if relevant_reports:
                self._audit(
                    tick=tick,
                    agent=AgentRole.COORDINATOR,
                    kind="PRIORITY",
                    related_task=first_incident,
                    sources=relevant_reports,
                    decision_message=first_proposal,
                    details={"incident_ids": priority_order},
                )

        router = RoleToolRouter(state)
        # Repair actions reserve/release resources and beds atomically in the simulator.
        # Do not compose new allocations from the pre-repair observation in the same tick;
        # the next tick will expose the repaired state to every role.
        scheduling_order = [] if repair else priority_order
        rescue_intents = {}
        requests_by_type: dict[ResourceType, list[Any]] = {}
        for incident_id in scheduling_order:
            intent = self.rescue.prepare(
                incident_id, rescue_observation, router.bind(AgentRole.RESCUE)
            )
            if intent is None:
                continue
            rescue_intents[incident_id] = intent
            for request in intent.support_requests:
                requests_by_type.setdefault(request.resource_type, []).append(request)

        auction_grants: dict[str, SupportGrant] = {}
        auction_sources: dict[str, list[str]] = {}
        for requests in requests_by_type.values():
            if not self.negotiation_enabled:
                continue
            if len(requests) < 2:
                continue
            grants, sources = self._negotiate_support(
                tick=tick,
                requests=requests,
                rescue_observation=rescue_observation,
                logistics_observation=logistics_observation,
                router=router,
            )
            auction_grants.update(grants)
            auction_sources.update(sources)

        rescue_scheduled = False
        medical_scheduled = False
        for incident_id in scheduling_order:
            if not rescue_scheduled:
                intent = rescue_intents.get(incident_id)
                if intent is not None:
                    rescue_sources = [proposals[(AgentRole.RESCUE, incident_id)].message_id]
                    grants = []
                    for request in intent.support_requests:
                        if request.id in auction_sources:
                            grant = auction_grants.get(request.id)
                            message_ids = auction_sources[request.id]
                        else:
                            grant, message_ids = self._grant_support(
                                tick, request, logistics_observation, router
                            )
                        rescue_sources.extend(message_ids)
                        if grant is None:
                            grants = []
                            break
                        grants.append(grant)
                    if len(grants) == len(intent.support_requests):
                        route_offers = []
                        for request in self.rescue.route_requests(
                            intent, grants, rescue_observation
                        ):
                            offer, message_ids = self._resolve_route(tick, request, router)
                            rescue_sources.extend(message_ids)
                            if offer is not None:
                                route_offers.append(offer)
                        rescue_scheduled = self.rescue.execute(
                            intent, grants, route_offers, router.bind(AgentRole.RESCUE)
                        )
                        if rescue_scheduled:
                            action = router.actions()[-1]
                            commit = self._emit(
                                tick=tick,
                                sender=AgentRole.RESCUE,
                                receiver=AgentRole.COORDINATOR,
                                type=MessageType.COMMIT,
                                priority=5,
                                content={
                                    "commit_kind": "rescue_dispatch",
                                    "action": action.model_dump(mode="json"),
                                },
                                related_task=incident_id,
                                in_reply_to=proposals[(AgentRole.RESCUE, incident_id)].message_id,
                            )
                            self._publish_board(
                                tick=tick,
                                author=AgentRole.RESCUE,
                                content=CurrentAssignmentPost(
                                    assignment_id=f"ASSIGN-rescue-{tick}-{incident_id}",
                                    incident_id=incident_id,
                                    action_kind="rescue",
                                    resource_ids=tuple(action.resource_ids),
                                ),
                                source_message_id=commit.message_id,
                            )
                            self._audit(
                                tick=tick,
                                agent=AgentRole.RESCUE,
                                kind="RESCUE_DISPATCH",
                                related_task=incident_id,
                                sources=rescue_sources,
                                decision_message=commit,
                                details={"action": action.model_dump(mode="json")},
                            )

            if not medical_scheduled:
                intent = self.medical.prepare(
                    incident_id, medical_observation, router.bind(AgentRole.MEDICAL)
                )
                if intent is not None:
                    medical_sources = [proposals[(AgentRole.MEDICAL, incident_id)].message_id]
                    route_offers = []
                    for request in self.medical.route_requests(intent, medical_observation):
                        offer, message_ids = self._resolve_route(tick, request, router)
                        medical_sources.extend(message_ids)
                        if offer is not None:
                            route_offers.append(offer)
                    medical_scheduled = self.medical.execute(
                        intent,
                        medical_observation,
                        route_offers,
                        router.bind(AgentRole.MEDICAL),
                    )
                    if medical_scheduled:
                        action = router.actions()[-1]
                        commit = self._emit(
                            tick=tick,
                            sender=AgentRole.MEDICAL,
                            receiver=AgentRole.COORDINATOR,
                            type=MessageType.COMMIT,
                            priority=5,
                            content={
                                "commit_kind": "medical_transfer",
                                "action": action.model_dump(mode="json"),
                            },
                            related_task=incident_id,
                            in_reply_to=proposals[(AgentRole.MEDICAL, incident_id)].message_id,
                        )
                        self._publish_board(
                            tick=tick,
                            author=AgentRole.MEDICAL,
                            content=CurrentAssignmentPost(
                                assignment_id=f"ASSIGN-medical-{tick}-{incident_id}",
                                incident_id=incident_id,
                                action_kind="transport",
                                resource_ids=(action.resource_id,),
                            ),
                            source_message_id=commit.message_id,
                        )
                        self._audit(
                            tick=tick,
                            agent=AgentRole.MEDICAL,
                            kind="MEDICAL_TRANSFER",
                            related_task=incident_id,
                            sources=medical_sources,
                            decision_message=commit,
                            details={"action": action.model_dump(mode="json")},
                        )
            if rescue_scheduled and medical_scheduled:
                break

        actions = [*repair, *router.actions()]
        self.role_tool_records.extend(router.records)
        dispatch_result: dict[str, Any] | None = None
        if actions:
            dispatch_result = tools.call(
                "dispatch",
                {"actions": [action.model_dump(mode="json") for action in actions]},
            )
            if not dispatch_result.get("ok"):
                self.errors.append({"tick": tick, "code": "control_plane_dispatch_rejected"})
        if batch is not None and impact is not None:
            plan = new_plan(
                self.plan_versions,
                tick=tick,
                trigger="EVENT",
                actions=actions,
                batch=batch,
                affected_task_ids=impact.affected_task_ids,
                pending=bool(self.pending_replan_tasks and not repair),
            )
            self.replan_audits.append(
                ReplanAudit(
                    replan_id=batch.replan_id,
                    sequence=batch.sequence,
                    detected_at=tick,
                    cause=batch.cause,
                    changes=batch.changes,
                    affected_task_ids=impact.affected_task_ids,
                    affected_incident_ids=impact.affected_incident_ids,
                    alert_message_ids=tuple(alert_ids),
                    replan_message_ids=tuple(replan_message_ids),
                    plan_id=plan.plan_id,
                    planned_actions=tuple(action.model_dump(mode="json") for action in actions),
                    pending_task_ids=tuple(sorted(self.pending_replan_tasks)),
                )
            )
        elif repair and self._pending_batch is not None:
            new_plan(
                self.plan_versions,
                tick=tick,
                trigger="RETRY",
                actions=repair,
                batch=self._pending_batch,
                affected_task_ids=tuple(sorted(self.pending_replan_tasks)),
            )
        elif actions and not self.plan_versions:
            new_plan(
                self.plan_versions,
                tick=tick,
                trigger="INITIAL",
                actions=actions,
            )
        current_messages = self.message_trace[message_start:]
        current_audits = self.decision_audits[audit_start:]
        self.decisions.append(
            {
                "tick": tick,
                "communication_enabled": True,
                "structured_communication_enabled": self.structured_communication_enabled,
                "coordination_strategy": self.strategy.value,
                "observation_mode": "full" if self.full_observation else "partial",
                "agent_profile": self.agent_profile.value,
                "priority_order": priority_order,
                "actions": [action.model_dump(mode="json") for action in actions],
                "dispatch_result": dispatch_result,
                "message_ids": [message.message_id for message in current_messages],
                "decision_ids": [audit.decision_id for audit in current_audits],
                "role_tools": router.records,
            }
        )

    def metadata(self) -> dict[str, Any]:
        """Describe isolation, prompts, local state and auditable communication."""
        return {
            "architecture": "phase9_configurable_coordination",
            "communication_enabled": self.communication_enabled,
            "structured_communication_enabled": self.structured_communication_enabled,
            "coordination_strategy": self.strategy.value,
            "negotiation_enabled": self.negotiation_enabled,
            "replanning_enabled": self.replanning_enabled,
            "observation_mode": "full" if self.full_observation else "partial",
            "agent_profile": self.agent_profile.value,
            "agent_count": self.agent_count,
            "agent_groups": {role.value: group for role, group in self.agent_groups.items()},
            "inter_agent_messages": self.inter_agent_message_count,
            "agents": {
                agent.role.value: agent.metadata()
                for agent in (
                    self.coordinator,
                    self.rescue,
                    self.medical,
                    self.traffic,
                    self.logistics,
                )
            },
            "communication_messages": len(self.message_bus),
            "important_decisions": len(self.decision_audits),
            "negotiation_rounds": len(self.negotiation_audits),
            "plan_versions": len(self.plan_versions),
            "replanning_rounds": len(self.replan_audits),
            "pending_replan_tasks": sorted(self.pending_replan_tasks),
            "conflicts_detected": sum(
                audit.result.conflict_detected for audit in self.negotiation_audits
            ),
            "role_tool_calls": len(self.role_tool_records),
            "blackboard_entries": len(self.blackboard_trace),
            "blackboard_reads": len(self.blackboard_reads),
            "blackboard_categories": sorted(
                {entry.content.category.value for entry in self.blackboard_trace}
            ),
        }
