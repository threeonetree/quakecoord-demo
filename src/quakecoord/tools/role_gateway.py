"""Role-filtered observations and capability-checked Phase 3 tools."""

import math
from collections import Counter
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field, ValidationError

from quakecoord.agents.base import AgentRole
from quakecoord.agents.observations import (
    AmbulanceView,
    CoordinatorObservation,
    FullObservation,
    GlobalIncidentView,
    GlobalResourceView,
    GlobalTaskView,
    HospitalView,
    LogisticsObservation,
    MedicalIncidentView,
    MedicalObservation,
    RescueIncidentView,
    RescueObservation,
    RescueTeamView,
    RoadView,
    ShelterView,
    SupportResourceView,
    TrafficObservation,
)
from quakecoord.coordination.dependency import (
    GrantedResource,
    RouteOffer,
    RouteRequest,
    SituationReport,
    SupportGrant,
    SupportRequest,
)
from quakecoord.simulator.actions import RescueAction, TransportAction
from quakecoord.simulator.base import Identifier, Model, PositiveCount
from quakecoord.simulator.dispatch import Dispatcher
from quakecoord.simulator.resource import ResourceStatus, ResourceType
from quakecoord.simulator.state import SimulationState
from quakecoord.tools.routing import find_route


class IncidentArgs(Model):
    """Select one incident visible to the calling role."""

    incident_id: Identifier


class HospitalArgs(Model):
    """Select one hospital visible to Medical."""

    hospital_id: Identifier


class RoadArgs(Model):
    """Select one undirected road visible to Traffic."""

    source: Identifier
    target: Identifier


class RouteRequestArgs(Model):
    """Resolve a registered cross-agent route request."""

    request_id: Identifier


class RouteOfferArgs(Model):
    """Read the ETA from a Traffic-issued offer."""

    offer_id: Identifier


class SupportRequestArgs(Model):
    """Ask for Logistics-owned support without reading Logistics inventory."""

    incident_id: Identifier
    count: PositiveCount


class AuthorizeSupportArgs(Model):
    """Logistics explicitly selects resources for one registered request."""

    request_id: Identifier
    resource_ids: list[Identifier] = Field(min_length=1)


class RescueEstimateArgs(Model):
    """Estimate completion only after route and support dependencies resolve."""

    incident_id: Identifier
    rescue_team_ids: list[Identifier] = Field(default_factory=list)
    support_grant_ids: list[Identifier] = Field(default_factory=list)
    route_offer_ids: list[Identifier] = Field(min_length=1)


class AssignRescueArgs(RescueEstimateArgs):
    """Commit the complete cross-owner rescue resource group."""


class TransferArgs(Model):
    """Commit a transport only with Traffic's pickup and delivery offers."""

    incident_id: Identifier
    resource_id: Identifier
    hospital_id: Identifier
    patients: PositiveCount
    pickup_offer_id: Identifier
    delivery_offer_id: Identifier


class EmptyArgs(Model):
    """Tool takes no arguments."""


TOOL_ARGUMENTS: dict[str, type[Model]] = {
    "inspect_building": IncidentArgs,
    "request_excavator": SupportRequestArgs,
    "request_fire_truck": SupportRequestArgs,
    "estimate_rescue_time": RescueEstimateArgs,
    "assign_rescue_team": AssignRescueArgs,
    "get_patient_status": IncidentArgs,
    "get_hospital_capacity": HospitalArgs,
    "request_ambulance": IncidentArgs,
    "transfer_patient": TransferArgs,
    "get_road_status": RoadArgs,
    "find_route": RouteRequestArgs,
    "estimate_eta": RouteOfferArgs,
    "get_support_resources": EmptyArgs,
    "authorize_support": AuthorizeSupportArgs,
}

ROLE_TOOL_PERMISSIONS: dict[AgentRole, frozenset[str]] = {
    AgentRole.COORDINATOR: frozenset(),
    AgentRole.RESCUE: frozenset(
        {
            "inspect_building",
            "request_excavator",
            "request_fire_truck",
            "estimate_rescue_time",
            "assign_rescue_team",
        }
    ),
    AgentRole.MEDICAL: frozenset(
        {
            "get_patient_status",
            "get_hospital_capacity",
            "request_ambulance",
            "transfer_patient",
        }
    ),
    AgentRole.TRAFFIC: frozenset({"get_road_status", "find_route", "estimate_eta"}),
    AgentRole.LOGISTICS: frozenset({"get_support_resources", "authorize_support"}),
}

RESOURCE_OWNERS: dict[ResourceType, AgentRole] = {
    ResourceType.RESCUE_TEAM: AgentRole.RESCUE,
    ResourceType.AMBULANCE: AgentRole.MEDICAL,
    ResourceType.FIRE_TRUCK: AgentRole.LOGISTICS,
    ResourceType.EXCAVATOR: AgentRole.LOGISTICS,
}


class RoleToolResult(Model):
    """Stable role-tool response that never carries engine model instances."""

    ok: bool
    code: str
    data: dict[str, Any] | list[dict[str, Any]] | None = None


class ObservationFilter:
    """Trusted one-way conversion from a detached private state to strict DTOs."""

    def __init__(self, state: SimulationState) -> None:
        self.__state = state.model_copy(deep=True)

    def rescue(self) -> RescueObservation:
        """Expose buildings and Rescue-owned teams only."""
        state = self.__state
        active = {
            task.incident_id
            for task in state.tasks.values()
            if task.active and task.kind == "rescue"
        }
        return RescueObservation(
            tick=state.tick,
            incidents=tuple(
                RescueIncidentView(
                    id=incident.id,
                    location=incident.location,
                    type=incident.type,
                    severity=incident.severity,
                    trapped_people=incident.trapped_people,
                    required_resources=incident.required_resources,
                    deadline=incident.deadline,
                    work_remaining=incident.work_remaining,
                    status=incident.status,
                    rescue_task_active=incident.id in active,
                )
                for incident in sorted(state.incidents.values(), key=lambda item: item.id)
                if incident.trapped_people or incident.required_resources
            ),
            rescue_teams=tuple(
                RescueTeamView(
                    id=resource.id,
                    location=resource.location,
                    capacity=resource.capacity,
                    status=resource.status,
                    task_id=resource.task_id,
                )
                for resource in sorted(state.resources.values(), key=lambda item: item.id)
                if resource.type == ResourceType.RESCUE_TEAM
            ),
        )

    def medical(self) -> MedicalObservation:
        """Expose patient queues, hospitals and Medical-owned ambulances only."""
        state = self.__state
        return MedicalObservation(
            tick=state.tick,
            incidents=tuple(
                MedicalIncidentView(
                    id=incident.id,
                    location=incident.location,
                    severity=incident.severity,
                    injured_people=incident.injured_people,
                    reserved_patients=incident.reserved_patients,
                    in_transit=incident.in_transit,
                    deadline=incident.deadline,
                    status=incident.status,
                )
                for incident in sorted(state.incidents.values(), key=lambda item: item.id)
                if incident.injured_people or incident.in_transit
            ),
            ambulances=tuple(
                AmbulanceView(
                    id=resource.id,
                    location=resource.location,
                    capacity=resource.capacity,
                    status=resource.status,
                    task_id=resource.task_id,
                )
                for resource in sorted(state.resources.values(), key=lambda item: item.id)
                if resource.type == ResourceType.AMBULANCE
            ),
            hospitals=tuple(
                HospitalView(
                    id=hospital.id,
                    location=hospital.location,
                    capacity=hospital.capacity,
                    occupied_beds=hospital.beds,
                    reserved_beds=hospital.reserved_beds,
                    available_beds=hospital.available_beds,
                    status=hospital.status,
                )
                for hospital in sorted(state.hospitals.values(), key=lambda item: item.id)
            ),
        )

    def traffic(self) -> TrafficObservation:
        """Expose topology and road status, with no response-domain facts."""
        state = self.__state
        return TrafficObservation(
            tick=state.tick,
            nodes=tuple(state.city.nodes),
            roads=tuple(
                RoadView(
                    source=road.source,
                    target=road.target,
                    travel_time=road.travel_time,
                    status=road.status,
                )
                for road in sorted(state.city.roads, key=lambda item: item.key)
            ),
        )

    def logistics(self) -> LogisticsObservation:
        """Expose only resources whose authoritative owner is Logistics."""
        state = self.__state
        return LogisticsObservation(
            tick=state.tick,
            support_resources=tuple(
                SupportResourceView(
                    id=resource.id,
                    type=resource.type,
                    location=resource.location,
                    capacity=resource.capacity,
                    status=resource.status,
                    task_id=resource.task_id,
                )
                for resource in sorted(state.resources.values(), key=lambda item: item.id)
                if RESOURCE_OWNERS[resource.type] == AgentRole.LOGISTICS
            ),
        )

    def full(self) -> FullObservation:
        """Expose all current operational facts for the explicit Phase 9 treatment."""
        state = self.__state
        return FullObservation(
            tick=state.tick,
            incidents=tuple(
                GlobalIncidentView(
                    id=incident.id,
                    location=incident.location,
                    type=incident.type,
                    severity=incident.severity,
                    trapped_people=incident.trapped_people,
                    injured_people=incident.injured_people,
                    reserved_patients=incident.reserved_patients,
                    in_transit=incident.in_transit,
                    required_resources=incident.required_resources,
                    deadline=incident.deadline,
                    work_remaining=incident.work_remaining,
                    status=incident.status,
                )
                for incident in sorted(state.incidents.values(), key=lambda item: item.id)
            ),
            resources=tuple(
                GlobalResourceView(
                    id=resource.id,
                    type=resource.type,
                    location=resource.location,
                    capacity=resource.capacity,
                    status=resource.status,
                    task_id=resource.task_id,
                )
                for resource in sorted(state.resources.values(), key=lambda item: item.id)
            ),
            hospitals=tuple(
                HospitalView(
                    id=hospital.id,
                    location=hospital.location,
                    capacity=hospital.capacity,
                    occupied_beds=hospital.beds,
                    reserved_beds=hospital.reserved_beds,
                    available_beds=hospital.available_beds,
                    status=hospital.status,
                )
                for hospital in sorted(state.hospitals.values(), key=lambda item: item.id)
            ),
            shelters=tuple(
                ShelterView(
                    id=shelter.id,
                    location=shelter.location,
                    capacity=shelter.capacity,
                    occupants=shelter.occupants,
                    available_spaces=shelter.available_spaces,
                    status=shelter.status,
                )
                for shelter in sorted(state.shelters.values(), key=lambda item: item.id)
            ),
            roads=tuple(
                RoadView(
                    source=road.source,
                    target=road.target,
                    travel_time=road.travel_time,
                    status=road.status,
                )
                for road in sorted(state.city.roads, key=lambda item: item.key)
            ),
            tasks=tuple(
                GlobalTaskView(
                    id=task.id,
                    kind=task.kind,
                    resource_ids=tuple(task.resource_ids),
                    destination=task.destination,
                    incident_id=task.incident_id,
                    hospital_id=task.hospital_id,
                    patients=task.patients,
                    stage=task.stage,
                    status=task.status,
                )
                for task in sorted(state.tasks.values(), key=lambda item: item.id)
            ),
        )

    @staticmethod
    def coordinator(tick: int, reports: list[SituationReport]) -> CoordinatorObservation:
        """Build Coordinator input only from explicitly published reports."""
        return CoordinatorObservation(
            tick=tick,
            reports=tuple(report.model_copy(deep=True) for report in reports),
        )


class BoundRoleTools:
    """A role capability handle; all calls still pass the central permission check."""

    __slots__ = ("__role", "__router")

    def __init__(self, role: AgentRole, router: "RoleToolRouter") -> None:
        self.__role = role
        self.__router = router

    @property
    def allowed_tools(self) -> tuple[str, ...]:
        """Advertise this role's immutable capability list."""
        return tuple(sorted(ROLE_TOOL_PERMISSIONS[self.__role]))

    def call(self, name: str, arguments: Mapping[str, Any] | None = None) -> RoleToolResult:
        """Invoke one schema-validated capability under the bound role identity."""
        return self.__router.call(self.__role, name, arguments or {})


class RoleToolRouter:
    """Trusted planning workspace enforcing tool, resource and dependency permissions."""

    def __init__(self, state: SimulationState) -> None:
        self.__state = state.model_copy(deep=True)
        self.__dispatcher = Dispatcher(self.__state)
        self.__actions: list[RescueAction | TransportAction] = []
        self.__route_requests: dict[str, RouteRequest] = {}
        self.__route_offers: dict[str, RouteOffer] = {}
        self.__support_requests: dict[str, SupportRequest] = {}
        self.__support_grants: dict[str, SupportGrant] = {}
        self.__reserved_support: set[str] = set()
        self.__used_grants: set[str] = set()
        self.records: list[dict[str, Any]] = []

    @property
    def tick(self) -> int:
        """Frozen decision tick exposed to the control plane."""
        return self.__state.tick

    def bind(self, role: AgentRole) -> BoundRoleTools:
        """Issue a capability handle for one role."""
        return BoundRoleTools(role, self)

    def register_route_request(self, request: RouteRequest) -> None:
        """Register a relayed request; Traffic cannot invent domain endpoints."""
        if request.id in self.__route_requests:
            raise ValueError("duplicate route request")
        self.__route_requests[request.id] = request.model_copy(deep=True)

    def route_offer(self, offer_id: str) -> RouteOffer | None:
        """Return a detached offer to the trusted relay."""
        offer = self.__route_offers.get(offer_id)
        return offer.model_copy(deep=True) if offer else None

    def support_request(self, request_id: str) -> SupportRequest | None:
        """Return a detached support request to the trusted relay."""
        request = self.__support_requests.get(request_id)
        return request.model_copy(deep=True) if request else None

    def support_grant(self, grant_id: str) -> SupportGrant | None:
        """Return a detached grant to the trusted relay."""
        grant = self.__support_grants.get(grant_id)
        return grant.model_copy(deep=True) if grant else None

    def actions(self) -> list[RescueAction | TransportAction]:
        """Return only actions already accepted on the private planning copy."""
        return [action.model_copy(deep=True) for action in self.__actions]

    def call(
        self, role: AgentRole, name: str, arguments: Mapping[str, Any] | None = None
    ) -> RoleToolResult:
        """Validate role, schema and domain constraints before executing a tool."""
        payload = dict(arguments or {})
        if name not in ROLE_TOOL_PERMISSIONS[role]:
            result = RoleToolResult(ok=False, code="permission_denied")
        elif name not in TOOL_ARGUMENTS:
            result = RoleToolResult(ok=False, code="unknown_tool")
        else:
            try:
                parsed = TOOL_ARGUMENTS[name].model_validate(payload)
            except ValidationError:
                result = RoleToolResult(ok=False, code="invalid_tool_arguments")
            else:
                result = self.__execute(role, name, parsed)
        self.records.append(
            {
                "tick": self.tick,
                "role": role.value,
                "name": name,
                "arguments": payload,
                "result": result.model_dump(mode="json"),
            }
        )
        return result

    def __execute(self, role: AgentRole, name: str, args: Model) -> RoleToolResult:
        if name == "inspect_building":
            incident = self.__state.incidents.get(args.incident_id)
            if incident is None or not (incident.trapped_people or incident.required_resources):
                return RoleToolResult(ok=False, code="not_visible")
            return RoleToolResult(
                ok=True,
                code="ok",
                data={
                    "id": incident.id,
                    "location": incident.location,
                    "severity": incident.severity,
                    "trapped_people": incident.trapped_people,
                    "required_resources": {
                        key.value: value for key, value in incident.required_resources.items()
                    },
                    "deadline": incident.deadline,
                    "work_remaining": incident.work_remaining,
                },
            )
        if name in ("request_excavator", "request_fire_truck"):
            kind = (
                ResourceType.EXCAVATOR if name == "request_excavator" else ResourceType.FIRE_TRUCK
            )
            incident = self.__state.incidents.get(args.incident_id)
            if incident is None or incident.required_resources.get(kind) != args.count:
                return RoleToolResult(ok=False, code="unsupported_request")
            request = SupportRequest(
                id=f"SR-{self.tick}-{len(self.__support_requests) + 1}",
                incident_id=incident.id,
                resource_type=kind,
                count=args.count,
            )
            self.__support_requests[request.id] = request
            return RoleToolResult(ok=True, code="requested", data=request.model_dump(mode="json"))
        if name == "get_support_resources":
            return RoleToolResult(
                ok=True,
                code="ok",
                data=[
                    {
                        "id": resource.id,
                        "type": resource.type.value,
                        "location": resource.location,
                        "capacity": resource.capacity,
                        "status": resource.status.value,
                    }
                    for resource in sorted(
                        self.__state.resources.values(), key=lambda item: item.id
                    )
                    if RESOURCE_OWNERS[resource.type] == AgentRole.LOGISTICS
                ],
            )
        if name == "authorize_support":
            return self.__authorize_support(args)
        if name == "get_road_status":
            road = self.__state.city.road(args.source, args.target)
            if road is None:
                return RoleToolResult(ok=False, code="unknown_road")
            return RoleToolResult(
                ok=True,
                code="ok",
                data={
                    "source": road.source,
                    "target": road.target,
                    "travel_time": road.travel_time,
                    "status": road.status.value,
                },
            )
        if name == "find_route":
            return self.__find_route(args)
        if name == "estimate_eta":
            offer = self.__route_offers.get(args.offer_id)
            if offer is None or offer.issued_at != self.tick:
                return RoleToolResult(ok=False, code="unknown_or_stale_offer")
            return RoleToolResult(
                ok=True, code="ok", data={"offer_id": offer.id, "eta": offer.travel_time}
            )
        if name == "get_patient_status":
            incident = self.__state.incidents.get(args.incident_id)
            if incident is None or not (incident.injured_people or incident.in_transit):
                return RoleToolResult(ok=False, code="not_visible")
            return RoleToolResult(
                ok=True,
                code="ok",
                data={
                    "id": incident.id,
                    "location": incident.location,
                    "injured_people": incident.injured_people,
                    "reserved_patients": incident.reserved_patients,
                    "in_transit": incident.in_transit,
                    "transportable_patients": (
                        incident.injured_people - incident.reserved_patients
                    ),
                    "deadline": incident.deadline,
                },
            )
        if name == "get_hospital_capacity":
            hospital = self.__state.hospitals.get(args.hospital_id)
            if hospital is None:
                return RoleToolResult(ok=False, code="unknown_hospital")
            return RoleToolResult(
                ok=True,
                code="ok",
                data={
                    "id": hospital.id,
                    "location": hospital.location,
                    "available_beds": hospital.available_beds,
                    "status": hospital.status.value,
                },
            )
        if name == "request_ambulance":
            incident = self.__state.incidents.get(args.incident_id)
            if incident is None or incident.injured_people - incident.reserved_patients <= 0:
                return RoleToolResult(ok=False, code="no_transportable_patients")
            return RoleToolResult(
                ok=True,
                code="ok",
                data=[
                    {
                        "id": resource.id,
                        "location": resource.location,
                        "capacity": resource.capacity,
                    }
                    for resource in sorted(
                        self.__state.resources.values(), key=lambda item: item.id
                    )
                    if resource.type == ResourceType.AMBULANCE
                    and resource.status == ResourceStatus.AVAILABLE
                    and not resource.task_id
                ],
            )
        if name == "transfer_patient":
            return self.__transfer(args)
        if name == "estimate_rescue_time":
            checked = self.__rescue_group(args)
            if isinstance(checked, RoleToolResult):
                return checked
            incident, resources, offers = checked
            power = sum(
                resource.capacity
                for resource in resources
                if resource.type in (ResourceType.RESCUE_TEAM, ResourceType.FIRE_TRUCK)
            )
            eta = max(offer.travel_time for offer in offers)
            duration = eta + math.ceil(incident.work_remaining / max(1, power))
            return RoleToolResult(
                ok=True,
                code="ok",
                data={"arrival_eta": eta, "completion_ticks": duration},
            )
        if name == "assign_rescue_team":
            checked = self.__rescue_group(args)
            if isinstance(checked, RoleToolResult):
                return checked
            incident, resources, _ = checked
            action = RescueAction(
                incident_id=incident.id,
                resource_ids=[resource.id for resource in resources],
            )
            result = self.__dispatcher.execute(action)
            if not result.accepted:
                return RoleToolResult(ok=False, code=result.code)
            self.__used_grants.update(args.support_grant_ids)
            self.__actions.append(action)
            return RoleToolResult(ok=True, code="scheduled", data={"task_id": result.task_id})
        raise RuntimeError(f"unhandled role tool: {role}:{name}")

    def __authorize_support(self, args: AuthorizeSupportArgs) -> RoleToolResult:
        request = self.__support_requests.get(args.request_id)
        if request is None:
            return RoleToolResult(ok=False, code="unknown_support_request")
        if len(args.resource_ids) != request.count or len(set(args.resource_ids)) != len(
            args.resource_ids
        ):
            return RoleToolResult(ok=False, code="invalid_resource_count")
        resources = []
        for resource_id in args.resource_ids:
            resource = self.__state.resources.get(resource_id)
            if (
                resource is None
                or resource.type != request.resource_type
                or RESOURCE_OWNERS[resource.type] != AgentRole.LOGISTICS
                or resource.status != ResourceStatus.AVAILABLE
                or resource.task_id
                or resource_id in self.__reserved_support
            ):
                return RoleToolResult(ok=False, code="resource_unavailable")
            resources.append(resource)
        grant = SupportGrant(
            id=f"SG-{self.tick}-{len(self.__support_grants) + 1}",
            request_id=request.id,
            incident_id=request.incident_id,
            resources=tuple(
                GrantedResource(
                    id=resource.id,
                    type=resource.type,
                    location=resource.location,
                    capacity=resource.capacity,
                )
                for resource in resources
            ),
            issued_at=self.tick,
        )
        self.__support_grants[grant.id] = grant
        self.__reserved_support.update(args.resource_ids)
        return RoleToolResult(ok=True, code="granted", data=grant.model_dump(mode="json"))

    def __find_route(self, args: RouteRequestArgs) -> RoleToolResult:
        request = self.__route_requests.get(args.request_id)
        if request is None:
            return RoleToolResult(ok=False, code="unknown_route_request")
        route = find_route(self.__state.city, request.source, request.target)
        if route is None:
            return RoleToolResult(ok=False, code="no_route")
        offer = RouteOffer(
            id=f"RO-{self.tick}-{len(self.__route_offers) + 1}",
            request_id=request.id,
            requester=request.requester,
            source=request.source,
            target=request.target,
            purpose=request.purpose,
            related_incident=request.related_incident,
            nodes=tuple(route.nodes),
            travel_time=route.travel_time,
            issued_at=self.tick,
        )
        self.__route_offers[offer.id] = offer
        return RoleToolResult(ok=True, code="route_found", data=offer.model_dump(mode="json"))

    def __valid_offer(
        self,
        offer_id: str,
        requester: AgentRole,
        source: str,
        target: str,
        purpose: Literal["rescue", "pickup", "delivery"],
        incident_id: str,
    ) -> RouteOffer | None:
        offer = self.__route_offers.get(offer_id)
        if (
            offer is None
            or offer.issued_at != self.tick
            or offer.requester != requester
            or offer.source != source
            or offer.target != target
            or offer.purpose != purpose
            or offer.related_incident != incident_id
        ):
            return None
        return offer

    def __transfer(self, args: TransferArgs) -> RoleToolResult:
        incident = self.__state.incidents.get(args.incident_id)
        resource = self.__state.resources.get(args.resource_id)
        hospital = self.__state.hospitals.get(args.hospital_id)
        if incident is None or resource is None or hospital is None:
            return RoleToolResult(ok=False, code="unknown_target")
        if RESOURCE_OWNERS.get(resource.type) != AgentRole.MEDICAL:
            return RoleToolResult(ok=False, code="resource_permission_denied")
        pickup = self.__valid_offer(
            args.pickup_offer_id,
            AgentRole.MEDICAL,
            resource.location,
            incident.location,
            "pickup",
            incident.id,
        )
        delivery = self.__valid_offer(
            args.delivery_offer_id,
            AgentRole.MEDICAL,
            incident.location,
            hospital.location,
            "delivery",
            incident.id,
        )
        if pickup is None or delivery is None:
            return RoleToolResult(ok=False, code="route_authorization_required")
        if self.tick + pickup.travel_time + delivery.travel_time + 2 > incident.deadline:
            return RoleToolResult(ok=False, code="deadline_infeasible")
        action = TransportAction(
            incident_id=incident.id,
            resource_id=resource.id,
            hospital_id=hospital.id,
            patients=args.patients,
        )
        result = self.__dispatcher.execute(action)
        if not result.accepted:
            return RoleToolResult(ok=False, code=result.code)
        self.__actions.append(action)
        return RoleToolResult(ok=True, code="scheduled", data={"task_id": result.task_id})

    def __rescue_group(
        self, args: RescueEstimateArgs
    ) -> tuple[Any, list[Any], list[RouteOffer]] | RoleToolResult:
        incident = self.__state.incidents.get(args.incident_id)
        if incident is None:
            return RoleToolResult(ok=False, code="unknown_incident")
        resources = []
        for resource_id in args.rescue_team_ids:
            resource = self.__state.resources.get(resource_id)
            if resource is None or RESOURCE_OWNERS.get(resource.type) != AgentRole.RESCUE:
                return RoleToolResult(ok=False, code="resource_permission_denied")
            resources.append(resource)
        for grant_id in args.support_grant_ids:
            grant = self.__support_grants.get(grant_id)
            if (
                grant is None
                or grant.incident_id != incident.id
                or grant.issued_at != self.tick
                or grant_id in self.__used_grants
            ):
                return RoleToolResult(ok=False, code="support_authorization_required")
            resources.extend(self.__state.resources[item.id] for item in grant.resources)
        if len({resource.id for resource in resources}) != len(resources):
            return RoleToolResult(ok=False, code="duplicate_resource_id")
        counts = Counter(resource.type for resource in resources)
        if counts != Counter(incident.required_resources):
            return RoleToolResult(ok=False, code="incomplete_resource_group")
        if any(
            resource.status != ResourceStatus.AVAILABLE or resource.task_id
            for resource in resources
        ):
            return RoleToolResult(ok=False, code="resource_unavailable")
        offers = [self.__route_offers.get(key) for key in args.route_offer_ids]
        if any(offer is None for offer in offers):
            return RoleToolResult(ok=False, code="route_authorization_required")
        valid_offers = [offer for offer in offers if offer is not None]
        authorized_sources = {
            offer.source
            for offer in valid_offers
            if offer.issued_at == self.tick
            and offer.requester == AgentRole.RESCUE
            and offer.target == incident.location
            and offer.purpose == "rescue"
            and offer.related_incident == incident.id
        }
        if {resource.location for resource in resources} - authorized_sources:
            return RoleToolResult(ok=False, code="route_authorization_required")
        return incident, resources, valid_offers
