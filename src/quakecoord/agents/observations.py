"""Strict role-scoped observations built by the trusted control plane."""

from typing import Literal

from pydantic import Field

from quakecoord.simulator.base import Count, Identifier, Model, PositiveCount
from quakecoord.simulator.city_map import RoadStatus
from quakecoord.simulator.hospital import FacilityStatus
from quakecoord.simulator.incident import IncidentStatus, IncidentType
from quakecoord.simulator.resource import ResourceStatus, ResourceType


class RescueIncidentView(Model):
    """Building facts useful to rescue, excluding medical and road state."""

    id: Identifier
    location: Identifier
    type: IncidentType
    severity: int = Field(ge=1, le=5)
    trapped_people: Count
    required_resources: dict[ResourceType, PositiveCount]
    deadline: PositiveCount
    work_remaining: Count
    status: IncidentStatus
    rescue_task_active: bool


class RescueTeamView(Model):
    """Only resources directly controlled by Rescue."""

    id: Identifier
    location: Identifier
    capacity: PositiveCount
    status: ResourceStatus
    task_id: str | None = None


class RescueObservation(Model):
    """Rescue cannot see roads, hospitals, ambulances or patient queues."""

    tick: Count
    incidents: tuple[RescueIncidentView, ...]
    rescue_teams: tuple[RescueTeamView, ...]


class MedicalIncidentView(Model):
    """Patient facts useful to Medical, excluding trapped-person work details."""

    id: Identifier
    location: Identifier
    severity: int = Field(ge=1, le=5)
    injured_people: Count
    reserved_patients: Count
    in_transit: Count
    deadline: PositiveCount
    status: IncidentStatus

    @property
    def transportable_patients(self) -> int:
        """Patients not already reserved for an active ambulance task."""
        return self.injured_people - self.reserved_patients


class AmbulanceView(Model):
    """Medical-owned mobile capacity."""

    id: Identifier
    location: Identifier
    capacity: PositiveCount
    status: ResourceStatus
    task_id: str | None = None


class HospitalView(Model):
    """Current medical capacity without unrelated facility internals."""

    id: Identifier
    location: Identifier
    capacity: Count
    occupied_beds: Count
    reserved_beds: Count
    available_beds: Count
    status: FacilityStatus


class MedicalObservation(Model):
    """Medical cannot see roads, rescue requirements or support inventory."""

    tick: Count
    incidents: tuple[MedicalIncidentView, ...]
    ambulances: tuple[AmbulanceView, ...]
    hospitals: tuple[HospitalView, ...]


class RoadView(Model):
    """Traffic-visible topology and live road condition."""

    source: Identifier
    target: Identifier
    travel_time: PositiveCount
    status: RoadStatus


class TrafficObservation(Model):
    """Traffic cannot see people, hospitals, incident priority or resource types."""

    tick: Count
    nodes: tuple[Identifier, ...]
    roads: tuple[RoadView, ...]


class SupportResourceView(Model):
    """Logistics-owned heavy and fire response resource."""

    id: Identifier
    type: Literal[ResourceType.EXCAVATOR, ResourceType.FIRE_TRUCK]
    location: Identifier
    capacity: PositiveCount
    status: ResourceStatus
    task_id: str | None = None


class LogisticsObservation(Model):
    """Logistics inventory view contains no incident, patient or road details."""

    tick: Count
    support_resources: tuple[SupportResourceView, ...]


class CoordinatorReportView(Model):
    """A fact deliberately published by a professional agent."""

    report_id: Identifier
    sender: Literal["rescue", "medical", "traffic", "logistics"]
    incident_id: str | None = None
    severity: int | None = Field(default=None, ge=1, le=5)
    affected_people: Count = 0
    deadline: int | None = Field(default=None, gt=0)
    capability: str


class CoordinatorObservation(Model):
    """Coordinator sees reports only, never a reconstructed global snapshot."""

    tick: Count
    reports: tuple[CoordinatorReportView, ...]


class GlobalIncidentView(Model):
    """All current incident facts exposed only by the full-observation ablation."""

    id: Identifier
    location: Identifier
    type: IncidentType
    severity: int = Field(ge=1, le=5)
    trapped_people: Count
    injured_people: Count
    reserved_patients: Count
    in_transit: Count
    required_resources: dict[ResourceType, PositiveCount]
    deadline: PositiveCount
    work_remaining: Count
    status: IncidentStatus


class GlobalResourceView(Model):
    """Every response resource, regardless of its production ownership boundary."""

    id: Identifier
    type: ResourceType
    location: Identifier
    capacity: PositiveCount
    status: ResourceStatus
    task_id: str | None = None


class GlobalTaskView(Model):
    """Current assignment state without future simulator events or accounting fields."""

    id: Identifier
    kind: Literal["rescue", "transport", "move"]
    resource_ids: tuple[Identifier, ...]
    destination: Identifier
    incident_id: str | None = None
    hospital_id: str | None = None
    patients: Count
    stage: Literal["travel", "pickup", "delivery"]
    status: Literal["ACTIVE", "COMPLETED", "CANCELLED", "EXPIRED", "STOPPED"]


class ShelterView(Model):
    """Current shelter availability included in the full-observation treatment."""

    id: Identifier
    location: Identifier
    capacity: Count
    occupants: Count
    available_spaces: Count
    status: FacilityStatus


class FullObservation(Model):
    """Lossless current operational state used only for the Phase 9 ablation.

    Future event schedules, engine metrics and mutable simulator instances remain excluded.
    """

    tick: Count
    incidents: tuple[GlobalIncidentView, ...]
    resources: tuple[GlobalResourceView, ...]
    hospitals: tuple[HospitalView, ...]
    shelters: tuple[ShelterView, ...]
    roads: tuple[RoadView, ...]
    tasks: tuple[GlobalTaskView, ...]
