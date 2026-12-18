"""Medical agent with patient, ambulance and hospital information but no roads."""

from quakecoord.agents.base import AgentRole, BaseRoleAgent
from quakecoord.agents.observations import MedicalObservation
from quakecoord.coordination.dependency import (
    MedicalIntent,
    RouteOffer,
    RouteRequest,
    SituationReport,
)
from quakecoord.simulator.hospital import FacilityStatus
from quakecoord.simulator.resource import ResourceStatus
from quakecoord.tools.role_gateway import BoundRoleTools


class MedicalAgent(BaseRoleAgent):
    """Transport patients only after Traffic supplies two valid routes."""

    def __init__(self) -> None:
        super().__init__(AgentRole.MEDICAL)

    def reports(self, observation: MedicalObservation) -> list[SituationReport]:
        """Publish unreserved patient demand, not road or rescue facts."""
        self.observed(observation.tick)
        reports = [
            SituationReport(
                report_id=f"REP-medical-{observation.tick}-{incident.id}",
                sender="medical",
                incident_id=incident.id,
                severity=incident.severity,
                affected_people=incident.transportable_patients,
                deadline=incident.deadline,
                capability="patient_transport",
            )
            for incident in observation.incidents
            if incident.status == "ACTIVE" and incident.transportable_patients > 0
        ]
        self.sent(len(reports))
        return reports

    def prepare(
        self, incident_id: str, observation: MedicalObservation, tools: BoundRoleTools
    ) -> MedicalIntent | None:
        """Select candidates without inferring or reading any road topology."""
        incident = next((item for item in observation.incidents if item.id == incident_id), None)
        if incident is None or incident.transportable_patients <= 0:
            return None
        patient = tools.call("get_patient_status", {"incident_id": incident.id})
        ambulances = tools.call("request_ambulance", {"incident_id": incident.id})
        self.called_tool(2)
        if not patient.ok or not ambulances.ok or not isinstance(ambulances.data, list):
            return None
        ambulance_ids = tuple(item["id"] for item in ambulances.data)
        hospitals = []
        for hospital in observation.hospitals:
            if hospital.status != FacilityStatus.OPEN or hospital.available_beds <= 0:
                continue
            capacity = tools.call("get_hospital_capacity", {"hospital_id": hospital.id})
            self.called_tool()
            if capacity.ok:
                hospitals.append(hospital.id)
        if not ambulance_ids or not hospitals:
            return None
        return MedicalIntent(
            incident_id=incident.id,
            incident_location=incident.location,
            deadline=incident.deadline,
            patients=incident.transportable_patients,
            ambulance_ids=ambulance_ids,
            hospital_ids=tuple(hospitals),
        )

    def route_requests(
        self, intent: MedicalIntent, observation: MedicalObservation
    ) -> list[RouteRequest]:
        """Ask Traffic for candidate pickup and delivery routes."""
        ambulances = {item.id: item for item in observation.ambulances}
        hospitals = {item.id: item for item in observation.hospitals}
        requests = []
        for resource_id in intent.ambulance_ids:
            resource = ambulances[resource_id]
            requests.append(
                RouteRequest(
                    id=f"RR-pickup-{observation.tick}-{intent.incident_id}-{resource_id}",
                    requester=AgentRole.MEDICAL,
                    source=resource.location,
                    target=intent.incident_location,
                    purpose="pickup",
                    related_incident=intent.incident_id,
                )
            )
        for hospital_id in intent.hospital_ids:
            hospital = hospitals[hospital_id]
            requests.append(
                RouteRequest(
                    id=f"RR-delivery-{observation.tick}-{intent.incident_id}-{hospital_id}",
                    requester=AgentRole.MEDICAL,
                    source=intent.incident_location,
                    target=hospital.location,
                    purpose="delivery",
                    related_incident=intent.incident_id,
                )
            )
        self.sent(len(requests))
        return requests

    def execute(
        self,
        intent: MedicalIntent,
        observation: MedicalObservation,
        offers: list[RouteOffer],
        tools: BoundRoleTools,
    ) -> bool:
        """Choose the best feasible pair from Traffic offers and commit transport."""
        ambulances = {item.id: item for item in observation.ambulances}
        hospitals = {item.id: item for item in observation.hospitals}
        pickups = {offer.source: offer for offer in offers if offer.purpose == "pickup"}
        deliveries = {offer.target: offer for offer in offers if offer.purpose == "delivery"}
        candidates = []
        for resource_id in intent.ambulance_ids:
            ambulance = ambulances[resource_id]
            if ambulance.status != ResourceStatus.AVAILABLE or ambulance.task_id:
                continue
            pickup = pickups.get(ambulance.location)
            if pickup is None:
                continue
            for hospital_id in intent.hospital_ids:
                hospital = hospitals[hospital_id]
                delivery = deliveries.get(hospital.location)
                patients = min(intent.patients, ambulance.capacity, hospital.available_beds)
                if delivery is None or patients <= 0:
                    continue
                duration = pickup.travel_time + delivery.travel_time + 2
                if observation.tick + duration <= intent.deadline:
                    candidates.append(
                        (duration, hospital_id, resource_id, patients, pickup, delivery)
                    )
        if not candidates:
            return False
        _, hospital_id, resource_id, patients, pickup, delivery = min(candidates)
        result = tools.call(
            "transfer_patient",
            {
                "incident_id": intent.incident_id,
                "resource_id": resource_id,
                "hospital_id": hospital_id,
                "patients": patients,
                "pickup_offer_id": pickup.id,
                "delivery_offer_id": delivery.id,
            },
        )
        self.called_tool()
        return result.ok
