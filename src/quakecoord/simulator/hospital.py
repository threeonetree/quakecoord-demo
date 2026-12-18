"""Hospital admission and reservation capacity."""

from enum import StrEnum

from quakecoord.simulator.base import Count, Identifier, Model


class FacilityStatus(StrEnum):
    """Availability of a hospital or shelter."""

    OPEN = "OPEN"
    FAILED = "FAILED"


class Hospital(Model):
    """Beds means occupied beds; capacity is usable total, reservations are separate.

    Damage may reduce capacity below existing occupancy. Existing treated patients
    remain accounted for; no new admissions are allowed while overloaded.
    """

    id: Identifier
    location: Identifier
    beds: Count = 0
    capacity: Count
    reserved_beds: Count = 0
    status: FacilityStatus = FacilityStatus.OPEN

    @property
    def available_beds(self) -> int:
        """Return unreserved admission capacity, zero for failed hospitals."""
        if self.status != FacilityStatus.OPEN:
            return 0
        return max(0, self.capacity - self.beds - self.reserved_beds)
