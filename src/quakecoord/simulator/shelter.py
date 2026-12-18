"""Shelter infrastructure; evacuation policy is deliberately outside Phase 1."""

from pydantic import model_validator

from quakecoord.simulator.base import Count, Identifier, Model
from quakecoord.simulator.hospital import FacilityStatus


class Shelter(Model):
    """Configured shelter occupancy and available spaces."""

    id: Identifier
    location: Identifier
    capacity: Count
    occupants: Count = 0
    status: FacilityStatus = FacilityStatus.OPEN

    @model_validator(mode="after")
    def valid_occupancy(self) -> "Shelter":
        """Reject over-capacity input fixtures."""
        if self.occupants > self.capacity:
            raise ValueError("shelter occupants exceed capacity")
        return self

    @property
    def available_spaces(self) -> int:
        """Return available space at an open shelter."""
        return self.capacity - self.occupants if self.status == FacilityStatus.OPEN else 0
