"""Validated undirected city road network."""

from enum import StrEnum

from pydantic import Field, model_validator

from quakecoord.simulator.base import Identifier, Model, PositiveCount


class RoadStatus(StrEnum):
    """Routing state; congestion doubles entry travel time."""

    OPEN = "OPEN"
    CONGESTED = "CONGESTED"
    BLOCKED = "BLOCKED"


class Road(Model):
    """Integer travel times in simulation ticks."""

    source: Identifier
    target: Identifier
    travel_time: PositiveCount = 1
    status: RoadStatus = RoadStatus.OPEN

    @model_validator(mode="after")
    def no_self_loop(self) -> "Road":
        """Reject self loops, which obscure physical position semantics."""
        if self.source == self.target:
            raise ValueError("road endpoints must differ")
        return self

    @property
    def key(self) -> tuple[str, str]:
        """Canonical undirected road identifier."""
        return tuple(sorted((self.source, self.target)))

    @property
    def effective_time(self) -> int:
        """Entry duration; callers must separately reject blocked roads."""
        return self.travel_time * (2 if self.status == RoadStatus.CONGESTED else 1)


class CityMap(Model):
    """No implicit nodes or duplicate undirected edges."""

    nodes: list[Identifier]
    roads: list[Road] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_network(self) -> "CityMap":
        """Validate node uniqueness and all edge references."""
        if not self.nodes or len(set(self.nodes)) != len(self.nodes):
            raise ValueError("nodes must be nonempty and unique")
        keys = [road.key for road in self.roads]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate undirected road")
        if any(r.source not in self.nodes or r.target not in self.nodes for r in self.roads):
            raise ValueError("road references unknown node")
        return self

    def road(self, source: str, target: str) -> Road | None:
        """Look up an edge without exposing a graph implementation."""
        key = tuple(sorted((source, target)))
        return next((r for r in self.roads if r.key == key), None)
