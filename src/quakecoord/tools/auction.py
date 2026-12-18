"""Deterministic score-based bundle auction for scarce emergency resources."""

import math
from typing import Annotated, Literal

from pydantic import Field, model_validator

from quakecoord.agents.base import AgentRole
from quakecoord.simulator.base import Identifier, Model, PositiveCount
from quakecoord.simulator.resource import ResourceType

Probability = Annotated[float, Field(gt=0.0, le=1.0, strict=True)]
Urgency = Annotated[float, Field(gt=0.0, strict=True)]
AuctionResourceType = Literal[ResourceType.EXCAVATOR, ResourceType.FIRE_TRUCK]


class ResourceBid(Model):
    """One task's indivisible request and its explainable priority factors."""

    id: Identifier
    task_id: Identifier
    request_id: Identifier
    bidder: AgentRole
    resource_type: AuctionResourceType
    quantity: PositiveCount
    severity: int = Field(ge=1, le=5, strict=True)
    affected_people: PositiveCount
    urgency: Urgency
    expected_success_probability: Probability
    submitted_order: PositiveCount
    priority_score: float = Field(default=1.0, gt=0.0)

    @model_validator(mode="before")
    @classmethod
    def score_matches_factors(cls, value: object) -> object:
        """Compute the score and reject a serialized trace that changes it."""
        if not isinstance(value, dict):
            return value
        data = dict(value)
        try:
            score = (
                data["severity"]
                * data["affected_people"]
                * data["urgency"]
                * data["expected_success_probability"]
            )
        except (KeyError, TypeError):
            return value
        supplied = data.get("priority_score")
        if supplied is not None and not math.isclose(supplied, score, rel_tol=1e-12):
            raise ValueError("priority_score does not match factors")
        data["priority_score"] = score
        return data


class AuctionAllocation(Model):
    """An accepted all-or-nothing resource bundle for one task."""

    bid_id: Identifier
    task_id: Identifier
    request_id: Identifier
    resource_ids: tuple[Identifier, ...] = Field(min_length=1)
    priority_score: float = Field(gt=0.0)


class AuctionResult(Model):
    """Complete deterministic resolution, including every rejected bid."""

    resource_type: AuctionResourceType
    conflict_detected: bool
    available_resource_ids: tuple[Identifier, ...]
    allocations: tuple[AuctionAllocation, ...]
    rejected_bid_ids: tuple[Identifier, ...]

    @model_validator(mode="after")
    def resources_are_unique(self) -> "AuctionResult":
        """Make duplicate allocation structurally invalid."""
        allocated = [
            resource_id
            for allocation in self.allocations
            for resource_id in allocation.resource_ids
        ]
        if len(allocated) != len(set(allocated)):
            raise ValueError("duplicate resource allocation")
        if not set(allocated).issubset(self.available_resource_ids):
            raise ValueError("allocation references unavailable resource")
        accepted = {allocation.bid_id for allocation in self.allocations}
        if accepted & set(self.rejected_bid_ids):
            raise ValueError("bid cannot be accepted and rejected")
        return self

    @property
    def duplicate_allocation_count(self) -> int:
        """Expose the acceptance metric directly."""
        allocated = [
            resource_id
            for allocation in self.allocations
            for resource_id in allocation.resource_ids
        ]
        return len(allocated) - len(set(allocated))


class ScoreAuction:
    """Resolve whole bundles by score, never by first-come-first-served order."""

    @staticmethod
    def resolve(
        resource_type: AuctionResourceType,
        available_resource_ids: list[str] | tuple[str, ...],
        bids: list[ResourceBid] | tuple[ResourceBid, ...],
    ) -> AuctionResult:
        """Allocate sorted resource IDs to the highest scoring feasible bids."""
        resources = tuple(sorted(available_resource_ids))
        if len(resources) != len(set(resources)):
            raise ValueError("duplicate available resource")
        if not bids:
            raise ValueError("auction requires bids")
        if any(bid.resource_type != resource_type for bid in bids):
            raise ValueError("mixed resource types")
        for field in ("id", "task_id", "request_id"):
            values = [getattr(bid, field) for bid in bids]
            if len(values) != len(set(values)):
                raise ValueError(f"duplicate bid {field}")

        # submitted_order is deliberately absent: score and stable task identity
        # determine the result, so reversing arrival order cannot change a winner.
        ranked = sorted(
            bids,
            key=lambda bid: (-bid.priority_score, bid.task_id, bid.id),
        )
        remaining = list(resources)
        allocations = []
        rejected = []
        for bid in ranked:
            if bid.quantity > len(remaining):
                rejected.append(bid.id)
                continue
            selected = tuple(remaining[: bid.quantity])
            del remaining[: bid.quantity]
            allocations.append(
                AuctionAllocation(
                    bid_id=bid.id,
                    task_id=bid.task_id,
                    request_id=bid.request_id,
                    resource_ids=selected,
                    priority_score=bid.priority_score,
                )
            )
        return AuctionResult(
            resource_type=resource_type,
            conflict_detected=sum(bid.quantity for bid in bids) > len(resources),
            available_resource_ids=resources,
            allocations=tuple(allocations),
            rejected_bid_ids=tuple(sorted(rejected)),
        )
