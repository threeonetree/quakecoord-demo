"""Phase 5 score auction invariants and order-independence tests."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from quakecoord.agents.base import AgentRole
from quakecoord.simulator.resource import ResourceType
from quakecoord.tools.auction import ResourceBid, ScoreAuction


def bid(
    bid_id: str,
    task_id: str,
    order: int,
    *,
    severity: int,
    people: int,
    urgency: float,
    probability: float,
    quantity: int = 1,
) -> ResourceBid:
    """Build one valid excavator bid."""
    return ResourceBid(
        id=bid_id,
        task_id=task_id,
        request_id=f"REQ-{task_id}",
        bidder=AgentRole.RESCUE,
        resource_type=ResourceType.EXCAVATOR,
        quantity=quantity,
        severity=severity,
        affected_people=people,
        urgency=urgency,
        expected_success_probability=probability,
        submitted_order=order,
    )


def test_higher_score_wins_even_when_submitted_second():
    first = bid("B-first", "I-first", 1, severity=5, people=4, urgency=0.05, probability=0.5)
    second = bid("B-best", "I-best", 2, severity=4, people=6, urgency=0.05, probability=0.9)
    result = ScoreAuction.resolve(ResourceType.EXCAVATOR, ["E-0"], [first, second])

    assert result.conflict_detected is True
    assert result.allocations[0].task_id == "I-best"
    assert result.rejected_bid_ids == ("B-first",)
    assert result.duplicate_allocation_count == 0


def test_reversing_arrival_order_does_not_change_the_winner():
    low = bid("B-low", "I-low", 1, severity=3, people=2, urgency=0.1, probability=0.5)
    high = bid("B-high", "I-high", 2, severity=5, people=4, urgency=0.1, probability=0.9)
    forward = ScoreAuction.resolve(ResourceType.EXCAVATOR, ["E-0"], [low, high])
    reversed_ = ScoreAuction.resolve(ResourceType.EXCAVATOR, ["E-0"], [high, low])
    assert forward.allocations == reversed_.allocations


def test_bundle_is_all_or_nothing_and_resources_are_unique():
    large = bid(
        "B-large",
        "I-large",
        1,
        severity=5,
        people=10,
        urgency=0.2,
        probability=0.9,
        quantity=2,
    )
    small = bid("B-small", "I-small", 2, severity=4, people=4, urgency=0.1, probability=0.8)
    result = ScoreAuction.resolve(
        ResourceType.EXCAVATOR,
        ["E-1", "E-0"],
        [large, small],
    )
    assert result.allocations[0].resource_ids == ("E-0", "E-1")
    assert result.rejected_bid_ids == ("B-small",)


def test_invalid_or_duplicate_auction_inputs_are_rejected():
    valid = bid("B", "I", 1, severity=5, people=2, urgency=0.1, probability=0.8)
    with pytest.raises(ValueError, match="duplicate available resource"):
        ScoreAuction.resolve(ResourceType.EXCAVATOR, ["E", "E"], [valid])
    with pytest.raises(ValueError, match="mixed resource types"):
        ScoreAuction.resolve(ResourceType.FIRE_TRUCK, ["F"], [valid])
    with pytest.raises(ValidationError):
        bid("bad", "I-bad", 1, severity=5, people=2, urgency=0.1, probability=0.0)


def test_auction_can_be_the_first_quakecoord_submodule_imported():
    source = str(Path(__file__).parents[2] / "src")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        part for part in (source, environment.get("PYTHONPATH")) if part
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from quakecoord.tools.auction import ScoreAuction; print(ScoreAuction.__name__)",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ScoreAuction"
