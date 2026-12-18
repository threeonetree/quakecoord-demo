"""Tamper-evident auction traces and semantic negotiation replay."""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, ValidationError, model_validator

from quakecoord.coordination.message import AgentMessage, MessageType
from quakecoord.coordination.replay import replay_communication
from quakecoord.simulator.base import Count, Model, PositiveCount
from quakecoord.tools.auction import AuctionResult, ResourceBid, ScoreAuction

NEGOTIATION_FILE = "negotiations.jsonl"
NEGOTIATION_MANIFEST_FILE = "negotiation_manifest.json"
MessageIdentifier = Annotated[str, Field(pattern=r"^M[0-9]{6,}$")]


class AuctionAudit(Model):
    """One fully replayable Contract-Net-style resource auction."""

    schema_version: Literal["phase5-v1"] = "phase5-v1"
    auction_id: str = Field(pattern=r"^A[0-9]{6,}$")
    sequence: PositiveCount
    tick: Count
    bids: tuple[ResourceBid, ...] = Field(min_length=2)
    result: AuctionResult
    request_message_ids: tuple[MessageIdentifier, ...]
    proposal_message_ids: tuple[MessageIdentifier, ...]
    bid_message_ids: tuple[MessageIdentifier, ...]
    response_message_ids: tuple[MessageIdentifier, ...]

    @model_validator(mode="after")
    def complete_round(self) -> "AuctionAudit":
        """Require one request/proposal/bid/response chain per bidder."""
        if self.auction_id != f"A{self.sequence:06d}":
            raise ValueError("auction_id must match sequence")
        expected = len(self.bids)
        groups = (
            self.request_message_ids,
            self.proposal_message_ids,
            self.bid_message_ids,
            self.response_message_ids,
        )
        if any(len(group) != expected for group in groups):
            raise ValueError("incomplete negotiation message chain")
        all_ids = [message_id for group in groups for message_id in group]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("duplicate negotiation message reference")
        return self


class NegotiationManifest(Model):
    """Count and hash for saved auction audits."""

    schema_version: Literal["phase5-v1"] = "phase5-v1"
    negotiation_file: Literal["negotiations.jsonl"] = NEGOTIATION_FILE
    negotiation_count: Count
    negotiation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class NegotiationReplay(Model):
    """Validated replay result."""

    audits: tuple[AuctionAudit, ...]


def write_negotiation_timeline(
    directory: str | Path, audits: list[AuctionAudit]
) -> NegotiationManifest:
    """Write canonical auction JSONL and a tamper-evident manifest."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    data = "".join(
        json.dumps(audit.model_dump(mode="json"), sort_keys=True, ensure_ascii=False) + "\n"
        for audit in audits
    ).encode()
    (root / NEGOTIATION_FILE).write_bytes(data)
    manifest = NegotiationManifest(
        negotiation_count=len(audits),
        negotiation_sha256=hashlib.sha256(data).hexdigest(),
    )
    (root / NEGOTIATION_MANIFEST_FILE).write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _messages_by_id(messages: tuple[AgentMessage, ...]) -> dict[str, AgentMessage]:
    return {message.message_id: message for message in messages}


def replay_negotiations(directory: str | Path) -> NegotiationReplay:
    """Recompute every auction and revalidate its four-message protocol chains."""
    root = Path(directory)
    manifest = NegotiationManifest.model_validate_json(
        (root / NEGOTIATION_MANIFEST_FILE).read_text(encoding="utf-8")
    )
    data = (root / manifest.negotiation_file).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest.negotiation_sha256:
        raise ValueError("negotiation hash mismatch")
    audits = []
    for line_number, line in enumerate(data.decode().splitlines(), start=1):
        try:
            audits.append(AuctionAudit.model_validate_json(line))
        except (ValidationError, ValueError) as error:
            raise ValueError(f"invalid negotiation line at {line_number}") from error
    if len(audits) != manifest.negotiation_count:
        raise ValueError("negotiation count mismatch")

    messages = _messages_by_id(replay_communication(root).messages)
    for sequence, audit in enumerate(audits, start=1):
        if audit.sequence != sequence:
            raise ValueError("non-contiguous negotiation sequence")
        replayed = ScoreAuction.resolve(
            audit.result.resource_type,
            audit.result.available_resource_ids,
            audit.bids,
        )
        if replayed != audit.result:
            raise ValueError("negotiation result mismatch")
        accepted = {allocation.bid_id for allocation in audit.result.allocations}
        chains = zip(
            audit.bids,
            audit.request_message_ids,
            audit.proposal_message_ids,
            audit.bid_message_ids,
            audit.response_message_ids,
            strict=True,
        )
        for bid, request_id, proposal_id, bid_id, response_id in chains:
            try:
                request = messages[request_id]
                proposal = messages[proposal_id]
                bid_message = messages[bid_id]
                response = messages[response_id]
            except KeyError as error:
                raise ValueError("negotiation references unknown message") from error
            if (
                request.type != MessageType.REQUEST
                or proposal.type != MessageType.PROPOSAL
                or bid_message.type != MessageType.BID
            ):
                raise ValueError("negotiation message has wrong type")
            expected_response = MessageType.ACCEPT if bid.id in accepted else MessageType.REJECT
            if response.type != expected_response:
                raise ValueError("negotiation response does not match allocation")
            if bid_message.content.get("bid") != bid.model_dump(mode="json"):
                raise ValueError("negotiation bid payload mismatch")
            chain_messages = (request, proposal, bid_message, response)
            if any(message.timestamp != audit.tick for message in chain_messages):
                raise ValueError("negotiation message tick mismatch")
    return NegotiationReplay(audits=tuple(audits))
