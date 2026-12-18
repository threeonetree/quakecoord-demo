"""Shared role identity and private per-agent runtime state."""

import hashlib
from enum import StrEnum
from importlib.resources import files
from typing import Any

from pydantic import Field

from quakecoord.simulator.base import Model


class AgentRole(StrEnum):
    """The five Phase 3 agents; the control plane is deliberately not an agent."""

    COORDINATOR = "coordinator"
    RESCUE = "rescue"
    MEDICAL = "medical"
    TRAFFIC = "traffic"
    LOGISTICS = "logistics"


class AgentLocalState(Model):
    """State owned by exactly one agent and containing no simulator objects."""

    role: AgentRole
    turns: int = 0
    observations_received: int = 0
    full_observations_received: int = 0
    messages_sent: int = 0
    messages_received: int = 0
    blackboard_writes: int = 0
    blackboard_reads: int = 0
    tool_calls: int = 0
    last_tick: int | None = Field(default=None, ge=0)
    memory: dict[str, Any] = Field(default_factory=dict)


class BaseRoleAgent:
    """Load an independent prompt and keep only local, serializable state."""

    role: AgentRole

    def __init__(self, role: AgentRole) -> None:
        self.role = role
        self.prompt = files("quakecoord.agents").joinpath(f"prompts/{role.value}.md").read_text()
        self.state = AgentLocalState(role=role)

    def observed(self, tick: int) -> None:
        """Record receipt without retaining a reference to the observation producer."""
        self.state.observations_received += 1
        self.state.turns += 1
        self.state.last_tick = tick

    def received_full_observation(self, observation: Model) -> None:
        """Record full-state exposure without retaining a mutable simulator object."""
        self.state.full_observations_received += 1
        self.state.memory["last_full_observation_sha256"] = hashlib.sha256(
            observation.model_dump_json().encode()
        ).hexdigest()

    def sent(self, count: int = 1) -> None:
        """Record an outbound dependency exchange."""
        self.state.messages_sent += count

    def received(self, count: int = 1) -> None:
        """Record an inbound dependency exchange."""
        self.state.messages_received += count

    def published(self, count: int = 1) -> None:
        """Record explicit publications to the shared coordination blackboard."""
        self.state.blackboard_writes += count

    def read_blackboard(self, count: int = 1) -> None:
        """Record bounded reads from the shared coordination blackboard."""
        self.state.blackboard_reads += count

    def called_tool(self, count: int = 1) -> None:
        """Record calls made through this role's capability gateway."""
        self.state.tool_calls += count

    def metadata(self) -> dict[str, Any]:
        """Return prompt identity and detached local counters."""
        return {
            "role": self.role.value,
            "prompt_sha256": hashlib.sha256(self.prompt.encode()).hexdigest(),
            "local_state": self.state.model_dump(mode="json"),
        }
