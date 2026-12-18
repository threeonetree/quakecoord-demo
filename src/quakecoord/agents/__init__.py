"""Single baseline and isolated professional agents."""

from quakecoord.agents.base import AgentRole
from quakecoord.agents.coordinator import CoordinatorAgent
from quakecoord.agents.logistics import LogisticsAgent
from quakecoord.agents.medical import MedicalAgent
from quakecoord.agents.rescue import RescueAgent
from quakecoord.agents.traffic import TrafficAgent

__all__ = [
    "AgentRole",
    "CoordinatorAgent",
    "LogisticsAgent",
    "MedicalAgent",
    "RescueAgent",
    "TrafficAgent",
]
