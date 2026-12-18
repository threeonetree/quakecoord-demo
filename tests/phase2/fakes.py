"""Offline protocol fixture only; MUST NOT be reported as model performance."""

import json
from typing import Any

from quakecoord.agents.model import ModelReply, RequestReceipt, ToolCall
from quakecoord.baselines.heuristic import HeuristicCommander
from quakecoord.simulator.state import SimulationState
from quakecoord.tools.commander import CommanderTools


class ScriptedModel:
    """Expose rule-generated intents through a model-shaped protocol for integration tests."""

    model_kind = "mock"

    def __init__(self, invalid_first: bool = False) -> None:
        self.receipts: list[RequestReceipt] = []
        self.invalid_first = invalid_first
        self.sent_invalid = False

    def metadata(self) -> dict[str, Any]:
        return {
            "model_kind": "mock",
            "fixture": "rule_intents_via_tool_protocol",
            "invalid_first": self.invalid_first,
        }

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelReply:
        self.receipts.append(RequestReceipt(status="success"))
        if self.invalid_first and not self.sent_invalid:
            self.sent_invalid = True
            return self._reply([("unknown_tool", "{broken")])
        if messages[-1]["role"] == "user" or (
            messages[-1]["role"] == "tool"
            and json.loads(messages[-1]["content"]).get("code") == "unknown_tool"
        ):
            observation = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
            for incident in observation["incidents"].values():
                incident.pop("rescue_needed", None)
                incident.pop("rescue_actionable", None)
                incident.pop("active_rescue_task_id", None)
                incident.pop("transportable_patients", None)
            internal = CommanderTools(SimulationState.model_validate(observation))
            HeuristicCommander().decide(internal)
            # Final rule-generated intents cross the same direct atomic dispatch
            # boundary as the preferred live model protocol.
            actions = [action.model_dump(mode="json") for action in internal.actions()]
            arguments = (
                {"actions": actions, "end_turn": True}
                if actions
                else {"commit_pending": True, "end_turn": True}
            )
            return self._reply([("dispatch", json.dumps(arguments))])
        return self._reply([])

    def _reply(self, calls: list[tuple[str, str]]) -> ModelReply:
        return ModelReply(
            content=None if calls else "No further actions.",
            tool_calls=[
                ToolCall(
                    id=f"call-{len(self.receipts)}-{idx}",
                    function={"name": name, "arguments": args},
                )
                for idx, (name, args) in enumerate(calls)
            ],
        )


class PriorityModel(ScriptedModel):
    """Offline stand-in that supplies priorities but never constructs low-level actions."""

    def metadata(self) -> dict[str, Any]:
        return {"model_kind": "mock", "fixture": "incident_priorities_only"}

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelReply:
        self.receipts.append(RequestReceipt(status="success"))
        assert [tool["function"]["name"] for tool in tools] == ["dispatch"]
        assert set(tools[0]["function"]["parameters"]["properties"]) == {
            "prioritized_incident_ids",
            "end_turn",
        }
        observation = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
        tick = observation["tick"]
        active = [
            dict(zip(observation["incident_fields"], row, strict=True))
            for row in observation["incidents"]
            if dict(zip(observation["incident_fields"], row, strict=True))["status"] == "ACTIVE"
        ]
        active.sort(
            key=lambda incident: (
                -incident["severity"]
                * (incident["trapped_people"] + incident["injured_people"] + incident["in_transit"])
                / max(1, incident["deadline"] - tick),
                incident["deadline"],
                incident["id"],
            )
        )
        return self._reply(
            [
                (
                    "dispatch",
                    json.dumps(
                        {
                            "prioritized_incident_ids": [item["id"] for item in active],
                            "end_turn": True,
                        }
                    ),
                )
            ]
        )
