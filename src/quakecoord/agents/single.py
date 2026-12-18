"""Bounded structured-tool single commander with full current observation."""

import hashlib
import json
from importlib.resources import files
from typing import Any

from quakecoord.agents.model import ChatModel, ModelError
from quakecoord.simulator.state import SimulationState
from quakecoord.tools.commander import CommanderTools


class SingleCommander:
    """One model state, one system prompt and one sequential tool loop per decision."""

    def __init__(
        self,
        model: ChatModel,
        max_rounds: int = 6,
        max_tool_calls: int = 64,
        *,
        priority_only: bool = True,
    ) -> None:
        if max_rounds < 1 or max_tool_calls < 1:
            raise ValueError("decision budgets must be positive")
        self.model = model
        self.priority_only = priority_only
        self.max_rounds = max_rounds
        self.max_tool_calls = max_tool_calls
        self.model_kind = model.model_kind
        self.system_name = "single_llm" if self.model_kind == "live_llm" else "single_agent_mock"
        self.prompt = files("quakecoord.agents").joinpath("prompts/single_commander.md").read_text()
        self.errors: list[dict[str, Any]] = []
        self.decisions: list[dict[str, Any]] = []
        self.stopped_reason: str | None = None
        self._consecutive_failed_decisions = 0
        self._last_stable_signature: str | None = None
        self.model_decisions = 0
        self.skipped_unchanged_decisions = 0
        self.skipped_safe_progress_decisions = 0
        self.automatic_priority_replans = 0
        self._priority_order: list[str] | None = None
        self._strategy_signature: str | None = None

    @staticmethod
    def _only_safe_progress_remains(state: SimulationState) -> bool:
        """Return true when all remaining people are covered by healthy active tasks."""
        active = [task for task in state.tasks.values() if task.active]
        if not active:
            return False
        covered_rescues = {
            task.incident_id
            for task in active
            if task.kind == "rescue" and task.incident_id is not None
        }
        if any(
            (incident.trapped_people > 0 and incident.id not in covered_rescues)
            or incident.injured_people - incident.reserved_patients > 0
            for incident in state.incidents.values()
        ):
            return False
        for task in active:
            resources = [state.resources[key] for key in task.resource_ids]
            if any(resource.status == "BROKEN" for resource in resources):
                return False
            if any(
                resource.edge_remaining == 0
                and resource.route
                and state.city.road(resource.location, resource.route[0]).status == "BLOCKED"
                for resource in resources
            ):
                return False
            if task.kind == "transport":
                hospital = state.hospitals[task.hospital_id]
                if not task.bed_reserved or hospital.status != "OPEN":
                    return False
        return True

    @staticmethod
    def _decision_signature(state: SimulationState) -> str:
        """Hash decision-relevant public state, excluding continuous progress counters.

        A busy resource cannot receive another assignment. Edge countdown, rescue
        work countdown and utilization counters therefore do not justify another
        model request by themselves. Completions, new patients, availability,
        failures, infrastructure changes and arrived events all change this hash.
        """
        repair_pending: set[str] = set()
        for task in state.tasks.values():
            if not task.active:
                continue
            task_resources = [state.resources[key] for key in task.resource_ids]
            blocked = any(
                resource.route
                and state.city.road(resource.location, resource.route[0]).status == "BLOCKED"
                for resource in task_resources
            )
            broken = any(resource.status == "BROKEN" for resource in task_resources)
            destination_failed = bool(
                task.kind == "transport"
                and (not task.bed_reserved or state.hospitals[task.hospital_id].status != "OPEN")
            )
            if blocked or broken or destination_failed:
                repair_pending.add(task.id)

        resources: list[dict[str, Any]] = []
        for resource in state.resources.values():
            task = state.tasks.get(resource.task_id) if resource.task_id else None
            if task is not None and task.active:
                blocked = bool(
                    resource.route
                    and state.city.road(resource.location, resource.route[0]).status == "BLOCKED"
                )
                item: dict[str, Any] = {
                    "id": resource.id,
                    "type": resource.type,
                    "capacity": resource.capacity,
                    "task_id": resource.task_id,
                    "broken": resource.status == "BROKEN",
                    "blocked": blocked,
                }
                # Any member of a failed task may make group repair actionable by
                # reaching a node, even if that specific resource is still healthy.
                if task.id in repair_pending:
                    item.update(
                        location=resource.location,
                        at_node=resource.edge_remaining == 0,
                        route=resource.route,
                    )
            else:
                item = {
                    "id": resource.id,
                    "type": resource.type,
                    "capacity": resource.capacity,
                    "location": resource.location,
                    "status": resource.status,
                    "task_id": resource.task_id,
                }
            resources.append(item)

        incidents = []
        for incident in state.incidents.values():
            data = incident.model_dump(mode="json")
            # Rescue progress alone offers no new feasible command. Completion also
            # changes people, task and resource state, which remain in the signature.
            data.pop("work_remaining", None)
            data.pop("first_response_at", None)
            incidents.append(data)

        payload = {
            "roads": [road.model_dump(mode="json") for road in state.city.roads],
            "incidents": incidents,
            "resources": resources,
            "hospitals": [h.model_dump(mode="json") for h in state.hospitals.values()],
            "active_tasks": [
                task.model_dump(mode="json", exclude={"created_at"})
                for task in state.tasks.values()
                if task.active
            ],
            "events": [event.model_dump(mode="json") for event in state.events],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode()).hexdigest()

    @staticmethod
    def _high_level_strategy_signature(state: SimulationState) -> str:
        """Hash only changes that need fresh model judgment, not routine completions."""
        payload = {
            "roads": [
                {
                    "source": road.source,
                    "target": road.target,
                    "travel_time": road.travel_time,
                    "status": road.status,
                }
                for road in state.city.roads
            ],
            "hospitals": [
                {
                    "id": hospital.id,
                    "location": hospital.location,
                    "capacity": hospital.capacity,
                    "status": hospital.status,
                }
                for hospital in state.hospitals.values()
            ],
            "resources": [
                {
                    "id": resource.id,
                    "type": resource.type,
                    "capacity": resource.capacity,
                    "broken": resource.status == "BROKEN",
                }
                for resource in state.resources.values()
            ],
            "known_incidents": [
                {
                    "id": incident.id,
                    "location": incident.location,
                    "type": incident.type,
                    "severity": incident.severity,
                    "required_resources": incident.required_resources,
                    "deadline": incident.deadline,
                    "created_at": incident.created_at,
                }
                for incident in state.incidents.values()
            ],
            "arrived_events": [
                event.model_dump(mode="json") for event in state.events if event.tick <= state.tick
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode()).hexdigest()

    def _mark_stable(self, tools: CommanderTools) -> None:
        """Remember the post-transaction state only after a usable decision."""
        state = tools.view()
        self._last_stable_signature = self._decision_signature(state)
        priority_order = tools.priority_order()
        if priority_order is not None:
            self._priority_order = priority_order
            self._strategy_signature = self._high_level_strategy_signature(state)

    def _fail(self, tick: int, code: str, fatal: bool = False) -> None:
        """Stop after a terminal error, exhausted call budget, or three failed decisions."""
        self.errors.append({"tick": tick, "code": code})
        self._consecutive_failed_decisions += 1
        if (
            fatal
            or code == "model_call_budget_exhausted"
            or self._consecutive_failed_decisions >= 3
        ):
            self.stopped_reason = code

    def metadata(self) -> dict[str, Any]:
        """Prompt digest and provider metadata sufficient to identify the decision setup."""
        return {
            **self.model.metadata(),
            "agent_count": 1,
            "agent_profile": "single_commander",
            "observation_mode": "full",
            "structured_communication_enabled": False,
            "inter_agent_messages": 0,
            "prompt_sha256": hashlib.sha256(self.prompt.encode()).hexdigest(),
            "max_rounds": self.max_rounds,
            "max_tool_calls_per_turn": self.max_tool_calls,
            "max_consecutive_failed_decisions": 3,
            "decision_trigger": "decision_relevant_state_change",
            "model_decisions": self.model_decisions,
            "skipped_unchanged_decisions": self.skipped_unchanged_decisions,
            "skipped_safe_progress_decisions": self.skipped_safe_progress_decisions,
            "automatic_priority_replans": self.automatic_priority_replans,
            "model_tool_permission": (
                "incident_priority_dispatch" if self.priority_only else "legacy_full_tools"
            ),
            "model_observation_encoding": (
                "full_current_columnar" if self.priority_only else "full_current_object"
            ),
        }

    def decide(self, tools: CommanderTools) -> None:
        """Let the model call tools; on errors retain only valid dispatched actions."""
        if self.stopped_reason:
            return
        observation = tools.priority_observation() if self.priority_only else tools.observation()
        tick = observation["tick"]
        if self._only_safe_progress_remains(tools.view()):
            self.skipped_safe_progress_decisions += 1
            self.decisions.append({"tick": tick, "status": "skipped_safe_progress"})
            return
        signature = self._decision_signature(tools.view())
        if signature == self._last_stable_signature:
            self.skipped_unchanged_decisions += 1
            self.decisions.append(
                {
                    "tick": tick,
                    "status": "skipped_unchanged_decision_state",
                    "signature": signature,
                }
            )
            return
        strategy_signature = self._high_level_strategy_signature(tools.view())
        if self._priority_order is not None and strategy_signature == self._strategy_signature:
            tool_call = tools.call_priority if self.priority_only else tools.call
            result = tool_call(
                "dispatch",
                {
                    "prioritized_incident_ids": self._priority_order,
                    "end_turn": True,
                },
            )
            self.decisions.append(
                {
                    "tick": tick,
                    "status": "automatic_priority_replan",
                    "result": result,
                }
            )
            if result.get("ok"):
                self.automatic_priority_replans += 1
                self._consecutive_failed_decisions = 0
                self._mark_stable(tools)
            else:
                self._fail(tick, "automatic_priority_replan_failed")
            return
        self.model_decisions += 1
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": json.dumps(observation, sort_keys=True)},
        ]
        total_tools = 0
        turn: dict[str, Any] = {
            "tick": tick,
            "observation": observation,
            "messages": [],
            "planning_contexts": [],
        }
        self.decisions.append(turn)
        for round_index in range(self.max_rounds):
            context = {
                **tools.planning_context(),
                "model_rounds_remaining_including_this": self.max_rounds - round_index,
            }
            messages[0]["content"] = self.prompt + "\nDecision context: " + json.dumps(context)
            turn["planning_contexts"].append(context)
            try:
                specifications = (
                    tools.priority_specifications()
                    if self.priority_only
                    else tools.specifications()
                )
                reply = self.model.complete(messages, specifications)
            except ModelError as error:
                self._fail(tick, str(error), error.fatal)
                return
            assistant = reply.message()
            messages.append(assistant)
            turn["messages"].append(assistant)
            if not reply.tool_calls:
                if self.priority_only:
                    self._fail(tick, "missing_priority_dispatch")
                elif any(not r["result"].get("ok") for r in tools.records) and not tools.actions():
                    self._fail(tick, "tool_decision_failed")
                else:
                    self._consecutive_failed_decisions = 0
                    self._mark_stable(tools)
                return
            for call in reply.tool_calls:
                total_tools += 1
                if total_tools > self.max_tool_calls:
                    self._fail(tick, "tool_budget_exhausted")
                    return
                tool_call = tools.call_priority if self.priority_only else tools.call
                result = tool_call(call.function.name, call.function.arguments)
                message = {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, sort_keys=True),
                }
                messages.append(message)
                turn["messages"].append(message)
            if tools.end_turn_requested:
                if any(not r["result"].get("ok") for r in tools.records) and not tools.actions():
                    self._fail(tick, "tool_decision_failed")
                else:
                    self._consecutive_failed_decisions = 0
                    self._mark_stable(tools)
                return
        self._fail(tick, "model_round_budget_exhausted")
