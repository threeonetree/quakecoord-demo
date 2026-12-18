"""Schema-validated simulator commands; resource authorization comes in Phase 3."""

from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from quakecoord.simulator.base import Identifier, Model, PositiveCount


class RescueAction(Model):
    """Atomically dispatch the complete requested rescue/fire resource group."""

    kind: Literal["rescue"] = "rescue"
    incident_id: Identifier
    resource_ids: list[Identifier] = Field(min_length=1)


class TransportAction(Model):
    """Reserve patients and hospital beds, then dispatch one ambulance."""

    kind: Literal["transport"] = "transport"
    incident_id: Identifier
    resource_id: Identifier
    hospital_id: Identifier
    patients: PositiveCount


class MoveAction(Model):
    """Reposition a currently available resource to any reachable city node."""

    kind: Literal["move"] = "move"
    resource_id: Identifier
    destination: Identifier


class CancelAction(Model):
    """Cancel a task without patients aboard or resources inside a road edge."""

    kind: Literal["cancel"] = "cancel"
    task_id: Identifier


class RerouteAction(Model):
    """Redirect a transport at a node to a reachable hospital with free capacity."""

    kind: Literal["reroute"] = "reroute"
    task_id: Identifier
    hospital_id: Identifier


Action = Annotated[
    RescueAction | TransportAction | MoveAction | CancelAction | RerouteAction,
    Field(discriminator="kind"),
]
ACTION_ADAPTER: TypeAdapter[Action] = TypeAdapter(Action)


class ActionResult(Model):
    """Stable machine-readable outcome; rejected actions do not mutate task state."""

    accepted: bool
    code: str
    task_id: str | None = None
    detail: str = ""
