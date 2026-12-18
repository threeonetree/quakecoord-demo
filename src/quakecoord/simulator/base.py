"""Shared strict schema primitives for simulator inputs."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Identifier = Annotated[str, Field(min_length=1)]
Count = Annotated[int, Field(ge=0, strict=True)]
PositiveCount = Annotated[int, Field(gt=0, strict=True)]


class Model(BaseModel):
    """Reject unknown fields and validate assignments to scalar fields."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)
