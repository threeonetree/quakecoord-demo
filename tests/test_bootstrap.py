"""Installation, configuration and logging behavior."""

import io
import json
import logging

import pytest
from pydantic import ValidationError

from quakecoord import __version__
from quakecoord.config import Settings
from quakecoord.logging import configure_logging


def test_package_import() -> None:
    assert __version__ == "0.1.0"


def test_config_defaults_and_environment() -> None:
    assert Settings.from_env({}) == Settings()
    cfg = Settings.from_env({"QUAKECOORD_SEED": "7", "QUAKECOORD_MAX_TICKS": "30", "OTHER": "x"})
    assert (cfg.seed, cfg.max_ticks) == (7, 30)


@pytest.mark.parametrize("values", [{"max_ticks": 0}, {"log_level": "SECRET"}, {"unknown": 1}])
def test_invalid_config(values: dict) -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate(values)


def test_logging_is_scoped_and_idempotent() -> None:
    stream = io.StringIO()
    root_handlers = logging.getLogger().handlers[:]
    configure_logging(stream=stream)
    logger = configure_logging(stream=stream)
    logger.info("tick %s", 4)
    assert len(logger.handlers) == 1
    assert logging.getLogger().handlers == root_handlers
    assert json.loads(stream.getvalue()) == {
        "level": "INFO",
        "logger": "quakecoord",
        "message": "tick 4",
    }
