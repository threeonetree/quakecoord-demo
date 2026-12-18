"""Application-scoped structured logging without changing the root logger."""

import json
import logging
import sys
from typing import TextIO


class JsonFormatter(logging.Formatter):
    """Emit one JSON object per log line, including exceptions when present."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize the level, logger name and formatted message."""
        entry = {"level": record.levelname, "logger": record.name, "message": record.getMessage()}
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def configure_logging(level: str = "INFO", stream: TextIO | None = None) -> logging.Logger:
    """Configure only the quakecoord logger; repeated calls do not duplicate handlers."""
    logger = logging.getLogger("quakecoord")
    logger.setLevel(level)
    logger.propagate = False
    for old in logger.handlers[:]:
        logger.removeHandler(old)
        old.close()
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    return logger
