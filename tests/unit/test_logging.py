"""Unit tests for package logging setup."""

from __future__ import annotations

import json
import logging

from sci_graphrag.config import Settings
from sci_graphrag.logging import configure_logging, get_logger


def test_logging_setup_is_idempotent() -> None:
    logger = configure_logging()
    initial_handler_count = len(logger.handlers)

    configure_logging()

    assert len(logger.handlers) == initial_handler_count
    assert logger.propagate is False


def test_text_logging_emits_message(capsys: object) -> None:
    configure_logging()
    logger = get_logger("tests.text")

    logger.info("phase zero logging check")

    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "phase zero logging check" in captured.out


def test_json_logging_is_valid_json(capsys: object) -> None:
    settings = Settings.model_validate(
        {"app": {"log_format": "json", "log_level": "INFO"}}
    )
    configure_logging(settings)
    logger = get_logger("tests.json")

    logger.warning("json check")

    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out.strip().splitlines()[-1])
    assert payload["level"] == "WARNING"
    assert payload["logger"] == "sci_graphrag.tests.json"
    assert payload["message"] == "json check"


def test_logger_names_are_namespaced() -> None:
    assert get_logger().name == "sci_graphrag"
    assert get_logger("retrieval").name == "sci_graphrag.retrieval"
    assert get_logger("sci_graphrag.retrieval").name == "sci_graphrag.retrieval"


def test_logging_level_is_applied() -> None:
    settings = Settings.model_validate({"app": {"log_level": "DEBUG"}})

    logger = configure_logging(settings)

    assert logger.level == logging.DEBUG
