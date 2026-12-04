"""Tests for safe provider gating in the live-generation smoke command."""

from __future__ import annotations

import json

import pytest

from sci_graphrag.config import get_settings
from scripts import run_live_generation_smoke


def test_smoke_command_skips_without_configured_provider(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = get_settings()
    unavailable = type(
        "ProviderStatusStub",
        (),
        {
            "available": False,
            "provider": "ollama",
            "model": "llama3.1",
            "message": "provider is not reachable",
        },
    )()
    monkeypatch.setattr(run_live_generation_smoke, "get_settings", lambda: settings)
    monkeypatch.setattr(
        run_live_generation_smoke,
        "check_provider_availability",
        lambda _settings: unavailable,
    )
    monkeypatch.setattr(
        run_live_generation_smoke,
        "create_runtime",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Runtime must not be created without an available provider.")
        ),
    )

    exit_code = run_live_generation_smoke.main()
    report = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert report["status"] == "skipped_provider_unavailable"
    assert report["questions_attempted"] == 0
    assert report["successful_generations"] == 0
