"""Tests for the terminal CLI interrupt/resume session loop."""

from __future__ import annotations

from pathlib import Path

from talent_market_scout.cli import run_cli_session
from talent_market_scout.config import Settings
from tests.test_scout_workflow import FakeChatModel, _make_mock_adzuna


def test_cli_session_handles_clarification_and_saves_outputs(
    configured_settings: Settings,
    tmp_path: Path,
) -> None:
    llm = FakeChatModel()
    adzuna = _make_mock_adzuna(configured_settings, count=16, role_title="Backend Software Engineer")
    outputs: list[str] = []

    result = run_cli_session(
        "Engineer, Texas",
        settings=settings_with_overrides(configured_settings),
        adzuna_client=adzuna,
        llm=llm,
        input_fn=lambda _: "Backend Software Engineer, Austin, Texas",
        output_fn=outputs.append,
        save_dir=tmp_path,
    )

    assert result["final_brief"] is not None
    assert (tmp_path / "brief.json").exists()
    assert (tmp_path / "brief.md").exists()
    assert (tmp_path / "clarifications.json").exists()
    assert any("Clarification needed" in line for line in outputs)


def settings_with_overrides(base: Settings) -> Settings:
    return base
