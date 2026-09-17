"""Tests for the one-command dashboard launcher."""

import json
import sys
import tomllib
from pathlib import Path

import pytest

from gas_turbine_cycle import cli
from gas_turbine_cycle.cli import build_streamlit_command

PROJECT_ROOT = Path(__file__).parents[1]


def test_console_script_is_registered_as_gtcycle() -> None:
    metadata = tomllib.loads(
        (PROJECT_ROOT / "pyproject.toml").read_text("utf-8")
    )

    assert (
        metadata["project"]["scripts"]["gtcycle"]
        == "gas_turbine_cycle.cli:main"
    )
    assert (
        metadata["project"]["scripts"]["gtcycle-simple"]
        == "gas_turbine_cycle.cli:simple_main"
    )
    assert (
        metadata["project"]["scripts"]["gtcycle-full"]
        == "gas_turbine_cycle.cli:full_main"
    )


def test_gtcycle_builds_an_offline_streamlit_command() -> None:
    command = build_streamlit_command(("--server.port", "8510"))

    assert command[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert Path(command[4]).resolve() == (PROJECT_ROOT / "app.py").resolve()
    assert command[5:7] == ["--server.headless", "false"]
    assert command[-2:] == ["--server.port", "8510"]


@pytest.mark.parametrize("model", cli.MODELS)
def test_doctor_reports_one_project_for_every_model(model, capsys) -> None:
    assert cli.main(("--model", model, "--doctor")) == 0
    report = json.loads(capsys.readouterr().out)
    assert Path(report["project"]) == PROJECT_ROOT.resolve()
    assert Path(report["source"]) == PROJECT_ROOT.resolve() / "src"
    assert Path(report["app"]) == PROJECT_ROOT.resolve() / "app.py"
    assert report["model"] == model


def test_launch_binds_local_sources_and_passes_streamlit_options(monkeypatch):
    launched = {}

    def capture(command, **kwargs):
        launched.update(command=command, **kwargs)
        return 7

    monkeypatch.setenv("PYTHONPATH", "unrelated-checkout")
    monkeypatch.setattr(cli.subprocess, "call", capture)
    assert cli.main(("--model", "full", "--server.port", "8510")) == 7
    assert launched["cwd"] == PROJECT_ROOT.resolve()
    assert launched["env"]["PYTHONPATH"] == str(PROJECT_ROOT.resolve() / "src")
    assert launched["env"]["GTCYCLE_MODEL"] == "full"
    assert launched["env"]["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "false"
    assert launched["command"][-2:] == ["--server.port", "8510"]


@pytest.mark.parametrize(
    "name,model", [("simple_main", "simple"), ("full_main", "full")]
)
def test_compatibility_aliases_select_the_model(
    name, model, monkeypatch, capsys
):
    monkeypatch.setattr(sys, "argv", [name, "--doctor"])
    assert getattr(cli, name)() == 0
    assert json.loads(capsys.readouterr().out)["model"] == model


def test_invalid_environment_model_is_not_silently_replaced(
    monkeypatch, capsys
):
    monkeypatch.setenv("GTCYCLE_MODEL", "invalid")
    assert cli.main(("--doctor",)) == 1
    assert "Unknown model" in capsys.readouterr().err
