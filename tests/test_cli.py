"""Tests for the one-command dashboard launcher."""

from pathlib import Path
import sys
import tomllib

from gas_turbine_cycle.cli import build_streamlit_command


PROJECT_ROOT = Path(__file__).parents[1]


def test_console_script_is_registered_as_gtcycle() -> None:
    metadata = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))

    assert metadata["project"]["scripts"]["gtcycle"] == "gas_turbine_cycle.cli:main"


def test_gtcycle_builds_an_offline_streamlit_command() -> None:
    command = build_streamlit_command(("--server.port", "8510"))

    assert command[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert Path(command[4]).resolve() == (PROJECT_ROOT / "app.py").resolve()
    assert command[5:7] == ["--server.headless", "false"]
    assert command[-2:] == ["--server.port", "8510"]
