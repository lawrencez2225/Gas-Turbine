"""Tests for the one-command dashboard launcher."""

from pathlib import Path
import sys
import tomllib

from gas_turbine_cycle.cli import build_streamlit_command, launch_environment, main, project_root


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


def test_launcher_overrides_other_checkout(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", "wrong-checkout/src")
    env = launch_environment(tmp_path)
    assert env["PYTHONPATH"] == str(tmp_path / "src")
    assert env["MPLBACKEND"] == "Agg"


def test_launch_binds_cwd_and_source(monkeypatch):
    calls = []
    monkeypatch.setattr("gas_turbine_cycle.cli.subprocess.call", lambda command, **kwargs: calls.append((command, kwargs)) or 0)
    assert main(["--project", str(PROJECT_ROOT), "--server.port", "8510"]) == 0
    assert calls[0][1]["cwd"] == PROJECT_ROOT.resolve()
    assert calls[0][1]["env"]["PYTHONPATH"] == str(PROJECT_ROOT.resolve() / "src")


def test_simple_checkout_discovered_without_switching(monkeypatch, tmp_path):
    (tmp_path / "app.py").touch()
    (tmp_path / "src/gas_turbine_cycle").mkdir(parents=True)
    from types import SimpleNamespace
    monkeypatch.setattr("gas_turbine_cycle.cli.subprocess.run", lambda *a, **kw: SimpleNamespace(
        stdout=f"worktree {tmp_path}\nHEAD abc\nbranch refs/heads/main\n\n"))
    assert project_root("simple") == tmp_path
