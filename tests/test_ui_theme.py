"""The shared presentation must remain offline and leave inputs alone."""

import tomllib
from pathlib import Path

from gas_turbine_cycle import ui_theme


def test_shared_style_has_no_external_assets_and_keeps_keyboard_focus():
    css = ui_theme.DASHBOARD_CSS
    assert "https://" not in css
    assert "http://" not in css
    assert "@import" not in css
    assert "url(" not in css
    assert ":focus-visible" in css
    assert "prefers-reduced-motion" in css
    assert "overflow-wrap: anywhere" in css


def test_style_is_injected_without_session_or_solver_access(monkeypatch):
    calls = []
    monkeypatch.setattr(
        ui_theme.st,
        "markdown",
        lambda body, **kwargs: calls.append((body, kwargs)),
    )
    ui_theme.apply_dashboard_style()
    assert calls == [(ui_theme.DASHBOARD_CSS, {"unsafe_allow_html": True})]


def test_streamlit_palette_matches_shared_css():
    root = Path(__file__).parents[1]
    with (root / ".streamlit/config.toml").open("rb") as config_file:
        theme = tomllib.load(config_file)["theme"]
    assert theme["base"] == "light"
    assert theme["primaryColor"].lower() in ui_theme.DASHBOARD_CSS.lower()
    assert theme["backgroundColor"].lower() in ui_theme.DASHBOARD_CSS.lower()
    assert theme["textColor"].lower() in ui_theme.DASHBOARD_CSS.lower()
