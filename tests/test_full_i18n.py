"""Full-model translations do not alter cases, tables or solver results."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from gas_turbine_cycle import turbofan_dashboard as dashboard
from gas_turbine_cycle.turbofan_models import TurbofanInputs
from gas_turbine_cycle.turbofan_ui import localized_table


def test_display_table_translation_preserves_export_schema_and_values():
    source = pd.DataFrame(
        {
            "metric": ["specific_thrust", "thermal_efficiency"],
            "value": [275.6, None],
            "unit": ["N/(kg/s)", "%"],
        }
    )
    original = source.copy(deep=True)
    english = localized_table(source, "en")
    chinese = localized_table(source, "zh")
    assert "total inlet airflow basis" in english.loc[0, "Quantity"]
    assert chinese.loc[0, "物理量"] == "比推力（总进口空气基准）"
    assert english.loc[0, "Value"] == chinese.loc[0, "数值"] == 275.6
    assert pd.isna(english.loc[1, "Value"])
    pd.testing.assert_frame_equal(source, original)
    with pytest.raises(ValueError, match="language"):
        localized_table(source, "fr")


def test_stagnation_type_and_thrust_total_are_distinct_display_concepts():
    states = localized_table(pd.DataFrame({"kind": ["total"]}), "en")
    thrust = localized_table(pd.DataFrame({"role": ["total"]}), "en")
    assert states.loc[0, "State type"] == "Stagnation (total)"
    assert thrust.loc[0, "Role"] == "Total"


def test_paper_cache_changes_language_without_invalidating_solvers(
    monkeypatch,
):
    state = {"ui_language": "zh"}
    monkeypatch.setattr(dashboard.st, "session_state", state)
    inputs = TurbofanInputs()
    point = dashboard._session_signature(inputs, "hychem-a2-nox")
    scan = dashboard._map_signature(inputs, "hychem-a2-nox", "bpr_fpr", 31)
    chinese = dashboard._publication_signature(
        inputs, "hychem-a2-nox", "turbofan_stations", "net_thrust_kn", None
    )
    state["ui_language"] = "en"
    english = dashboard._publication_signature(
        inputs, "hychem-a2-nox", "turbofan_stations", "net_thrust_kn", None
    )
    assert chinese != english
    assert dashboard._session_signature(inputs, "hychem-a2-nox") == point
    assert (
        dashboard._map_signature(inputs, "hychem-a2-nox", "bpr_fpr", 31)
        == scan
    )


def test_full_option_labels_use_textbook_terms_without_changing_keys():
    assert dashboard._option_label("OPR / TIT", language="en") == "OPR / TET"
    assert (
        dashboard._option_label("海平面静止", language="en")
        == "Sea-level static"
    )
    assert dashboard._option_label("海平面静止", language="zh") == "海平面静止"
    assert "including NOx" in dashboard._option_label(
        dashboard.HYCHEM_LABEL, language="en"
    )
    assert dashboard.MECHANISM_KEYS[dashboard.HYCHEM_LABEL] == "hychem-a2-nox"


def test_full_language_round_trip_preserves_choices_and_custom_inputs(
    monkeypatch,
):
    monkeypatch.setenv("GTCYCLE_MODEL", "full")
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "app.py"), default_timeout=90
    ).run()
    assert not app.exception
    app.selectbox(key="tf_preset").set_value("自定义")
    app.number_input(key="tf_core_flow").set_value(63.0)
    app.slider(key="tf_opr").set_value(32.0)
    app.selectbox(key="tf_map_kind").set_value("OPR / TIT")
    app.selectbox(key="tf_paper_choice").set_value("推力分解").run()
    assert not app.exception
    before = [metric.value for metric in app.metric]
    app.selectbox(key="ui_language").set_value("en").run()
    assert not app.exception
    assert not app.error
    assert app.selectbox(key="tf_preset").value == "自定义"
    assert app.selectbox(key="tf_map_kind").value == "OPR / TIT"
    assert "OPR / TET" in app.selectbox(key="tf_map_kind").options
    assert app.selectbox(key="tf_paper_choice").value == "推力分解"
    assert app.number_input(key="tf_core_flow").value == 63.0
    assert app.slider(key="tf_opr").value == 32.0
    assert [metric.value for metric in app.metric] == before
    for kind in ("tabs", "button", "selectbox", "slider", "number_input"):
        for item in getattr(app, kind):
            if item.key == "ui_language":
                continue  # The language switch is intentionally bilingual.
            assert not any(
                "\u4e00" <= char <= "\u9fff" for char in item.label
            ), item.label
    app.selectbox(key="ui_language").set_value("zh").run()
    assert not app.exception
    assert app.number_input(key="tf_core_flow").value == 63.0
    assert app.slider(key="tf_opr").value == 32.0
    assert [metric.value for metric in app.metric] == before
