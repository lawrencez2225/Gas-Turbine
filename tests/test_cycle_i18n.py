"""Language switching must only affect presentation, never physical data."""

from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from gas_turbine_cycle.cycle import solve_cycle
from gas_turbine_cycle.cycle_app import _state_table
from gas_turbine_cycle.models import CycleInputs


def test_state_table_language_keeps_csv_schema_and_values() -> None:
    actual = solve_cycle(CycleInputs())
    ideal = solve_cycle(CycleInputs(), ideal=True)
    default = _state_table(actual, ideal)
    english = _state_table(actual, ideal, language="en")
    chinese = _state_table(actual, ideal, language="zh")

    assert list(default.columns) == list(chinese.columns)
    assert list(english.columns[:4]) == [
        "Model",
        "State",
        "Temperature / K",
        "Pressure / kPa",
    ]
    assert list(chinese.columns[:4]) == [
        "模型",
        "状态点",
        "温度 / K",
        "压力 / kPa",
    ]
    np.testing.assert_array_equal(
        english.iloc[:, 2:].to_numpy(),
        chinese.iloc[:, 2:].to_numpy(),
    )


def test_cycle_language_round_trip_keeps_inputs_and_figure_choice() -> None:
    app_path = Path(__file__).parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=60).run()
    assert not app.exception
    app.slider(key="cycle_pressure_ratio").set_value(17.5)
    app.button[0].click().run()
    app.selectbox(key="cycle_paper_figure").set_value("能量平衡").run()
    chinese_efficiency = app.metric[0].value
    app.selectbox(key="ui_language").set_value("en").run()
    assert not app.exception
    assert app.slider(key="cycle_pressure_ratio").value == 17.5
    assert app.selectbox(key="cycle_paper_figure").value == "能量平衡"
    assert app.metric[0].label == "Actual cycle efficiency"
    assert app.metric[0].value == chinese_efficiency
    assert app.tabs[0].label == "Cycle overview"
    app.selectbox(key="ui_language").set_value("zh").run()
    assert not app.exception
    assert app.slider(key="cycle_pressure_ratio").value == 17.5
    assert app.selectbox(key="cycle_paper_figure").value == "能量平衡"
    assert app.metric[0].value == chinese_efficiency
