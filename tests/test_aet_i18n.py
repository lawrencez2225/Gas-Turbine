"""AET display language must not alter physical inputs or chart data."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from gas_turbine_cycle import aet_app
from gas_turbine_cycle.aet_app import CHAPTERS
from gas_turbine_cycle.aet_figures import interactive_lines, paper_lines

APP = Path(__file__).parents[1] / "app.py"


def _english_app():
    app = AppTest.from_file(str(APP), default_timeout=45)
    app.session_state["model_mode"] = "航空发动机简化模型"
    app.session_state["ui_language"] = "en"
    return app.run()


def _contains_chinese(text):
    return any("\u4e00" <= char <= "\u9fff" for char in text)


def test_all_aet_topics_have_english_prose_and_widget_labels():
    app = _english_app()
    for chapter in CHAPTERS:
        app.sidebar.radio(key="aet_chapter").set_value(chapter).run()
        assert not app.exception
        for element_type in (
            "title", "header", "subheader", "caption", "info",
            "warning", "markdown", "button", "number_input", "slider",
            "checkbox", "selectbox", "metric",
        ):
            for item in getattr(app, element_type):
                if getattr(item, "key", None) == "ui_language":
                    continue
                value = getattr(item, "label", getattr(item, "value", ""))
                if isinstance(value, str):
                    assert not _contains_chinese(value), value
    app.sidebar.radio(key="aet_chapter").set_value(CHAPTERS[4]).run()
    app.number_input(key="f_inner_fpr").set_value(0.5)
    app.button[0].click().run()
    assert not app.exception
    assert app.warning
    assert all(not _contains_chinese(item.value) for item in app.warning)


def test_nozzle_selection_and_results_survive_language_round_trip():
    app = _english_app()
    app.sidebar.radio(key="aet_chapter").set_value(CHAPTERS[3]).run()
    app.slider(key="j_rp").set_value(15.0)
    app.selectbox(key="j_nozzle").set_value("收敛喷管（可堵塞）")
    app.button[0].click().run()
    english_values = [
        item.value for item in app.metric if item.value != "Not applicable"
    ]
    for language in ("zh", "en"):
        app.sidebar.selectbox(key="ui_language").set_value(language).run()
        assert not app.exception
        assert app.slider(key="j_rp").value == 15.0
        assert app.selectbox(key="j_nozzle").value == "收敛喷管（可堵塞）"
        assert [
            item.value for item in app.metric
            if item.value not in ("Not applicable", "不适用")
        ] == english_values


def test_figure_labels_change_but_values_and_csv_columns_do_not():
    frame = pd.DataFrame({
        "Pressure ratio [-]": [2.0, 12.0, 60.0],
        "Net thrust [kN]": [3.0, 12.0, np.nan],
    })
    args = (
        frame, "Pressure ratio [-]", ["Net thrust [kN]"],
        "Turbojet net thrust vs pressure ratio", "Net thrust [kN]",
    )
    english = interactive_lines(*args, language="en")
    chinese = interactive_lines(*args, language="zh")
    paper = paper_lines(*args, language="zh")
    np.testing.assert_equal(english.data[0].y, chinese.data[0].y)
    np.testing.assert_equal(
        english.data[0].y, paper.axes[0].lines[0].get_ydata()
    )
    assert english.layout.xaxis.title.text == "Pressure ratio [-]"
    assert chinese.layout.xaxis.title.text == "压比 [-]"
    assert list(frame.columns) == ["Pressure ratio [-]", "Net thrust [kN]"]
    plt.close(paper)


@pytest.mark.parametrize("variable", [False, True])
@pytest.mark.parametrize(
    ("language", "expected_title"),
    [
        ("zh", "空气循环总温–熵图"),
        ("en", "Air-cycle stagnation-temperature / entropy diagram"),
    ],
)
def test_cycle_publication_title_matches_either_property_model(
    monkeypatch, variable, language, expected_title
):
    titles = []

    def capture_publication_title(figure, stem):
        assert stem == "ts"
        titles.append(figure.axes[0].get_title())
        plt.close(figure)

    monkeypatch.setattr(aet_app, "_paper_downloads", capture_publication_title)
    app = AppTest.from_file(str(APP), default_timeout=45)
    app.session_state["model_mode"] = "航空发动机简化模型"
    app.session_state["ui_language"] = language
    app.session_state["aet_chapter"] = CHAPTERS[0]
    app.session_state["c_variable"] = variable
    app.session_state["paper_ts"] = True
    app.run()

    assert not app.exception
    assert titles == [expected_title]
