"""Language is a display choice, not a model input or a calculation mode."""

from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from matplotlib.font_manager import fontManager
from matplotlib.text import Text
from streamlit.testing.v1 import AppTest

from gas_turbine_cycle.i18n import tr
from gas_turbine_cycle.plot_style import PAPER_RC, apply_paper_fonts

APP = Path(__file__).parents[1] / "app.py"


def test_explicit_language_selection_is_strict():
    assert tr("总温", "Stagnation temperature", language="zh") == "总温"
    assert (
        tr("总温", "Stagnation temperature", language="en")
        == "Stagnation temperature"
    )
    with pytest.raises(ValueError, match="Unsupported UI language"):
        tr("总温", "Stagnation temperature", language="fr")


def test_language_switch_preserves_model_choice_and_input_values(monkeypatch):
    monkeypatch.delenv("GTCYCLE_MODEL", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    app.sidebar.radio(key="model_mode").set_value("航空发动机简化模型").run()
    app.slider(key="c_rp").set_value(18.5)
    app.number_input(key="c_t04").set_value(1600.0)
    app.button[0].click().run()
    before = [metric.value for metric in app.metric]
    app.sidebar.selectbox(key="ui_language").set_value("en").run()
    assert not app.exception
    assert app.sidebar.radio(key="model_mode").value == "航空发动机简化模型"
    assert app.sidebar.radio(key="model_mode").proto.set_value
    assert app.sidebar.radio(key="model_mode").proto.raw_value == (
        "Simplified aircraft-engine model"
    )
    assert app.slider(key="c_rp").value == 18.5
    assert app.number_input(key="c_t04").value == 1600.0
    assert [metric.value for metric in app.metric] == before
    assert app.sidebar.radio(key="model_mode").options == [
        "Variable-property cycle analysis",
        "Simplified aircraft-engine model",
        "Extended aircraft-engine model",
    ]
    app.sidebar.selectbox(key="ui_language").set_value("zh").run()
    assert not app.exception
    assert app.slider(key="c_rp").value == 18.5
    assert [metric.value for metric in app.metric] == before


@pytest.mark.parametrize(
    "model", ["变物性循环分析", "航空发动机简化模型", "航空发动机完整模型"]
)
def test_english_model_metrics_match_chinese(model, monkeypatch):
    monkeypatch.delenv("GTCYCLE_MODEL", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.session_state["model_mode"] = model
    app.run()
    assert not app.exception
    before = [metric.value for metric in app.metric]
    app.sidebar.selectbox(key="ui_language").set_value("en").run()
    assert not app.exception
    assert not app.error
    assert [metric.value for metric in app.metric] == before
    for element in list(app.title) + list(app.header) + list(app.metric):
        text = element.label if hasattr(element, "label") else element.value
        assert not any("\u4e00" <= char <= "\u9fff" for char in text), text


def test_language_selection_is_not_a_model_input():
    """Cases remain interchangeable between the two display languages."""
    from dataclasses import fields

    from gas_turbine_cycle.aet import TurbojetInputs
    from gas_turbine_cycle.aet_turbofan import TurbofanInputs as SimpleInputs
    from gas_turbine_cycle.models import CycleInputs
    from gas_turbine_cycle.turbofan_models import TurbofanInputs

    for model in (CycleInputs, TurbojetInputs, SimpleInputs, TurbofanInputs):
        assert all("language" not in field.name for field in fields(model))


def test_paper_labels_added_after_construction_get_offline_font_fallbacks():
    figure, axis = plt.subplots()
    axis.set_title("循环效率 / Cycle efficiency")
    axis.plot([2, 60], [0.2, 0.4], label="理想循环")
    axis.legend()
    figure.supxlabel("教材对照")
    try:
        assert apply_paper_fonts(figure) is figure
        assert all(
            set(text.get_fontfamily()) == set(PAPER_RC["font.sans-serif"])
            for text in figure.findobj(match=Text)
        )
        local_cjk_fonts = {
            "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "SimHei",
        } & {font.name for font in fontManager.ttflist}
        if local_cjk_fonts:
            assert axis.title.get_fontfamily()[0] in local_cjk_fonts
        assert axis.xaxis.label.get_fontfamily() == PAPER_RC["font.sans-serif"]
    finally:
        plt.close(figure)
