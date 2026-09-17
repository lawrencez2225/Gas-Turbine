"""Exercise real default calculations through the three-mode entry point."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "app.py"
MODE_LABELS = (
    "变物性循环分析",
    "航空发动机简化模型",
    "航空发动机完整模型",
)
FULL_WORKSPACES = (
    "发动机总览",
    "推力与喷管",
    "双转子功率",
    "燃烧化学",
    "参数研究",
    "论文图与导出",
    "验证与算例对比",
)


def test_unified_app_switches_models_and_keeps_full_workspaces(monkeypatch):
    monkeypatch.delenv("GTCYCLE_MODEL", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert tuple(app.sidebar.radio(key="model_mode").options) == MODE_LABELS
    assert app.sidebar.radio(key="model_mode").value == MODE_LABELS[0]
    assert any("燃气轮机循环" in item.value for item in app.title)

    app.sidebar.radio(key="model_mode").set_value(MODE_LABELS[1]).run()
    assert not app.exception
    assert any("AET" in item.value for item in app.title)
    assert "05 基础涡扇推进" in app.sidebar.radio(key="aet_chapter").options

    app.sidebar.radio(key="model_mode").set_value(MODE_LABELS[2]).run()
    assert not app.exception
    assert not app.error
    assert any("双转子分排涡扇" in item.value for item in app.title)
    # Test the shipped default mechanism; do not silently select a fallback.
    assert (
        app.sidebar.selectbox(key="tf_mechanism").value
        == "HyChem A2NOx（含 NOx）"
    )
    assert tuple(item.label for item in app.tabs) == FULL_WORKSPACES
    assert any(item.label == "净推力" for item in app.metric)
    assert any(item.label == "TSFC" for item in app.metric)

    app.sidebar.radio(key="model_mode").set_value(MODE_LABELS[0]).run()
    assert not app.exception
    assert app.sidebar.radio(key="model_mode").value == MODE_LABELS[0]
    assert any("燃气轮机循环" in item.value for item in app.title)
    assert not any("双转子分排涡扇" in item.value for item in app.title)


def test_full_launch_selection_keeps_unified_model_switcher(monkeypatch):
    monkeypatch.setenv("GTCYCLE_MODEL", "full")
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert not app.error
    assert app.sidebar.radio(key="model_mode").value == MODE_LABELS[2]
    assert tuple(app.sidebar.radio(key="model_mode").options) == MODE_LABELS
    assert tuple(item.label for item in app.tabs) == FULL_WORKSPACES
    assert (
        app.sidebar.selectbox(key="tf_mechanism").value
        == "HyChem A2NOx（含 NOx）"
    )
