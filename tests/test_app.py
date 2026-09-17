"""Streamlit application route and workspace smoke tests."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).parents[1] / "app.py"
BRAYTON_MODE = "简单 Brayton 循环"
TURBOFAN_MODE = "双转子分排涡扇"
FALLBACK_MECHANISM = "nDodecane-Reitz（不含 NOx 化学）"


def _new_app() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=120).run()


def _switch_to_turbofan(app: AppTest) -> AppTest:
    app.radio[0].set_value(TURBOFAN_MODE).run()
    if not any(metric.label == "净推力" for metric in app.metric):
        mechanism = next(
            widget for widget in app.selectbox if widget.label == "燃烧机理"
        )
        mechanism.set_value(FALLBACK_MECHANISM).run()
    return app


def test_dashboard_defaults_to_legacy_brayton_mode() -> None:
    app = _new_app()

    assert not app.exception
    assert app.radio[0].value == BRAYTON_MODE
    assert "变比热航空燃气轮机循环" in app.title[0].value
    assert [tab.label for tab in app.tabs] == [
        "循环总览",
        "压比扫描",
        "性能地图",
        "能量分析",
        "论文图导出",
    ]


def test_turbofan_expensive_workflows_are_explicit_buttons() -> None:
    app = _switch_to_turbofan(_new_app())
    labels = {button.label for button in app.button}
    assert "运行有限速率化学" in labels
    assert "运行参数研究" in labels
    assert "准备论文图与下载文件" in labels
    assert not any(
        "PNG（600 dpi）" in button.label for button in app.download_button
    )


def test_dashboard_switches_to_seven_turbofan_workspaces() -> None:
    app = _switch_to_turbofan(_new_app())

    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "发动机总览",
        "推力与喷管",
        "双转子功率",
        "燃烧化学",
        "参数研究",
        "论文图与导出",
        "验证与算例对比",
    ]
    assert any(metric.label == "净推力" for metric in app.metric)


def test_verification_button_produces_passed_report():
    app = _switch_to_turbofan(_new_app())
    next(button for button in app.button if button.key=="tf_verify").click().run()
    assert not app.exception
    assert any("75 / 75" in item.value for item in app.success)
    assert any(button.label=="保存算例 JSON" for button in app.download_button)


def test_imported_case_reaches_input_widgets_without_resetting_hidden_inputs():
    from gas_turbine_cycle.cases import ResearchCase
    from gas_turbine_cycle.research_ui import apply_case_to_state
    from gas_turbine_cycle.turbofan_models import TurbofanInputs
    app = _new_app()
    state = {}
    case = ResearchCase("导入测试",TurbofanInputs(altitude_m=11000.,flight_mach=.8,
                         fuel_temperature_k=320.),"ndodecane-reitz")
    apply_case_to_state(case,state)
    for key,value in state.items():
        app.session_state[key] = value
    app.radio[0].set_value(TURBOFAN_MODE).run()
    assert not app.exception
    assert next(widget for widget in app.slider if widget.key=="tf_flight_mach").value==.8
    assert any("320 K" in caption.value for caption in app.caption)
