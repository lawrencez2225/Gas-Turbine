"""Teaching-page transitions and invalid-input UI regression checks."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from gas_turbine_cycle.aet_app import CHAPTERS, _fan_scan
from gas_turbine_cycle.aet_turbofan import TurbofanInputs

APP = Path(__file__).parents[1] / "app.py"


def _teaching_app():
    """Open the simplified model through the unified entry point."""
    app = AppTest.from_file(str(APP), default_timeout=45)
    app.session_state["model_mode"] = "航空发动机简化模型"
    return app.run()


def test_teaching_chapters_and_nozzle_mode_switch():
    app = _teaching_app()
    assert not app.exception
    assert "AET" in app.title[0].value
    assert app.sidebar.radio(key="model_mode").value == "航空发动机简化模型"
    for chapter in CHAPTERS[1:]:
        app.sidebar.radio(key="aet_chapter").set_value(chapter).run()
        assert not app.exception
    app.sidebar.radio(key="aet_chapter").set_value(CHAPTERS[3]).run()
    app.selectbox(key="j_nozzle").set_value("收敛喷管（可堵塞）")
    app.button[0].click().run()
    assert not app.exception
    assert any("欠膨胀" in warning.value for warning in app.warning)
    app.selectbox(key="j_nozzle").set_value("理想完全膨胀（面积随设计点匹配）")
    app.button[0].click().run()
    assert not app.exception
    assert not any("欠膨胀" in warning.value for warning in app.warning)


def test_invalid_cycle_keeps_parameter_exploration_available():
    app = _teaching_app()
    app.slider(key="c_rp").set_value(60.0)
    app.slider(key="c_ec").set_value(0.7)
    app.slider(key="c_et").set_value(0.7)
    app.number_input(key="c_t04").set_value(1000.0)
    app.button[0].click().run()
    assert not app.exception
    assert any("正净功" in warning.value for warning in app.warning)
    assert any("压比研究" in h.value for h in app.subheader)


def test_fan_chapter_modes_and_invalid_design():
    app = _teaching_app()
    assert not any("跟随教材做计算" in item.value for item in app.caption)
    assert CHAPTERS[4] == "05 基础涡扇推进"
    app.sidebar.radio(key="aet_chapter").set_value(CHAPTERS[4]).run()
    assert not app.exception
    assert any("核心净推力" in item.label for item in app.metric)

    app.selectbox(key="f_nozzle").set_value("收敛喷管（可堵塞）")
    app.button[0].click().run()
    assert not app.exception
    assert any("欠膨胀" in item.value for item in app.warning)

    app.checkbox(key="paper_fan_thrust").check().run()
    assert not app.exception

    app.number_input(key="f_inner_fpr").set_value(0.5)
    app.button[0].click().run()
    assert not app.exception
    assert app.warning
    assert not app.metric
    assert any("涵道比参数研究" in item.value for item in app.subheader)


def test_fan_scan_preserves_failure_reason_and_missing_values():
    frame = _fan_scan(TurbofanInputs(fan_pressure_ratio=3.0))
    missing = frame["Net thrust [kN]"].isna()
    assert missing.any()
    assert not missing.all()
    assert frame.loc[missing, "Validity"].str.len().gt(0).all()
    assert frame.loc[missing, "TSFC [kg/(kN h)]"].isna().all()
