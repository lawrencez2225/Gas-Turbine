"""Streamlit boundary for the offline two-spool separate-flow turbofan."""

from __future__ import annotations

import streamlit as st

from .combustion import CanteraCombustionBackend
from .mechanisms import MECHANISM_INSTALL_COMMAND, MechanismMissingError, resolve_mechanism
from .turbofan import solve_turbofan
from .turbofan_figures import (
    plotly_equilibrium_species,
    plotly_nozzle_operating_points,
    plotly_spool_power,
    plotly_station_conditions,
    plotly_thrust_waterfall,
)
from .turbofan_models import TurbofanInputs, TurbofanResult
from .turbofan_ui import (
    equilibrium_species_table,
    metrics_table,
    nozzle_table,
    spool_table,
    station_table,
    thrust_table,
)


HYCHEM_LABEL = "HyChem A2NOx（含 NOx）"
FALLBACK_LABEL = "nDodecane-Reitz（不含 NOx 化学）"
MECHANISM_KEYS = {
    HYCHEM_LABEL: "hychem-a2-nox",
    FALLBACK_LABEL: "ndodecane-reitz",
}
TAB_LABELS = (
    "发动机总览",
    "推力与喷管",
    "双转子功率",
    "燃烧化学",
    "参数研究",
    "论文图与导出",
)
PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "toImageButtonOptions": {"format": "png", "scale": 2},
}


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_turbofan(
    inputs: TurbofanInputs,
    mechanism_choice: str,
) -> TurbofanResult:
    mechanism = resolve_mechanism(mechanism_choice)
    backend = CanteraCombustionBackend(mechanism)
    return solve_turbofan(inputs, combustion=backend)


def _apply_preset() -> None:
    preset = st.session_state.get("tf_preset", "海平面静止")
    altitude, mach = {
        "海平面静止": (0.0, 0.0),
        "11000 m / M=0.8 巡航": (11_000.0, 0.8),
        "自定义": (
            float(st.session_state.get("tf_altitude_m", 0.0)),
            float(st.session_state.get("tf_flight_mach", 0.0)),
        ),
    }[preset]
    st.session_state["tf_altitude_m"] = altitude
    st.session_state["tf_flight_mach"] = mach


def _render_sidebar_inputs() -> tuple[TurbofanInputs, str]:
    defaults = TurbofanInputs()
    with st.sidebar:
        st.header("涡扇设计点")
        st.selectbox(
            "工况预设",
            ("海平面静止", "11000 m / M=0.8 巡航", "自定义"),
            key="tf_preset",
            on_change=_apply_preset,
        )
        mechanism_label = st.selectbox(
            "燃烧机理",
            (HYCHEM_LABEL, FALLBACK_LABEL),
            key="tf_mechanism",
        )
        ambient_label = st.radio(
            "环境模型", ("ISA", "手动"), key="tf_ambient_mode"
        )
        altitude_m = st.number_input(
            "飞行高度 / m",
            0.0,
            15_000.0,
            defaults.altitude_m,
            100.0,
            key="tf_altitude_m",
        )
        flight_mach = st.slider(
            "飞行 Mach 数",
            0.0,
            0.9,
            defaults.flight_mach,
            0.01,
            key="tf_flight_mach",
        )
        manual_temperature_k = defaults.manual_ambient_temperature_k
        manual_pressure_kpa = defaults.manual_ambient_pressure_pa / 1_000.0
        if ambient_label == "手动":
            manual_temperature_k = st.number_input(
                "环境静温 / K",
                180.0,
                330.0,
                manual_temperature_k,
                0.5,
                key="tf_manual_temperature_k",
            )
            manual_pressure_kpa = st.number_input(
                "环境静压 / kPa",
                10.0,
                120.0,
                manual_pressure_kpa,
                0.5,
                key="tf_manual_pressure_kpa",
            )
        core_flow = st.number_input(
            "核心空气流量 / (kg/s)",
            5.0,
            200.0,
            defaults.core_air_mass_flow_kg_s,
            1.0,
            key="tf_core_flow",
        )
        bypass_ratio = st.slider(
            "涵道比 BPR",
            0.0,
            20.0,
            defaults.bypass_ratio,
            0.1,
            key="tf_bypass_ratio",
        )
        fan_pressure_ratio = st.slider(
            "风扇压比 FPR",
            1.01,
            2.2,
            defaults.fan_pressure_ratio,
            0.01,
            key="tf_fpr",
        )
        overall_pressure_ratio = st.slider(
            "总压比 OPR",
            2.0,
            60.0,
            defaults.overall_pressure_ratio,
            0.5,
            key="tf_opr",
        )
        turbine_inlet_temperature_k = st.slider(
            "涡轮进口总温 TIT / K",
            1_000,
            1_800,
            int(defaults.turbine_inlet_temperature_k),
            10,
            key="tf_tit",
        )
        with st.expander("高级部件参数"):
            inlet_recovery = st.slider(
                "进气道总压恢复",
                0.85,
                1.0,
                defaults.inlet_pressure_recovery,
                0.005,
                key="tf_inlet_recovery",
            )
            fan_efficiency = st.slider(
                "风扇等熵效率",
                0.70,
                1.0,
                defaults.fan_efficiency,
                0.01,
                key="tf_fan_efficiency",
            )
            hpc_efficiency = st.slider(
                "HPC 等熵效率",
                0.70,
                1.0,
                defaults.hpc_efficiency,
                0.01,
                key="tf_hpc_efficiency",
            )
            hpt_efficiency = st.slider(
                "HPT 等熵效率",
                0.70,
                1.0,
                defaults.hpt_efficiency,
                0.01,
                key="tf_hpt_efficiency",
            )
            lpt_efficiency = st.slider(
                "LPT 等熵效率",
                0.70,
                1.0,
                defaults.lpt_efficiency,
                0.01,
                key="tf_lpt_efficiency",
            )
            high_mechanical = st.slider(
                "高压轴机械效率",
                0.95,
                1.0,
                defaults.high_spool_mechanical_efficiency,
                0.005,
                key="tf_high_mechanical",
            )
            low_mechanical = st.slider(
                "低压轴机械效率",
                0.95,
                1.0,
                defaults.low_spool_mechanical_efficiency,
                0.005,
                key="tf_low_mechanical",
            )
            combustor_recovery = st.slider(
                "燃烧室总压恢复",
                0.85,
                1.0,
                defaults.combustor_pressure_recovery,
                0.005,
                key="tf_combustor_recovery",
            )
            combustion_efficiency = st.slider(
                "燃烧效率",
                0.90,
                1.0,
                defaults.combustion_efficiency,
                0.005,
                key="tf_combustion_efficiency",
            )
            core_duct_recovery = st.slider(
                "核心管道总压恢复",
                0.85,
                1.0,
                defaults.core_duct_pressure_recovery,
                0.005,
                key="tf_core_duct_recovery",
            )
            bypass_duct_recovery = st.slider(
                "涵道总压恢复",
                0.85,
                1.0,
                defaults.bypass_duct_pressure_recovery,
                0.005,
                key="tf_bypass_duct_recovery",
            )
            core_nozzle_efficiency = st.slider(
                "核心喷管效率",
                0.85,
                1.0,
                defaults.core_nozzle_efficiency,
                0.005,
                key="tf_core_nozzle_efficiency",
            )
            bypass_nozzle_efficiency = st.slider(
                "涵道喷管效率",
                0.85,
                1.0,
                defaults.bypass_nozzle_efficiency,
                0.005,
                key="tf_bypass_nozzle_efficiency",
            )
    return (
        TurbofanInputs(
            altitude_m=float(altitude_m),
            flight_mach=float(flight_mach),
            ambient_mode="isa" if ambient_label == "ISA" else "manual",
            manual_ambient_temperature_k=float(manual_temperature_k),
            manual_ambient_pressure_pa=float(manual_pressure_kpa) * 1_000.0,
            core_air_mass_flow_kg_s=float(core_flow),
            bypass_ratio=float(bypass_ratio),
            fan_pressure_ratio=float(fan_pressure_ratio),
            overall_pressure_ratio=float(overall_pressure_ratio),
            turbine_inlet_temperature_k=float(turbine_inlet_temperature_k),
            inlet_pressure_recovery=float(inlet_recovery),
            fan_efficiency=float(fan_efficiency),
            hpc_efficiency=float(hpc_efficiency),
            hpt_efficiency=float(hpt_efficiency),
            lpt_efficiency=float(lpt_efficiency),
            high_spool_mechanical_efficiency=float(high_mechanical),
            low_spool_mechanical_efficiency=float(low_mechanical),
            combustor_pressure_recovery=float(combustor_recovery),
            combustion_efficiency=float(combustion_efficiency),
            core_duct_pressure_recovery=float(core_duct_recovery),
            bypass_duct_pressure_recovery=float(bypass_duct_recovery),
            core_nozzle_efficiency=float(core_nozzle_efficiency),
            bypass_nozzle_efficiency=float(bypass_nozzle_efficiency),
        ),
        MECHANISM_KEYS[mechanism_label],
    )


_ISSUE_TEXT = {
    "INVALID_OPR_OR_FPR": "OPR 必须大于 FPR，且两者必须位于允许范围",
    "COMBUSTION_FAR_NOT_BRACKETED": "目标涡轮进口温度无法在允许油气比内达到",
    "COMBUSTION_EQUILIBRIUM_FAILED": "平衡燃烧求解失败",
    "HPT_INSUFFICIENT_ENTHALPY": "高压涡轮可用焓降不足",
    "LPT_INSUFFICIENT_ENTHALPY": "低压涡轮可用焓降不足",
    "NO_AVAILABLE_NOZZLE_PRESSURE_RATIO": "喷管没有可用膨胀压比",
    "NON_POSITIVE_NET_THRUST": "当前工况净推力非正",
    "SPOOL_POWER_RESIDUAL": "转子功率平衡残差超限",
}


def _issues_text(issues: tuple[str, ...]) -> str:
    return "；".join(_ISSUE_TEXT.get(issue, issue) for issue in issues)


def render_turbofan_dashboard() -> None:
    inputs, mechanism_choice = _render_sidebar_inputs()
    st.title("双转子分排涡扇推进与燃烧分析")
    st.caption(
        "变比热物性 · 双转子功率匹配 · 双收敛喷管 · "
        "Cantera 燃烧化学 · 安装后完全离线"
    )
    try:
        with st.spinner("正在求解涡扇设计点…"):
            result = _cached_turbofan(inputs, mechanism_choice)
    except MechanismMissingError:
        st.error("本地 HyChem A2NOx 机理尚未安装。")
        st.code(MECHANISM_INSTALL_COMMAND, language="powershell")
        st.info("也可以在侧栏明确选择 nDodecane-Reitz（不含 NOx 化学）。")
        st.stop()
    if not result.valid:
        st.error("当前工况无有效涡扇解：" + _issues_text(result.issues))
        st.stop()

    assert result.metrics is not None
    assert result.thrust is not None
    metric_columns = st.columns(6)
    metric_columns[0].metric(
        "净推力", f"{result.thrust.net_thrust_n / 1000:.2f} kN"
    )
    metric_columns[1].metric(
        "比推力", f"{result.metrics.specific_thrust_n_per_kg_s:.2f} N/(kg/s)"
    )
    metric_columns[2].metric(
        "TSFC", f"{result.metrics.tsfc_kg_per_kn_h:.2f} kg/(kN·h)"
    )
    metric_columns[3].metric("燃油空气比", f"{result.metrics.fuel_air_ratio:.5f}")
    metric_columns[4].metric(
        "实际 OPR", f"{result.metrics.actual_overall_pressure_ratio:.2f}"
    )
    metric_columns[5].metric("总效率", f"{result.metrics.overall_efficiency:.2%}")

    tabs = st.tabs(TAB_LABELS)
    with tabs[0]:
        st.plotly_chart(
            plotly_station_conditions(result),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        st.dataframe(station_table(result), hide_index=True)
        st.dataframe(metrics_table(result), hide_index=True)

    with tabs[1]:
        st.plotly_chart(
            plotly_thrust_waterfall(result),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        st.plotly_chart(
            plotly_nozzle_operating_points(result),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        st.dataframe(thrust_table(result), hide_index=True)
        st.dataframe(nozzle_table(result), hide_index=True)

    with tabs[2]:
        st.plotly_chart(
            plotly_spool_power(result),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        st.dataframe(spool_table(result), hide_index=True)
        st.caption(
            f"高压转子相对残差：{result.metrics.high_spool_relative_residual:.3e}"
        )
        st.caption(
            f"低压转子相对残差：{result.metrics.low_spool_relative_residual:.3e}"
        )

    with tabs[3]:
        assert result.combustion is not None
        st.plotly_chart(
            plotly_equilibrium_species(result.combustion),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        st.dataframe(
            equilibrium_species_table(result.combustion), hide_index=True
        )
        if result.combustion.supports_nox:
            st.caption("当前机理包含 NO/NO₂/N₂O 高温气相化学。")
        else:
            st.warning(
                "当前备用机理不含 NOx 化学；界面不会生成虚假 NOx 数据。"
            )

    with tabs[4]:
        st.info(
            "二维参数研究只在用户点击运行按钮后计算，普通页面重绘不会启动网格求解。"
        )

    with tabs[5]:
        st.info("论文图使用 Matplotlib；PNG 导出固定为 600 dpi。")


__all__ = ["render_turbofan_dashboard"]
