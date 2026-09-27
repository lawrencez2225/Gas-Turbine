"""Streamlit boundary for the offline two-spool separate-flow turbofan."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.figure import Figure

from .combustion import CanteraCombustionBackend, solve_finite_rate
from .exports import csv_bytes, figure_bytes, json_bytes
from .i18n import get_language, tr
from .mechanisms import (
    MECHANISM_INSTALL_COMMAND,
    MechanismMissingError,
    mechanism_metadata,
    resolve_mechanism,
)
from .research_ui import (
    case_export_panel,
    case_import_sidebar,
    comparison_panel,
    verification_panel,
)
from .scan_ui import scan_controls
from .turbofan import solve_turbofan
from .turbofan_analysis import altitude_mach_map, bpr_fpr_map, opr_tit_map
from .turbofan_figures import (
    matplotlib_equilibrium_species,
    matplotlib_spool_balance,
    matplotlib_station_conditions,
    matplotlib_thrust_breakdown,
    matplotlib_turbofan_map,
    plotly_equilibrium_species,
    plotly_finite_rate,
    plotly_nozzle_operating_points,
    plotly_spool_power,
    plotly_station_conditions,
    plotly_thrust_waterfall,
    plotly_turbofan_map,
)
from .turbofan_models import (
    CombustionResult,
    FiniteRateResult,
    FlowStation,
    TurbofanInputs,
    TurbofanMapData,
    TurbofanResult,
)
from .turbofan_ui import (
    equilibrium_species_table,
    finite_rate_table,
    input_assumptions_payload,
    localized_table,
    map_table,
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
    "验证与算例对比",
)
_OPTION_ENGLISH = {
    HYCHEM_LABEL: "HyChem A2NOx (including NOx)",
    FALLBACK_LABEL: "nDodecane-Reitz (no NOx chemistry)",
    "海平面静止": "Sea-level static",
    "11000 m / M=0.8 巡航": "Cruise: 11,000 m / M = 0.8",
    "自定义": "Custom",
    "ISA": "ISA",
    "手动": "Manual",
    "发动机总览": "Engine overview",
    "推力与喷管": "Thrust and nozzles",
    "双转子功率": "Two-spool power balance",
    "燃烧化学": "Combustion chemistry",
    "参数研究": "Parametric study",
    "论文图与导出": "Publication figures and export",
    "验证与算例对比": "Verification and case comparison",
    "BPR / FPR": "BPR / FPR",
    "OPR / TIT": "OPR / TET",
    "高度 / Mach": "Altitude / Mach number",
    "净推力": "Net thrust",
    "比推力": "Specific thrust (total inlet airflow)",
    "TSFC": "TSFC",
    "站位温度与压力": "Station temperature and pressure",
    "推力分解": "Thrust breakdown",
    "双转子功率平衡": "Two-spool power balance",
    "平衡燃烧组分": "Equilibrium combustion composition",
}
PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "toImageButtonOptions": {"format": "png", "scale": 2},
}
MapKind = Literal["bpr_fpr", "opr_tit", "altitude_mach"]
FiniteRateSignature = tuple[tuple[TurbofanInputs, str], float, float]
PublicationSignature = tuple[
    tuple[TurbofanInputs, str], str, str | None, int | None, str
]


def _option_label(value: str, *, language: str | None = None) -> str:
    """Translate display labels without changing saved widget values."""

    return tr(value, _OPTION_ENGLISH.get(value, value), language=language)


def _session_signature(
    inputs: TurbofanInputs,
    mechanism_choice: str,
) -> tuple[TurbofanInputs, str]:
    return inputs, mechanism_choice


def _finite_rate_signature(
    inputs: TurbofanInputs,
    mechanism_choice: str,
    primary_phi: float,
    residence_time_ms: float,
) -> FiniteRateSignature:
    return (
        _session_signature(inputs, mechanism_choice),
        float(primary_phi),
        float(residence_time_ms),
    )


def _run_finite_rate_workspace(
    equilibrium: CombustionResult,
    *,
    inlet_air: FlowStation,
    local_equivalence_ratio: float,
    residence_times_s: Sequence[float],
    signature: FiniteRateSignature,
) -> FiniteRateResult | None:
    st.session_state.pop("tf_finite_rate_result", None)
    st.session_state.pop("tf_finite_rate_signature", None)
    try:
        finite_rate = solve_finite_rate(
            equilibrium,
            inlet_air=inlet_air,
            local_equivalence_ratio=local_equivalence_ratio,
            residence_times_s=residence_times_s,
        )
    except Exception as exc:
        st.error(
            tr(
                "有限速率化学求解失败；发动机设计点结果仍可继续使用。",
                "Finite-rate chemistry failed; the engine design-point "
                "results remain available.",
            )
            + f"（{type(exc).__name__}: {exc}）"
        )
        return None

    st.session_state["tf_finite_rate_result"] = finite_rate
    st.session_state["tf_finite_rate_signature"] = signature
    return finite_rate


def _map_signature(
    inputs: TurbofanInputs,
    mechanism_choice: str,
    map_kind: MapKind,
    resolution: int,
) -> tuple[tuple[TurbofanInputs, str], MapKind, int]:
    return (
        _session_signature(inputs, mechanism_choice),
        map_kind,
        int(resolution),
    )


def _publication_signature(
    inputs: TurbofanInputs,
    mechanism_choice: str,
    stem: str,
    selected_metric: str,
    map_result: TurbofanMapData | object | None,
) -> PublicationSignature:
    is_map = stem == "turbofan_map"
    return (
        _session_signature(inputs, mechanism_choice),
        stem,
        selected_metric if is_map else None,
        id(map_result) if is_map and map_result is not None else None,
        get_language(),
    )


def _prepare_publication_workspace(
    *,
    requested: bool,
    signature: PublicationSignature | tuple[object, ...],
    factory: Callable[[], Figure],
    stem: str,
) -> dict[str, str | bytes] | None:
    """Build and serialize a selected paper figure only on explicit request."""

    signature_key = "tf_publication_signature"
    files_key = "tf_publication_files"
    if st.session_state.get(signature_key) != signature:
        st.session_state.pop(signature_key, None)
        st.session_state.pop(files_key, None)
    if not requested:
        prepared = st.session_state.get(files_key)
        return prepared if isinstance(prepared, dict) else None

    st.session_state.pop(signature_key, None)
    st.session_state.pop(files_key, None)
    figure = factory()
    try:
        prepared: dict[str, str | bytes] = {
            "stem": stem,
            "png": figure_bytes(figure, "png", dpi=600),
            "svg": figure_bytes(figure, "svg", dpi=600),
            "pdf": figure_bytes(figure, "pdf", dpi=600),
        }
    finally:
        plt.close(figure)
    st.session_state[files_key] = prepared
    st.session_state[signature_key] = signature
    return prepared


def _render_dashboard_assumptions(
    inputs: TurbofanInputs, *, language: str = "en"
) -> None:
    st.caption(
        tr(
            "界面研究范围：核心空气流量 5-200 kg/s。燃油温度固定为 "
            f"{inputs.fuel_temperature_k:g} K"
            "（默认 300 K，除非通过代码更改）；"
            "界面不提供燃油温度输入。变物性与化学反应属于扩展模型，"
            "不等同于教材中的定比热循环模型。",
            "UI-enforced study limit: core airflow 5-200 kg/s. "
            "Fuel temperature"
            f" remains {inputs.fuel_temperature_k:g} K as the TurbofanInputs"
            " fixed/default assumption (300 K unless code-level inputs are"
            " supplied); there is no fuel-temperature widget. "
            "Variable properties"
            " and reaction chemistry are model extensions, not a direct"
            " reproduction of the textbook constant-property cycle.",
            language=language,
        )
    )


def _render_combustion_provenance(
    mechanism_choice: str, *, language: str = "en"
) -> None:
    metadata = mechanism_metadata(mechanism_choice)
    st.markdown(
        tr("**所选机理：** ", "**Selected mechanism:** ", language=language)
        + metadata.display_name
    )
    st.markdown(
        tr("**化学模型：** ", "**Chemistry:** ", language=language)
        + tr(
            (
                "高温气相化学；HyChem v2 + Glarborg NOx 化学；"
                if metadata.is_jet_a_hychem
                else "Cantera 内置气相化学；nDodecane-Reitz "
                "（不含 NOx，并非 Jet-A HyChem）；"
            )
            + f"{metadata.species_count} 个组分 / "
            f"{metadata.cantera_reaction_objects} 个 Cantera 反应对象。",
            f"{metadata.chemistry_scope};"
            f" {metadata.chemistry_model}; {metadata.species_count} species /"
            f" {metadata.cantera_reaction_objects} Cantera reaction objects.",
            language=language,
        )
    )
    if metadata.includes_ntc_low_temperature_chemistry:
        st.caption(
            tr(
                "该机理包含低温化学。",
                "This mechanism includes low-temperature chemistry.",
                language=language,
            )
        )
    else:
        st.caption(
            tr(
                "该机理不含 NTC 低温化学。",
                "This mechanism has no NTC low-temperature chemistry.",
                language=language,
            )
        )
    if metadata.official_source_url is not None:
        st.caption(
            tr("官方来源：", "Official source: ", language=language)
            + metadata.official_source_url
        )
    if metadata.citation is not None:
        st.caption(
            tr("参考文献：", "Citation: ", language=language)
            + metadata.citation
        )
    if not metadata.supports_nox or not metadata.is_jet_a_hychem:
        st.warning(
            tr(
                "所选备用机理为 nDodecane-Reitz：不含 NOx 化学，"
                "并非 Jet-A HyChem。",
                "Selected fallback is nDodecane-Reitz: no NOx chemistry; "
                "not Jet-A HyChem.",
                language=language,
            )
        )
    limits = metadata.scientific_limits
    certification = (
        "certification emissions"
        if limits.certification_emissions
        else "not certification emissions"
    )
    st.warning(
        tr(
            "模型输出为均相反应器、机理层面的趋势，"
            "不是排放认证结果。未解析喷雾/雾化、液滴蒸发、空间混合、"
            "燃烧室/火焰筒流场和壁面传热。",
            f"Model output: {limits.model_output}; {certification}. "
            "Excluded physics: " + "; ".join(limits.excluded_physics) + ".",
            language=language,
        )
    )


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_turbofan(
    inputs: TurbofanInputs,
    mechanism_choice: str,
) -> TurbofanResult:
    mechanism = resolve_mechanism(mechanism_choice)
    backend = CanteraCombustionBackend(mechanism)
    return solve_turbofan(inputs, combustion=backend)


@st.cache_data(show_spinner=False, max_entries=12)
def _cached_turbofan_map(
    inputs: TurbofanInputs,
    mechanism_choice: str,
    map_kind: MapKind,
    resolution: int,
) -> TurbofanMapData:
    mechanism = resolve_mechanism(mechanism_choice)
    backend = CanteraCombustionBackend(mechanism)
    dispatch = {
        "bpr_fpr": bpr_fpr_map,
        "opr_tit": opr_tit_map,
        "altitude_mach": altitude_mach_map,
    }
    return dispatch[map_kind](
        inputs,
        resolution=resolution,
        combustion=backend,
    )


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
    defaults = st.session_state.get("tf_case_hidden_inputs", TurbofanInputs())
    option_label = partial(_option_label, language=get_language())
    with st.sidebar:
        st.header(tr("涡扇设计点", "Turbofan design point"))
        st.selectbox(
            tr("工况预设", "Operating-condition preset"),
            ("海平面静止", "11000 m / M=0.8 巡航", "自定义"),
            key="tf_preset",
            format_func=option_label,
            on_change=_apply_preset,
        )
        mechanism_label = st.selectbox(
            tr("燃烧机理", "Reaction mechanism"),
            (HYCHEM_LABEL, FALLBACK_LABEL),
            key="tf_mechanism",
            format_func=option_label,
        )
        ambient_label = st.radio(
            tr("环境模型", "Ambient conditions"),
            ("ISA", "手动"),
            key="tf_ambient_mode",
            format_func=option_label,
        )
        altitude_m = st.number_input(
            tr("飞行高度 / m", "Flight altitude / m"),
            0.0,
            15_000.0,
            defaults.altitude_m,
            100.0,
            key="tf_altitude_m",
        )
        flight_mach = st.slider(
            tr("飞行 Mach 数", "Flight Mach number"),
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
                tr("环境静温 / K", "Ambient static temperature / K"),
                180.0,
                330.0,
                manual_temperature_k,
                0.5,
                key="tf_manual_temperature_k",
            )
            manual_pressure_kpa = st.number_input(
                tr("环境静压 / kPa", "Ambient static pressure / kPa"),
                10.0,
                120.0,
                manual_pressure_kpa,
                0.5,
                key="tf_manual_pressure_kpa",
            )
        core_flow = st.number_input(
            tr("核心空气流量 / (kg/s)", "Core air mass flow / (kg/s)"),
            5.0,
            200.0,
            defaults.core_air_mass_flow_kg_s,
            1.0,
            key="tf_core_flow",
        )
        bypass_ratio = st.slider(
            tr("涵道比 BPR", "Bypass ratio (BPR)"),
            0.0,
            20.0,
            defaults.bypass_ratio,
            0.1,
            key="tf_bypass_ratio",
        )
        fan_pressure_ratio = st.slider(
            tr("风扇压比 FPR", "Fan pressure ratio (FPR)"),
            1.01,
            2.2,
            defaults.fan_pressure_ratio,
            0.01,
            key="tf_fpr",
        )
        overall_pressure_ratio = st.slider(
            tr("总压比 OPR", "Overall pressure ratio (OPR)"),
            2.0,
            60.0,
            defaults.overall_pressure_ratio,
            0.5,
            key="tf_opr",
            help=tr(
                "OPR 包括核心流经过风扇的增压，OPR = FPR × HPC 压比。",
                "OPR includes compression by the fan in the core stream: "
                "OPR = FPR × HPC pressure ratio.",
            ),
        )
        turbine_inlet_temperature_k = st.slider(
            tr("涡轮进口总温 TIT / K", "Turbine entry temperature (TET) / K"),
            1_000,
            1_800,
            int(defaults.turbine_inlet_temperature_k),
            10,
            key="tf_tit",
        )
        with st.expander(tr("高级部件参数", "Advanced component parameters")):
            inlet_recovery = st.slider(
                tr("进气道总压恢复", "Intake stagnation-pressure recovery"),
                0.85,
                1.0,
                defaults.inlet_pressure_recovery,
                0.005,
                key="tf_inlet_recovery",
            )
            fan_efficiency = st.slider(
                tr("风扇等熵效率", "Fan isentropic efficiency"),
                0.70,
                1.0,
                defaults.fan_efficiency,
                0.01,
                key="tf_fan_efficiency",
            )
            hpc_efficiency = st.slider(
                tr("HPC 等熵效率", "HPC isentropic efficiency"),
                0.70,
                1.0,
                defaults.hpc_efficiency,
                0.01,
                key="tf_hpc_efficiency",
            )
            hpt_efficiency = st.slider(
                tr("HPT 等熵效率", "HPT isentropic efficiency"),
                0.70,
                1.0,
                defaults.hpt_efficiency,
                0.01,
                key="tf_hpt_efficiency",
            )
            lpt_efficiency = st.slider(
                tr("LPT 等熵效率", "LPT isentropic efficiency"),
                0.70,
                1.0,
                defaults.lpt_efficiency,
                0.01,
                key="tf_lpt_efficiency",
            )
            high_mechanical = st.slider(
                tr(
                    "高压轴机械效率",
                    "High-pressure spool mechanical efficiency",
                ),
                0.95,
                1.0,
                defaults.high_spool_mechanical_efficiency,
                0.005,
                key="tf_high_mechanical",
            )
            low_mechanical = st.slider(
                tr(
                    "低压轴机械效率",
                    "Low-pressure spool mechanical efficiency",
                ),
                0.95,
                1.0,
                defaults.low_spool_mechanical_efficiency,
                0.005,
                key="tf_low_mechanical",
            )
            combustor_recovery = st.slider(
                tr("燃烧室总压恢复", "Combustor stagnation-pressure recovery"),
                0.85,
                1.0,
                defaults.combustor_pressure_recovery,
                0.005,
                key="tf_combustor_recovery",
            )
            combustion_efficiency = st.slider(
                tr("燃烧效率", "Combustion efficiency"),
                0.90,
                1.0,
                defaults.combustion_efficiency,
                0.005,
                key="tf_combustion_efficiency",
            )
            core_duct_recovery = st.slider(
                tr(
                    "核心管道总压恢复",
                    "Core-duct stagnation-pressure recovery",
                ),
                0.85,
                1.0,
                defaults.core_duct_pressure_recovery,
                0.005,
                key="tf_core_duct_recovery",
            )
            bypass_duct_recovery = st.slider(
                tr("涵道总压恢复", "Bypass-duct stagnation-pressure recovery"),
                0.85,
                1.0,
                defaults.bypass_duct_pressure_recovery,
                0.005,
                key="tf_bypass_duct_recovery",
            )
            core_nozzle_efficiency = st.slider(
                tr("核心喷管效率", "Core nozzle efficiency"),
                0.85,
                1.0,
                defaults.core_nozzle_efficiency,
                0.005,
                key="tf_core_nozzle_efficiency",
            )
            bypass_nozzle_efficiency = st.slider(
                tr("涵道喷管效率", "Bypass nozzle efficiency"),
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
            fuel_temperature_k=defaults.fuel_temperature_k,
            fuel_lhv_j_per_kg=defaults.fuel_lhv_j_per_kg,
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
_ISSUE_ENGLISH = {
    "INVALID_OPR_OR_FPR": "OPR must exceed FPR and both must be in range",
    "COMBUSTION_FAR_NOT_BRACKETED": (
        "Target TET cannot be reached within the allowed fuel-air ratios"
    ),
    "COMBUSTION_EQUILIBRIUM_FAILED": "Equilibrium combustion solver failed",
    "HPT_INSUFFICIENT_ENTHALPY": "Insufficient HPT enthalpy drop",
    "LPT_INSUFFICIENT_ENTHALPY": "Insufficient LPT enthalpy drop",
    "NO_AVAILABLE_NOZZLE_PRESSURE_RATIO": (
        "No pressure ratio available for nozzle expansion"
    ),
    "NON_POSITIVE_NET_THRUST": "Non-positive net thrust",
    "SPOOL_POWER_RESIDUAL": "Spool power-balance residual exceeds tolerance",
}


def _issues_text(issues: tuple[str, ...]) -> str:
    return tr("；", "; ").join(
        tr(_ISSUE_TEXT.get(issue, issue), _ISSUE_ENGLISH.get(issue, issue))
        for issue in issues
    )


def render_turbofan_dashboard() -> None:
    language = get_language()
    option_label = partial(_option_label, language=language)
    case_import_sidebar()
    inputs, mechanism_choice = _render_sidebar_inputs()
    old_scan = st.session_state.get("tf_scan_signature")
    if old_scan and old_scan[0] != _session_signature(
        inputs, mechanism_choice
    ):
        job = st.session_state.get("tf_scan_job")
        if job is not None:
            job.cancel()
    st.title(
        tr(
            "双转子分排涡扇推进与燃烧分析",
            "Two-spool separate-flow turbofan: propulsion and combustion",
        )
    )
    st.caption(
        tr(
            "变比热物性 · 双转子功率匹配 · 双收敛喷管 · "
            "Cantera 燃烧化学 · 安装后完全离线",
            "Variable properties · Two-spool power balance · "
            "Separate convergent nozzles · Cantera chemistry extension · "
            "Offline after installation",
        )
    )
    with st.expander(tr("模型假设与适用范围", "Model assumptions and scope")):
        _render_dashboard_assumptions(inputs, language=language)
    try:
        with st.spinner(
            tr("正在求解涡扇设计点…", "Solving the turbofan design point…")
        ):
            result = _cached_turbofan(inputs, mechanism_choice)
    except MechanismMissingError:
        st.error(
            tr(
                "本地 HyChem A2NOx 机理尚未安装。",
                "The HyChem A2NOx mechanism is not installed locally.",
            )
        )
        st.code(MECHANISM_INSTALL_COMMAND, language="powershell")
        st.info(
            tr(
                "也可以在侧栏明确选择 nDodecane-Reitz（不含 NOx 化学）。",
                "Alternatively, explicitly select nDodecane-Reitz "
                "(no NOx chemistry) in the sidebar.",
            )
        )
        st.stop()
    if not result.valid:
        st.error(
            tr("当前工况无有效涡扇解：", "No valid turbofan solution: ")
            + _issues_text(result.issues)
        )
        st.stop()

    assert result.metrics is not None
    assert result.thrust is not None
    metric_columns = st.columns(3) + st.columns(3)
    metric_columns[0].metric(
        tr("净推力", "Net thrust"),
        f"{result.thrust.net_thrust_n / 1000:.2f} kN",
    )
    metric_columns[1].metric(
        tr("比推力", "Specific thrust"),
        f"{result.metrics.specific_thrust_n_per_kg_s:.2f} N/(kg/s)",
        help=tr(
            "此模型按总进口空气流量（核心流 + 涵道流）归一化。",
            "Net thrust per unit total inlet air mass flow (core + bypass). "
            "This differs from the core-flow basis used in the AET notes.",
        ),
    )
    metric_columns[2].metric(
        "TSFC",
        f"{result.metrics.tsfc_kg_per_kn_h:.2f} kg/(kN·h)",
        help=tr("推力耗油率", "Thrust-specific fuel consumption"),
    )
    metric_columns[3].metric(
        tr("燃油空气比", "Fuel-air ratio"),
        f"{result.metrics.fuel_air_ratio:.5f}",
    )
    metric_columns[4].metric(
        tr("实际 OPR", "Actual OPR"),
        f"{result.metrics.actual_overall_pressure_ratio:.2f}",
    )
    metric_columns[5].metric(
        tr("总效率", "Overall efficiency"),
        f"{result.metrics.overall_efficiency:.2%}",
    )
    if result.metrics.efficiency_split_note is not None:
        st.warning(
            tr(
                "此工况的喷流功率效率分解不适用：计入燃料增质、"
                "而近似式未完整计入携带燃料动能，可能出现推进效率超过 100% "
                "或喷流功率非正。热效率与推进效率留空，不作截断；"
                "净推力、TSFC 和直接计算的总效率仍然保留。",
                "The jet-power efficiency split is not applicable here: "
                "fuel mass addition is included, but the approximation does "
                "not fully account for carried-fuel kinetic energy. This may "
                "give propulsive efficiency above 100% or non-positive jet "
                "power. Thermal and propulsive efficiencies are left blank, "
                "not clipped. Net thrust, TSFC and directly calculated "
                "overall efficiency are retained.",
            )
        )

    current_finite_rate_result = None
    current_map_result = None
    tabs = st.tabs([option_label(label) for label in TAB_LABELS])
    with tabs[0]:
        st.plotly_chart(
            plotly_station_conditions(result, language=language),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        st.dataframe(
            localized_table(station_table(result), language), hide_index=True
        )
        st.dataframe(
            localized_table(
                metrics_table(result, include_notes=True), language
            ),
            hide_index=True,
        )

    with tabs[1]:
        st.plotly_chart(
            plotly_thrust_waterfall(result, language=language),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        st.plotly_chart(
            plotly_nozzle_operating_points(result, language=language),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        st.dataframe(
            localized_table(thrust_table(result), language), hide_index=True
        )
        st.dataframe(
            localized_table(nozzle_table(result), language), hide_index=True
        )

    with tabs[2]:
        st.plotly_chart(
            plotly_spool_power(result, language=language),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        st.dataframe(
            localized_table(spool_table(result), language), hide_index=True
        )
        st.caption(
            tr("高压转子相对残差：", "High-pressure spool relative residual: ")
            + f"{result.metrics.high_spool_relative_residual:.3e}"
        )
        st.caption(
            tr("低压转子相对残差：", "Low-pressure spool relative residual: ")
            + f"{result.metrics.low_spool_relative_residual:.3e}"
        )

    with tabs[3]:
        assert result.combustion is not None
        st.plotly_chart(
            plotly_equilibrium_species(result.combustion, language=language),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        st.dataframe(
            localized_table(
                equilibrium_species_table(result.combustion), language
            ),
            hide_index=True,
        )
        if result.combustion.supports_nox:
            st.caption(
                tr(
                    "当前机理包含 NO/NO₂/N₂O 高温气相化学。",
                    "The selected mechanism includes high-temperature "
                    "gas-phase NO/NO₂/N₂O chemistry.",
                )
            )
        else:
            st.warning(
                tr(
                    "当前备用机理不含 NOx 化学；界面不会生成虚假 NOx 数据。",
                    "The fallback mechanism has no NOx chemistry; "
                    "no NOx data are fabricated.",
                )
            )

        _render_combustion_provenance(mechanism_choice, language=language)

        primary_phi = st.slider(
            tr("主燃区局部当量比", "Primary-zone local equivalence ratio"),
            0.5,
            1.2,
            0.8,
            0.05,
            key="tf_primary_phi",
        )
        residence_time_ms = st.slider(
            tr("最大平均停留时间 / ms", "Maximum mean residence time / ms"),
            0.1,
            50.0,
            2.0,
            0.1,
            key="tf_residence_ms",
        )
        finite_signature = _finite_rate_signature(
            inputs,
            mechanism_choice,
            primary_phi,
            residence_time_ms,
        )
        if (
            st.session_state.get("tf_finite_rate_signature")
            != finite_signature
        ):
            st.session_state.pop("tf_finite_rate_result", None)
            st.session_state.pop("tf_finite_rate_signature", None)
        if st.button(
            tr("运行有限速率化学", "Run finite-rate chemistry"),
            type="primary",
            key="tf_run_finite_rate",
        ):
            residence_times = tuple(
                np.geomspace(
                    1.0e-4,
                    float(residence_time_ms) / 1000.0,
                    31,
                )
            )
            _run_finite_rate_workspace(
                result.combustion,
                inlet_air=result.station("3"),
                local_equivalence_ratio=float(primary_phi),
                residence_times_s=residence_times,
                signature=finite_signature,
            )
        if (
            st.session_state.get("tf_finite_rate_signature")
            == finite_signature
        ):
            current_finite_rate_result = st.session_state.get(
                "tf_finite_rate_result"
            )
        if current_finite_rate_result is not None:
            st.plotly_chart(
                plotly_finite_rate(
                    current_finite_rate_result, language=language
                ),
                width="stretch",
                config=PLOTLY_CONFIG,
            )
            st.dataframe(
                localized_table(
                    finite_rate_table(current_finite_rate_result), language
                ),
                hide_index=True,
            )
            st.caption(
                tr(
                    "理想化全混主燃区后接绝热掺混；"
                    "结果对所用化学机理与停留时间敏感。",
                    current_finite_rate_result.disclaimer,
                )
            )
            st.caption(
                tr(
                    "停留时间按反应器质量/流率控制；这是均相模型的平均值，"
                    "不代表真实燃烧室的停留时间分布。",
                    "Mean residence time is controlled as reactor mass / "
                    "mass flow rate. This homogeneous-reactor mean does not "
                    "represent a real combustor residence-time distribution.",
                )
            )
            if current_finite_rate_result.issues:
                st.warning("；".join(current_finite_rate_result.issues))

    with tabs[4]:
        st.info(
            tr(
                "二维参数研究只在用户点击运行按钮后计算，普通页面重绘不会启动网格求解。",
                "Two-dimensional parametric studies run only on request; "
                "ordinary page reruns do not start a grid calculation.",
            )
        )
        map_labels = {
            "BPR / FPR": "bpr_fpr",
            "OPR / TIT": "opr_tit",
            "高度 / Mach": "altitude_mach",
        }
        selected_map_label = st.selectbox(
            tr("参数图类型", "Parametric map"),
            tuple(map_labels),
            key="tf_map_kind",
            format_func=option_label,
        )
        resolution = st.select_slider(
            tr("网格分辨率", "Grid resolution"),
            options=(21, 31, 41, 61),
            value=31,
            key="tf_map_resolution",
        )
        metric_labels = {
            "净推力": "net_thrust_kn",
            "比推力": "specific_thrust_n_per_kg_s",
            "TSFC": "tsfc_kg_per_kn_h",
        }
        selected_metric_label = st.selectbox(
            tr("参数图指标", "Map output quantity"),
            tuple(metric_labels),
            key="tf_map_metric",
            format_func=option_label,
        )
        selected_metric = metric_labels[selected_metric_label]
        map_kind = map_labels[selected_map_label]
        map_signature = _map_signature(
            inputs,
            mechanism_choice,
            map_kind,
            int(resolution),
        )
        if st.session_state.get("tf_map_signature") != map_signature:
            st.session_state.pop("tf_map_result", None)
            st.session_state.pop("tf_map_signature", None)
        scan_controls(
            inputs, mechanism_choice, map_kind, int(resolution), map_signature
        )
        if st.session_state.get("tf_map_signature") == map_signature:
            current_map_result = st.session_state.get("tf_map_result")
        if current_map_result is not None:
            st.plotly_chart(
                plotly_turbofan_map(
                    current_map_result,
                    metric=selected_metric,
                    language=language,
                ),
                width="stretch",
                config=PLOTLY_CONFIG,
            )
            st.dataframe(
                localized_table(map_table(current_map_result), language),
                hide_index=True,
            )
            st.json(dict(current_map_result.issue_counts))

    with tabs[5]:
        st.info(
            tr(
                "论文图使用 Matplotlib；PNG 导出固定为 600 dpi。",
                "Publication figures use Matplotlib; "
                "PNG export is fixed at 600 dpi.",
            )
        )
        paper_choices = {
            "站位温度与压力": (
                lambda: matplotlib_station_conditions(
                    result, language=language
                ),
                "turbofan_stations",
            ),
            "推力分解": (
                lambda: matplotlib_thrust_breakdown(result, language=language),
                "turbofan_thrust",
            ),
            "双转子功率平衡": (
                lambda: matplotlib_spool_balance(result, language=language),
                "turbofan_spools",
            ),
            "平衡燃烧组分": (
                lambda: matplotlib_equilibrium_species(
                    result.combustion, language=language
                ),
                "equilibrium_species",
            ),
        }
        if current_map_result is not None:
            paper_choices["参数研究"] = (
                lambda: matplotlib_turbofan_map(
                    current_map_result,
                    metric=selected_metric,
                    language=language,
                ),
                "turbofan_map",
            )

        selected_paper = st.selectbox(
            tr("论文图类型", "Publication figure"),
            tuple(paper_choices),
            key="tf_paper_choice",
            format_func=option_label,
        )
        paper_factory, stem = paper_choices[selected_paper]
        publication_signature = _publication_signature(
            inputs,
            mechanism_choice,
            stem,
            selected_metric,
            current_map_result,
        )
        prepare_requested = st.button(
            tr(
                "准备论文图与下载文件",
                "Prepare publication figure and downloads",
            ),
            type="primary",
            key="tf_prepare_publication",
        )
        try:
            prepared = _prepare_publication_workspace(
                requested=prepare_requested,
                signature=publication_signature,
                factory=paper_factory,
                stem=stem,
            )
        except Exception as exc:
            st.error(
                tr("论文图准备失败：", "Publication preparation failed: ")
                + f"{type(exc).__name__}: {exc}"
            )
            prepared = None
        if (
            prepared is not None
            and st.session_state.get("tf_publication_signature")
            == publication_signature
        ):
            st.image(prepared["png"], caption=option_label(selected_paper))
            st.download_button(
                tr("下载 PNG（600 dpi）", "Download PNG (600 dpi)"),
                data=prepared["png"],
                file_name=f"{stem}.png",
                mime="image/png",
                key="tf_download_png",
            )
            st.download_button(
                tr("下载 SVG", "Download SVG"),
                data=prepared["svg"],
                file_name=f"{stem}.svg",
                mime="image/svg+xml",
                key="tf_download_svg",
            )
            st.download_button(
                tr("下载 PDF", "Download PDF"),
                data=prepared["pdf"],
                file_name=f"{stem}.pdf",
                mime="application/pdf",
                key="tf_download_pdf",
            )

        assumptions = input_assumptions_payload(inputs, mechanism_choice)
        st.download_button(
            tr(
                "下载输入与假设 JSON", "Download inputs and assumptions (JSON)"
            ),
            data=json_bytes(assumptions),
            file_name="turbofan_inputs.json",
            mime="application/json",
            key="tf_download_inputs",
        )

        research_tables = {
            "turbofan_stations.csv": station_table(result),
            "turbofan_spools.csv": spool_table(result),
            "turbofan_nozzles.csv": nozzle_table(result),
            "turbofan_thrust.csv": thrust_table(result),
            "turbofan_metrics.csv": metrics_table(result, include_notes=True),
            "equilibrium_species.csv": equilibrium_species_table(
                result.combustion
            ),
        }
        if current_finite_rate_result is not None:
            research_tables["finite_rate_screening.csv"] = finite_rate_table(
                current_finite_rate_result
            )
        if current_map_result is not None:
            research_tables["turbofan_parameter_map.csv"] = map_table(
                current_map_result
            )
        for index, (filename, frame) in enumerate(research_tables.items()):
            st.download_button(
                tr(f"下载 {filename}", f"Download {filename}"),
                data=csv_bytes(frame),
                file_name=filename,
                mime="text/csv",
                key=f"tf_download_csv_{index}",
            )
        case_export_panel(inputs, mechanism_choice, research_tables, prepared)

    with tabs[6]:
        verification_panel()
        comparison_panel(_cached_turbofan)


__all__ = ["render_turbofan_dashboard"]
