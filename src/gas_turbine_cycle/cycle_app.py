"""Variable-property Brayton-cycle workspace for the unified app."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
import streamlit as st

from gas_turbine_cycle.analysis import performance_map, pressure_ratio_sweep
from gas_turbine_cycle.cycle import CycleResult, solve_cycle
from gas_turbine_cycle.exports import csv_bytes, figure_bytes
from gas_turbine_cycle.figures import (
    matplotlib_energy_balance,
    matplotlib_heatmaps,
    matplotlib_sweep,
    matplotlib_ts_diagram,
    plotly_energy_sankeys,
    plotly_heatmaps,
    plotly_sweep,
    plotly_ts_diagram,
)
from gas_turbine_cycle.i18n import get_language, tr
from gas_turbine_cycle.models import CycleInputs
from gas_turbine_cycle.paths import process_paths


@st.cache_data(show_spinner=False, max_entries=12)
def _cached_sweep(inputs: CycleInputs):
    return pressure_ratio_sweep(inputs)


@st.cache_data(show_spinner=False, max_entries=12)
def _cached_map(inputs: CycleInputs):
    return performance_map(inputs)


def _state_table(
    actual: CycleResult, ideal: CycleResult, *, language: str = "zh"
) -> pd.DataFrame:
    """Localize the displayed table; the default preserves CSV column names."""
    rows: list[dict[str, float | str]] = []
    for mode_name, result in (
        (tr("实际", "Actual", language=language), actual),
        (tr("理想", "Ideal", language=language), ideal),
    ):
        for label, state in result.states.items():
            rows.append(
                {
                    tr("模型", "Model", language=language): mode_name,
                    tr("状态点", "State", language=language): label,
                    tr("温度 / K", "Temperature / K", language=language): (
                        state.temperature_k
                    ),
                    tr("压力 / kPa", "Pressure / kPa", language=language): (
                        state.pressure_pa / 1000.0
                    ),
                    tr(
                        "焓 / (kJ·kg⁻¹)",
                        "Enthalpy / (kJ·kg⁻¹)",
                        language=language,
                    ): state.enthalpy_j_per_kg / 1000.0,
                    tr(
                        "熵 / (kJ·kg⁻¹·K⁻¹)",
                        "Entropy / (kJ·kg⁻¹·K⁻¹)",
                        language=language,
                    ): state.entropy_j_per_kg_k / 1000.0,
                    "cp / (kJ·kg⁻¹·K⁻¹)": state.cp_j_per_kg_k / 1000.0,
                    "γ": state.gamma,
                }
            )
    return pd.DataFrame(rows)


def _sweep_table(data) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pressure_ratio": data.pressure_ratios,
            "actual_efficiency": data.thermal_efficiency,
            "actual_net_work_kJ_per_kg": data.net_work_kj_per_kg,
            "ideal_efficiency": data.ideal_thermal_efficiency,
            "ideal_net_work_kJ_per_kg": data.ideal_net_work_kj_per_kg,
            "valid": data.valid_mask,
        }
    )


def _map_table(data) -> pd.DataFrame:
    ratios, temperatures = np.meshgrid(
        data.pressure_ratios,
        data.turbine_inlet_temperatures_k,
    )
    return pd.DataFrame(
        {
            "pressure_ratio": ratios.ravel(),
            "turbine_inlet_temperature_K": temperatures.ravel(),
            "thermal_efficiency": data.thermal_efficiency.ravel(),
            "net_work_kJ_per_kg": data.net_work_kj_per_kg.ravel(),
            "valid": data.valid_mask.ravel(),
        }
    )


def _issue_text(result: CycleResult) -> str:
    translations = {
        "PROPERTY_LOOKUP": tr(
            "CoolProp 物性查询失败", "CoolProp property lookup failed"
        ),
        "INLET_TEMPERATURE_RANGE": tr(
            "进口温度超出 250–330 K",
            "Inlet stagnation temperature is outside 250–330 K",
        ),
        "INLET_PRESSURE_RANGE": tr(
            "进口压力超出 50–150 kPa",
            "Inlet stagnation pressure is outside 50–150 kPa",
        ),
        "PRESSURE_RATIO_RANGE": tr(
            "压比超出 2–60", "Compressor pressure ratio is outside 2–60"
        ),
        "TURBINE_INLET_TEMPERATURE_RANGE": tr(
            "涡轮进口温度超出 1000–1800 K",
            "Turbine entry temperature is outside 1000–1800 K",
        ),
        "COMPRESSOR_EFFICIENCY_RANGE": tr(
            "压气机效率超出 0.70–1.00",
            "Compressor isentropic efficiency is outside 0.70–1.00",
        ),
        "TURBINE_EFFICIENCY_RANGE": tr(
            "涡轮效率超出 0.70–1.00",
            "Turbine isentropic efficiency is outside 0.70–1.00",
        ),
        "NO_HEAT_ADDITION": tr(
            "燃烧室无有效加热", "No positive heat addition"
        ),
        "NON_POSITIVE_FLOW": tr(
            "循环净功或热流非正",
            "Cycle net work or heat transfer is non-positive",
        ),
        "EFFICIENCY_DOMAIN": tr(
            "热效率不在物理范围内",
            "Cycle efficiency is outside its physical range",
        ),
        "ENERGY_RESIDUAL": tr(
            "一阶能量守恒残差过大", "First-law energy residual is too large"
        ),
        "NEGATIVE_ENTROPY_GENERATION": tr(
            "部件出现负熵产", "Negative component entropy generation"
        ),
    }
    return tr("；", "; ").join(
        translations.get(issue, issue) for issue in result.issues
    )


def render_cycle_dashboard() -> None:
    """Render the existing air-cycle analysis without changing its solver."""
    language = get_language()
    with st.sidebar:
        st.header(tr("工况参数", "Operating conditions"))
        with st.form("cycle_inputs", border=False):
            inlet_temperature_k = st.number_input(
                tr("进口总温 T₁ / K", "Inlet stagnation temperature T₁ / K"),
                250.0,
                330.0,
                288.15,
                0.5,
                key="cycle_inlet_temperature_k",
            )
            inlet_pressure_kpa = st.number_input(
                tr("进口总压 P₁ / kPa", "Inlet stagnation pressure P₁ / kPa"),
                50.0,
                150.0,
                101.325,
                0.5,
                key="cycle_inlet_pressure_kpa",
            )
            pressure_ratio = st.slider(
                tr("压比 πc", "Compressor pressure ratio πc"),
                2.0,
                60.0,
                10.0,
                0.5,
                key="cycle_pressure_ratio",
            )
            turbine_inlet_temperature_k = st.slider(
                tr("涡轮进口温度 T₃ / K", "Turbine entry temperature T₃ / K"),
                1000,
                1800,
                1400,
                10,
                key="cycle_turbine_inlet_temperature_k",
            )
            compressor_efficiency = st.slider(
                tr("压气机等熵效率 ηc", "Compressor isentropic efficiency ηc"),
                0.70,
                1.00,
                0.85,
                0.01,
                key="cycle_compressor_efficiency",
            )
            turbine_efficiency = st.slider(
                tr("涡轮等熵效率 ηt", "Turbine isentropic efficiency ηt"),
                0.70,
                1.00,
                0.90,
                0.01,
                key="cycle_turbine_efficiency",
            )
            st.form_submit_button(
                tr("更新全部分析", "Update analysis"),
                width="stretch",
                type="primary",
            )

        st.markdown(
            '<div class="model-badge"><b>'
            + tr("物性模型", "Property model")
            + "</b><br>CoolProp HEOS::Air · "
            + tr("变 cp / 变 γ", "Variable cp / γ")
            + "<br>"
            + tr("安装后完全离线运行", "Fully offline after installation")
            + "</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            tr(
                "研究范围：核心机简化 Brayton 循环；"
                "不含风扇、喷管、推力与复杂燃烧化学。",
                "Scope: simplified core Brayton cycle; no fan, nozzle, thrust "
                "or detailed combustion chemistry.",
            )
        )

    inputs = CycleInputs(
        inlet_temperature_k=float(inlet_temperature_k),
        inlet_pressure_pa=float(inlet_pressure_kpa) * 1000.0,
        pressure_ratio=float(pressure_ratio),
        turbine_inlet_temperature_k=float(turbine_inlet_temperature_k),
        compressor_efficiency=float(compressor_efficiency),
        turbine_efficiency=float(turbine_efficiency),
    )

    st.title(
        tr("变比热航空燃气轮机循环", "Variable-property gas-turbine cycle")
    )
    st.caption(
        tr(
            "CoolProp 真实空气物性 · Plotly 交互分析 · "
            "Matplotlib 论文图 · 压比范围 2–60",
            "CoolProp air properties · Interactive analysis · "
            "Publication figures "
            "· Compressor pressure ratio 2–60",
        )
    )

    actual = solve_cycle(inputs)
    ideal = solve_cycle(inputs, ideal=True)
    if not actual.valid or not ideal.valid:
        st.error(
            tr("当前工况无有效循环：", "No valid cycle at these conditions: ")
            + _issue_text(actual if not actual.valid else ideal)
        )
        st.stop()

    actual_paths = process_paths(actual, points=60)
    ideal_paths = process_paths(ideal, points=60)
    with st.spinner(
        tr(
            "正在计算压比扫描与 61×61 性能地图…",
            "Calculating the pressure-ratio sweep and 61×61 performance maps…",
        )
    ):
        sweep = _cached_sweep(inputs)
        map_data = _cached_map(inputs)

    metric_columns = st.columns(5)
    metric_columns[0].metric(
        tr("实际热效率", "Actual cycle efficiency"),
        f"{actual.thermal_efficiency:.2%}",
        tr("理想 ", "Ideal ") + f"{ideal.thermal_efficiency:.2%}",
        delta_color="off",
    )
    metric_columns[1].metric(
        tr("比净功", "Net specific work"),
        f"{actual.net_work_j_per_kg / 1000:.1f} kJ/kg",
        tr("理想 ", "Ideal ") + f"{ideal.net_work_j_per_kg / 1000:.1f}",
        delta_color="off",
    )
    metric_columns[2].metric(
        tr("压气机耗功", "Compressor specific work"),
        f"{actual.compressor_work_j_per_kg / 1000:.1f} kJ/kg",
    )
    metric_columns[3].metric(
        tr("涡轮输出功", "Turbine specific work"),
        f"{actual.turbine_work_j_per_kg / 1000:.1f} kJ/kg",
    )
    metric_columns[4].metric(
        tr("回功比", "Back-work ratio"), f"{actual.back_work_ratio:.3f}"
    )

    tabs = st.tabs(
        [
            tr("循环总览", "Cycle overview"),
            tr("压比扫描", "Pressure-ratio sweep"),
            tr("性能地图", "Performance maps"),
            tr("能量分析", "Energy analysis"),
            tr("论文图导出", "Publication export"),
        ]
    )
    plotly_config = {
        "displaylogo": False,
        "scrollZoom": True,
        "toImageButtonOptions": {"format": "png", "scale": 2},
    }

    with tabs[0]:
        st.plotly_chart(
            plotly_ts_diagram(actual_paths, ideal_paths, language=language),
            width="stretch",
            config=plotly_config,
        )
        st.caption(
            tr(
                "实际压缩与膨胀的 T–s 连线是端点一致的过程示意，"
                "不能用图中围成的面积读取实际净功。",
                "The actual compression and expansion paths on the T–s "
                "diagram are schematic, with consistent endpoints. "
                "Their enclosed area "
                "does not give the actual net work.",
            )
        )
        st.subheader(tr("状态点物性", "State properties"))
        state_data = _state_table(actual, ideal, language=language)
        st.dataframe(
            state_data.style.format(
                {
                    tr("温度 / K", "Temperature / K"): "{:.2f}",
                    tr("压力 / kPa", "Pressure / kPa"): "{:.3f}",
                    tr("焓 / (kJ·kg⁻¹)", "Enthalpy / (kJ·kg⁻¹)"): "{:.3f}",
                    tr(
                        "熵 / (kJ·kg⁻¹·K⁻¹)", "Entropy / (kJ·kg⁻¹·K⁻¹)"
                    ): "{:.5f}",
                    "cp / (kJ·kg⁻¹·K⁻¹)": "{:.4f}",
                    "γ": "{:.4f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            tr("一阶能量守恒残差：", "First-law energy residual: ")
            + f"{actual.energy_residual_j_per_kg:.3e} J/kg"
            + tr("；归一化残差：", "; normalised residual: ")
            + f"{actual.normalized_energy_residual:.3e}"
        )
        st.caption(
            tr(
                "此残差仅检验循环能量账目的代数闭合，不等同于对真实发动机性能的独立验证。",
                "This residual checks algebraic closure of the cycle energy "
                "balance only; it is not independent validation of "
                "real-engine performance.",
            )
        )

    with tabs[1]:
        st.plotly_chart(
            plotly_sweep(
                sweep,
                selected_pressure_ratio=inputs.pressure_ratio,
                language=language,
            ),
            width="stretch",
            config=plotly_config,
        )
        valid_work = np.where(
            sweep.valid_mask, sweep.net_work_kj_per_kg, np.nan
        )
        optimum_index = int(np.nanargmax(valid_work))
        st.info(
            tr(
                "本工况扫描的最大比净功出现在 πc ≈",
                "Maximum net specific work in this sweep occurs at πc ≈",
            )
            + f" {sweep.pressure_ratios[optimum_index]:.1f}, wnet ≈"
            + f" {valid_work[optimum_index]:.1f} kJ/kg."
        )

    with tabs[2]:
        st.plotly_chart(
            plotly_heatmaps(
                map_data,
                selected_point=(
                    inputs.pressure_ratio,
                    inputs.turbine_inlet_temperature_k,
                ),
                language=language,
            ),
            width="stretch",
            config=plotly_config,
        )
        st.caption(
            tr(
                "白色/空缺区域表示该组合不能形成满足验证条件的正净功循环。",
                "Blank regions do not yield a positive-net-work cycle that "
                "satisfies the model checks.",
            )
        )

    with tabs[3]:
        energy_figure = plotly_energy_sankeys(actual, language=language)
        if isinstance(energy_figure, (list, tuple)):
            for item in energy_figure:
                st.plotly_chart(item, width="stretch", config=plotly_config)
        else:
            st.plotly_chart(
                energy_figure, width="stretch", config=plotly_config
            )
        entropy_columns = st.columns(2)
        entropy_columns[0].metric(
            tr("压气机熵产", "Compressor entropy generation"),
            f"{actual.compressor_entropy_generation_j_per_kg_k:.3f} J/(kg·K)",
        )
        entropy_columns[1].metric(
            tr("涡轮熵产", "Turbine entropy generation"),
            f"{actual.turbine_entropy_generation_j_per_kg_k:.3f} J/(kg·K)",
        )

    with tabs[4]:
        # Keep option values stable when only their displayed language changes.
        choices = {
            "T–s 循环图": tr("T–s 循环图", "T–s cycle diagram"),
            "压比扫描": tr("压比扫描", "Pressure-ratio sweep"),
            "性能热图": tr("性能热图", "Performance maps"),
            "能量平衡": tr("能量平衡", "Energy balance"),
        }
        selected_figure = st.selectbox(
            tr("论文图类型", "Publication figure"),
            tuple(choices),
            format_func=choices.__getitem__,
            key="cycle_paper_figure",
        )
        if selected_figure == "T–s 循环图":
            paper_figure = matplotlib_ts_diagram(
                actual_paths, ideal_paths, language=language
            )
            stem = "brayton_ts"
        elif selected_figure == "压比扫描":
            paper_figure = matplotlib_sweep(sweep, language=language)
            stem = "pressure_ratio_sweep"
        elif selected_figure == "性能热图":
            paper_figure = matplotlib_heatmaps(map_data, language=language)
            stem = "performance_maps"
        else:
            paper_figure = matplotlib_energy_balance(actual, language=language)
            stem = "energy_balance"

        st.pyplot(paper_figure, width="stretch")
        st.caption(
            tr(
                "Matplotlib 论文版采用统一字体、线宽、配色和 SI 单位；"
                "PNG 固定 600 dpi。",
                "Publication figures use consistent typography, line weights, "
                "colours and SI units; PNG exports are fixed at 600 dpi.",
            )
        )
        download_columns = st.columns(3)
        for column, fmt, label in zip(
            download_columns,
            ("png", "svg", "pdf"),
            (
                tr("下载 PNG（600 dpi）", "Download PNG (600 dpi)"),
                tr("下载 SVG", "Download SVG"),
                tr("下载 PDF", "Download PDF"),
            ),
            strict=True,
        ):
            column.download_button(
                label,
                data=figure_bytes(paper_figure, fmt, dpi=600),
                file_name=f"{stem}.{fmt}",
                mime={
                    "png": "image/png",
                    "svg": "image/svg+xml",
                    "pdf": "application/pdf",
                }[fmt],
                key=f"cycle_download_{fmt}",
                width="stretch",
            )

        st.divider()
        st.subheader(tr("科研数据 CSV", "Research data (CSV)"))
        st.caption(
            tr(
                "CSV 保留原有字段命名，不随界面语言改变。",
                "CSV field names remain unchanged when the interface language "
                "changes.",
            )
        )
        csv_columns = st.columns(3)
        csv_columns[0].download_button(
            tr("状态点数据", "State data"),
            data=csv_bytes(_state_table(actual, ideal)),
            file_name="cycle_states.csv",
            mime="text/csv",
            key="cycle_states_csv",
            width="stretch",
        )
        csv_columns[1].download_button(
            tr("压比扫描数据", "Pressure-ratio sweep data"),
            data=csv_bytes(_sweep_table(sweep)),
            file_name="pressure_ratio_sweep.csv",
            mime="text/csv",
            key="cycle_sweep_csv",
            width="stretch",
        )
        csv_columns[2].download_button(
            tr("61×61 地图数据", "61×61 map data"),
            data=csv_bytes(_map_table(map_data)),
            file_name="performance_map_61x61.csv",
            mime="text/csv",
            key="cycle_map_csv",
            width="stretch",
        )

    with st.expander(
        tr(
            "当前输入（SI）与可复现信息",
            "Current inputs (SI) and reproducibility",
        )
    ):
        st.json(asdict(inputs))
        st.code(
            "fluid = HEOS::Air\n"
            "property_model = CoolProp variable cp and gamma\n"
            "pressure_ratio_domain = [2, 60]\n"
            "heatmap_resolution = 61 x 61",
            language="text",
        )
