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
from gas_turbine_cycle.models import CycleInputs
from gas_turbine_cycle.paths import process_paths


@st.cache_data(show_spinner=False, max_entries=12)
def _cached_sweep(inputs: CycleInputs):
    return pressure_ratio_sweep(inputs)


@st.cache_data(show_spinner=False, max_entries=12)
def _cached_map(inputs: CycleInputs):
    return performance_map(inputs)


def _state_table(actual: CycleResult, ideal: CycleResult) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for mode_name, result in (
        ("\u5b9e\u9645", actual),
        ("\u7406\u60f3", ideal),
    ):
        for label, state in result.states.items():
            rows.append(
                {
                    "\u6a21\u578b": mode_name,
                    "\u72b6\u6001\u70b9": label,
                    "\u6e29\u5ea6 / K": state.temperature_k,
                    "\u538b\u529b / kPa": state.pressure_pa / 1000.0,
                    "\u7113 / (kJ\u00b7kg\u207b\u00b9)": (
                        state.enthalpy_j_per_kg / 1000.0
                    ),
                    "\u71b5 / (kJ\u00b7kg\u207b\u00b9\u00b7K\u207b\u00b9)": (
                        state.entropy_j_per_kg_k / 1000.0
                    ),
                    "cp / (kJ\u00b7kg\u207b\u00b9\u00b7K\u207b\u00b9)": (
                        state.cp_j_per_kg_k / 1000.0
                    ),
                    "\u03b3": state.gamma,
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
        "PROPERTY_LOOKUP": "CoolProp \u7269\u6027\u67e5\u8be2\u5931\u8d25",
        "INLET_TEMPERATURE_RANGE": (
            "\u8fdb\u53e3\u6e29\u5ea6\u8d85\u51fa 250\u2013330 K"
        ),
        "INLET_PRESSURE_RANGE": (
            "\u8fdb\u53e3\u538b\u529b\u8d85\u51fa 50\u2013150 kPa"
        ),
        "PRESSURE_RATIO_RANGE": "\u538b\u6bd4\u8d85\u51fa 2\u201360",
        "TURBINE_INLET_TEMPERATURE_RANGE": (
            "\u6da1\u8f6e\u8fdb\u53e3\u6e29\u5ea6\u8d85\u51fa 1000\u20131800 K"
        ),
        "COMPRESSOR_EFFICIENCY_RANGE": (
            "\u538b\u6c14\u673a\u6548\u7387\u8d85\u51fa 0.70\u20131.00"
        ),
        "TURBINE_EFFICIENCY_RANGE": (
            "\u6da1\u8f6e\u6548\u7387\u8d85\u51fa 0.70\u20131.00"
        ),
        "NO_HEAT_ADDITION": "\u71c3\u70e7\u5ba4\u65e0\u6709\u6548\u52a0\u70ed",
        "NON_POSITIVE_FLOW": (
            "\u5faa\u73af\u51c0\u529f\u6216\u70ed\u6d41\u975e\u6b63"
        ),
        "EFFICIENCY_DOMAIN": (
            "\u70ed\u6548\u7387\u4e0d\u5728\u7269\u7406\u8303\u56f4\u5185"
        ),
        "ENERGY_RESIDUAL": (
            "\u4e00\u9636\u80fd\u91cf\u5b88\u6052\u6b8b\u5dee\u8fc7\u5927"
        ),
        "NEGATIVE_ENTROPY_GENERATION": (
            "\u90e8\u4ef6\u51fa\u73b0\u8d1f\u71b5\u4ea7"
        ),
    }
    return "\uff1b".join(
        translations.get(issue, issue) for issue in result.issues
    )


def render_cycle_dashboard() -> None:
    """Render the existing air-cycle analysis without changing its solver."""
    st.markdown(
        """
        <style>
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, #ffffff 0%, #f3f7fa 100%);
            border: 1px solid #d8e2ea;
            border-radius: 10px;
            padding: 0.8rem 1rem;
        }
        [data-testid="stMetricLabel"] { color: #415466; }
        [data-testid="stMetricValue"] {
            color: #12344d;
            font-size: 1.4rem;
        }
        [data-testid="stMetricValue"] > div {
            white-space: normal;
            overflow: visible;
            text-overflow: clip;
            overflow-wrap: anywhere;
        }
        .model-badge {
            border-left: 4px solid #0072b2;
            background: #edf5fa;
            padding: 0.75rem 0.9rem;
            margin: 0.35rem 0 1rem 0;
            color: #223647;
        }
        .small-note { color: #607483; font-size: 0.88rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("\u5de5\u51b5\u53c2\u6570")
        with st.form("cycle_inputs", border=False):
            inlet_temperature_k = st.number_input(
                "\u8fdb\u53e3\u603b\u6e29 T\u2081 / K",
                250.0,
                330.0,
                288.15,
                0.5,
            )
            inlet_pressure_kpa = st.number_input(
                "\u8fdb\u53e3\u603b\u538b P\u2081 / kPa",
                50.0,
                150.0,
                101.325,
                0.5,
            )
            pressure_ratio = st.slider(
                "\u538b\u6bd4 \u03c0c", 2.0, 60.0, 10.0, 0.5
            )
            turbine_inlet_temperature_k = st.slider(
                "\u6da1\u8f6e\u8fdb\u53e3\u6e29\u5ea6 T\u2083 / K",
                1000,
                1800,
                1400,
                10,
            )
            compressor_efficiency = st.slider(
                "\u538b\u6c14\u673a\u7b49\u71b5\u6548\u7387 \u03b7c",
                0.70,
                1.00,
                0.85,
                0.01,
            )
            turbine_efficiency = st.slider(
                "\u6da1\u8f6e\u7b49\u71b5\u6548\u7387 \u03b7t",
                0.70,
                1.00,
                0.90,
                0.01,
            )
            st.form_submit_button(
                "\u66f4\u65b0\u5168\u90e8\u5206\u6790",
                width="stretch",
                type="primary",
            )

        st.markdown(
            '<div class="model-badge"><b>\u7269\u6027\u6a21\u578b</b><br>'
            "CoolProp HEOS::Air \u00b7 \u53d8 cp / \u53d8 \u03b3<br>"
            "\u5b89\u88c5\u540e\u5b8c\u5168\u79bb\u7ebf\u8fd0\u884c</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            "\u7814\u7a76\u8303\u56f4\uff1a\u6838\u5fc3\u673a\u7b80\u5316"
            " Brayton"
            " \u5faa\u73af\uff1b\u4e0d\u542b\u98ce\u6247\u3001"
            "\u55b7\u7ba1\u3001\u63a8\u529b\u4e0e\u590d\u6742"
            "\u71c3\u70e7\u5316\u5b66\u3002"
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
        "\u53d8\u6bd4\u70ed\u822a\u7a7a\u71c3\u6c14\u8f6e\u673a\u5faa\u73af"
    )
    st.caption(
        "CoolProp \u771f\u5b9e\u7a7a\u6c14\u7269\u6027 \u00b7 Plotly"
        " \u4ea4\u4e92\u5206\u6790 \u00b7 Matplotlib \u8bba\u6587\u56fe \u00b7"
        " \u538b\u6bd4\u8303\u56f4 2\u201360"
    )

    actual = solve_cycle(inputs)
    ideal = solve_cycle(inputs, ideal=True)
    if not actual.valid or not ideal.valid:
        st.error(
            "\u5f53\u524d\u5de5\u51b5\u65e0\u6709\u6548\u5faa\u73af\uff1a"
            + _issue_text(actual if not actual.valid else ideal)
        )
        st.stop()

    actual_paths = process_paths(actual, points=60)
    ideal_paths = process_paths(ideal, points=60)
    with st.spinner(
        "\u6b63\u5728\u8ba1\u7b97\u538b\u6bd4\u626b\u63cf\u4e0e 61\u00d761"
        " \u6027\u80fd\u5730\u56fe\u2026"
    ):
        sweep = _cached_sweep(inputs)
        map_data = _cached_map(inputs)

    metric_columns = st.columns(5)
    metric_columns[0].metric(
        "\u5b9e\u9645\u70ed\u6548\u7387",
        f"{actual.thermal_efficiency:.2%}",
        f"\u7406\u60f3 {ideal.thermal_efficiency:.2%}",
    )
    metric_columns[1].metric(
        "\u6bd4\u51c0\u529f",
        f"{actual.net_work_j_per_kg / 1000:.1f} kJ/kg",
        f"\u7406\u60f3 {ideal.net_work_j_per_kg / 1000:.1f}",
    )
    metric_columns[2].metric(
        "\u538b\u6c14\u673a\u8017\u529f",
        f"{actual.compressor_work_j_per_kg / 1000:.1f} kJ/kg",
    )
    metric_columns[3].metric(
        "\u6da1\u8f6e\u8f93\u51fa\u529f",
        f"{actual.turbine_work_j_per_kg / 1000:.1f} kJ/kg",
    )
    metric_columns[4].metric(
        "\u56de\u529f\u6bd4", f"{actual.back_work_ratio:.3f}"
    )

    tabs = st.tabs(
        [
            "\u5faa\u73af\u603b\u89c8",
            "\u538b\u6bd4\u626b\u63cf",
            "\u6027\u80fd\u5730\u56fe",
            "\u80fd\u91cf\u5206\u6790",
            "\u8bba\u6587\u56fe\u5bfc\u51fa",
        ]
    )
    plotly_config = {
        "displaylogo": False,
        "scrollZoom": True,
        "toImageButtonOptions": {"format": "png", "scale": 2},
    }

    with tabs[0]:
        st.plotly_chart(
            plotly_ts_diagram(actual_paths, ideal_paths),
            width="stretch",
            config=plotly_config,
        )
        st.caption(
            "实际压缩与膨胀的 T–s 连线是端点一致的过程示意，"
            "不能用图中围成的面积读取实际净功。"
        )
        st.subheader("\u72b6\u6001\u70b9\u7269\u6027")
        state_data = _state_table(actual, ideal)
        st.dataframe(
            state_data.style.format(
                {
                    "\u6e29\u5ea6 / K": "{:.2f}",
                    "\u538b\u529b / kPa": "{:.3f}",
                    "\u7113 / (kJ\u00b7kg\u207b\u00b9)": "{:.3f}",
                    "\u71b5 / (kJ\u00b7kg\u207b\u00b9\u00b7K\u207b\u00b9)": (
                        "{:.5f}"
                    ),
                    "cp / (kJ\u00b7kg\u207b\u00b9\u00b7K\u207b\u00b9)": (
                        "{:.4f}"
                    ),
                    "\u03b3": "{:.4f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"\u4e00\u9636\u80fd\u91cf\u5b88\u6052\u6b8b\u5dee\uff1a{actual.energy_residual_j_per_kg:.3e}"
            " J/kg\uff1b"
            f"\u5f52\u4e00\u5316\u6b8b\u5dee\uff1a{actual.normalized_energy_residual:.3e}"
        )
        st.caption(
            "此残差仅检验循环能量账目的代数闭合，不等同于对真实发动机性能的独立验证。"
        )

    with tabs[1]:
        st.plotly_chart(
            plotly_sweep(sweep, selected_pressure_ratio=inputs.pressure_ratio),
            width="stretch",
            config=plotly_config,
        )
        valid_work = np.where(
            sweep.valid_mask, sweep.net_work_kj_per_kg, np.nan
        )
        optimum_index = int(np.nanargmax(valid_work))
        st.info(
            "\u672c\u5de5\u51b5\u626b\u63cf\u7684\u6700\u5927\u6bd4\u51c0\u529f\u51fa\u73b0\u5728"
            " \u03c0c \u2248"
            f" {sweep.pressure_ratios[optimum_index]:.1f}\uff0cwnet \u2248"
            f" {valid_work[optimum_index]:.1f} kJ/kg\u3002"
        )

    with tabs[2]:
        st.plotly_chart(
            plotly_heatmaps(
                map_data,
                selected_point=(
                    inputs.pressure_ratio,
                    inputs.turbine_inlet_temperature_k,
                ),
            ),
            width="stretch",
            config=plotly_config,
        )
        st.caption(
            "\u767d\u8272/\u7a7a\u7f3a\u533a\u57df\u8868\u793a\u8be5\u7ec4\u5408\u4e0d\u80fd\u5f62\u6210\u6ee1\u8db3\u9a8c\u8bc1\u6761\u4ef6\u7684\u6b63\u51c0\u529f\u5faa\u73af\u3002"
        )

    with tabs[3]:
        energy_figure = plotly_energy_sankeys(actual)
        if isinstance(energy_figure, (list, tuple)):
            for item in energy_figure:
                st.plotly_chart(item, width="stretch", config=plotly_config)
        else:
            st.plotly_chart(
                energy_figure, width="stretch", config=plotly_config
            )
        entropy_columns = st.columns(2)
        entropy_columns[0].metric(
            "\u538b\u6c14\u673a\u71b5\u4ea7",
            f"{actual.compressor_entropy_generation_j_per_kg_k:.3f}"
            " J/(kg\u00b7K)",
        )
        entropy_columns[1].metric(
            "\u6da1\u8f6e\u71b5\u4ea7",
            f"{actual.turbine_entropy_generation_j_per_kg_k:.3f}"
            " J/(kg\u00b7K)",
        )

    with tabs[4]:
        choices = (
            "T\u2013s \u5faa\u73af\u56fe",
            "\u538b\u6bd4\u626b\u63cf",
            "\u6027\u80fd\u70ed\u56fe",
            "\u80fd\u91cf\u5e73\u8861",
        )
        selected_figure = st.selectbox(
            "\u8bba\u6587\u56fe\u7c7b\u578b", choices
        )
        if selected_figure == choices[0]:
            paper_figure = matplotlib_ts_diagram(actual_paths, ideal_paths)
            stem = "brayton_ts"
        elif selected_figure == choices[1]:
            paper_figure = matplotlib_sweep(sweep)
            stem = "pressure_ratio_sweep"
        elif selected_figure == choices[2]:
            paper_figure = matplotlib_heatmaps(map_data)
            stem = "performance_maps"
        else:
            paper_figure = matplotlib_energy_balance(actual)
            stem = "energy_balance"

        st.pyplot(paper_figure, width="stretch")
        st.caption(
            "Matplotlib"
            " \u8bba\u6587\u7248\u91c7\u7528\u7edf\u4e00\u5b57\u4f53"
            "\u3001\u7ebf\u5bbd\u3001\u914d\u8272\u548c"
            " SI \u5355\u4f4d\uff1bPNG \u56fa\u5b9a 600 dpi\u3002"
        )
        download_columns = st.columns(3)
        for column, fmt, label in zip(
            download_columns,
            ("png", "svg", "pdf"),
            (
                "\u4e0b\u8f7d PNG\uff08600 dpi\uff09",
                "\u4e0b\u8f7d SVG",
                "\u4e0b\u8f7d PDF",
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
                width="stretch",
            )

        st.divider()
        st.subheader("\u79d1\u7814\u6570\u636e CSV")
        csv_columns = st.columns(3)
        csv_columns[0].download_button(
            "\u72b6\u6001\u70b9\u6570\u636e",
            data=csv_bytes(_state_table(actual, ideal)),
            file_name="cycle_states.csv",
            mime="text/csv",
            width="stretch",
        )
        csv_columns[1].download_button(
            "\u538b\u6bd4\u626b\u63cf\u6570\u636e",
            data=csv_bytes(_sweep_table(sweep)),
            file_name="pressure_ratio_sweep.csv",
            mime="text/csv",
            width="stretch",
        )
        csv_columns[2].download_button(
            "61\u00d761 \u5730\u56fe\u6570\u636e",
            data=csv_bytes(_map_table(map_data)),
            file_name="performance_map_61x61.csv",
            mime="text/csv",
            width="stretch",
        )

    with st.expander(
        "\u5f53\u524d\u8f93\u5165\uff08SI\uff09\u4e0e\u53ef\u590d\u73b0\u4fe1\u606f"
    ):
        st.json(asdict(inputs))
        st.code(
            "fluid = HEOS::Air\n"
            "property_model = CoolProp variable cp and gamma\n"
            "pressure_ratio_domain = [2, 60]\n"
            "heatmap_resolution = 61 x 61",
            language="text",
        )
