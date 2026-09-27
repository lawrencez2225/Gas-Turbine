"""Offline, textbook-guided learning interface; computation lives in aet.py."""

import json
from dataclasses import asdict, replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from .aet import (
    PerfectAir,
    TurbojetInputs,
    nondimensional_flow,
    solve_nozzle,
    solve_turbojet,
    total_from_static,
)
from .aet_figures import interactive_lines, paper_lines
from .aet_turbofan import TurbofanInputs, solve_turbofan
from .cycle import solve_cycle
from .exports import csv_bytes, figure_bytes
from .figures import matplotlib_ts_diagram, plotly_ts_diagram
from .i18n import get_language, tr
from .models import CycleInputs
from .paths import process_paths
from .plot_style import apply_paper_fonts
from .thermodynamics import AirProperties

SOURCE = "AET-Notes_2025-2026.pdf"
CHAPTERS = [
    "01 循环分析",
    "02 总温、总压与马赫数",
    "03 喷管与堵塞",
    "04 基础涡喷推进",
    "05 基础涡扇推进",
    "06 教材对照与校核",
]
CHAPTERS_EN = [
    "01 Cycle analysis",
    "02 Stagnation properties and Mach number",
    "03 Propelling nozzles and choking",
    "04 Basic turbojet propulsion",
    "05 Basic turbofan propulsion",
    "06 Notes and verification",
]


def _nozzle_labels():
    """Translate the two fixed choices without changing their stored values."""
    return {
        "理想完全膨胀（面积随设计点匹配）": tr(
            "理想完全膨胀（面积随设计点匹配）",
            ("Ideal fully expanded (area resized at each design point)"),
        ),
        "收敛喷管（可堵塞）": tr(
            "收敛喷管（可堵塞）", "Converging nozzle (choking permitted)"
        ),
    }


def _calculation_error(error):
    """Translate known solver diagnostics for display, not for export."""
    message = str(error)
    if get_language() == "zh":
        return message
    replacements = {
        "喷管总压不高于环境压力，不能按本模型产生正向排气。": (
            "Nozzle stagnation pressure does not exceed ambient "
            "pressure; this model cannot produce forward exhaust flow."
        ),
        "压比必须在 2–60 范围内。": "Pressure ratio must be between 2 and 60.",
        "总压比必须在 2–60 范围内。": (
            "Overall pressure ratio must be between 2 and 60."
        ),
        "本教学模型的涵道比范围为 0–20。": (
            "This model supports bypass ratios from 0 to 20."
        ),
        "内、外涵风扇压比必须不小于 1。": (
            "Core and bypass fan pressure ratios must be at least 1."
        ),
        "内涵风扇压比不能大于总压比：高压压气机压比必须不小于 1。": (
            "Core fan pressure ratio cannot exceed overall pressure "
            "ratio: HP compressor pressure ratio must be at least 1."
        ),
        ("T04 不高于压气机出口 T03：没有正加热量，请降低压比或提高 T04。"): (
            "T04 does not exceed compressor exit T03: heat addition "
            "is not positive. Reduce pressure ratio or increase T04."
        ),
        "T04 不高于高压压气机出口 T03：没有正加热量。": (
            "T04 does not exceed HP compressor exit T03: heat "
            "addition is not positive."
        ),
        "给定燃料热值不足以达到目标 T04。": (
            "The specified fuel calorific value is insufficient to reach T04."
        ),
        "涡轮所需等熵焓降过大，无法满足压气机轴功需求。": (
            "The required isentropic turbine enthalpy drop is too "
            "large to supply compressor shaft power."
        ),
        "高压涡轮所需等熵焓降过大，无法满足轴功需求。": (
            "The required HP turbine isentropic enthalpy drop is too "
            "large to meet the shaft-power demand."
        ),
        "低压涡轮所需等熵焓降过大，无法满足轴功需求。": (
            "The required LP turbine isentropic enthalpy drop is too "
            "large to meet the shaft-power demand."
        ),
        "核心喷管：": "Core nozzle: ",
        "外涵喷管：": "Bypass nozzle: ",
        " 可降低涵道比或风扇压比，或提高 T04。": (
            " Reduce bypass ratio or fan pressure ratio, or increase T04."
        ),
    }
    # Longest first prevents translating a suffix inside a more specific error.
    for original in sorted(replacements, key=len, reverse=True):
        message = message.replace(original, replacements[original])
    return message


def _display_frame(frame):
    """Localize tables while preserving exported station/nozzle schemas."""
    if get_language() == "en":
        return frame.replace({"Type": {"total": "stagnation"}})
    labels = {
        "Station": "站位",
        "Type": "参数类型",
        "Nozzle": "喷管",
        "Exit Mach [-]": "出口马赫数 [-]",
        "Exit speed [m/s]": "出口速度 [m/s]",
        "Static T [K]": "静温 [K]",
        "Static P [kPa]": "静压 [kPa]",
        "Exit area [m2]": "出口面积 [m²]",
        "Pressure thrust [kN]": "压力推力 [kN]",
        "Choked": "是否堵塞",
    }
    return frame.replace(
        {
            "Type": {"total": "总参数", "static": "静参数"},
            "Nozzle": {"Core (9)": "核心 (9)", "Bypass (19)": "外涵 (19)"},
            "Station": {"e (8=9 for convergent)": "e（收敛喷管时 8=9）"},
        }
    ).rename(columns=labels)


def _paper_downloads(fig, key):
    apply_paper_fonts(fig)
    st.pyplot(fig)
    for col, fmt in zip(st.columns(3), ("png", "svg", "pdf")):
        col.download_button(
            tr(f"下载 {fmt.upper()}", f"Download {fmt.upper()}")
            + (" · 600 dpi" if fmt == "png" else tr(" · 矢量", " · vector")),
            figure_bytes(fig, fmt, dpi=600),
            f"aet_{key}.{fmt}",
            key=f"{key}_{fmt}",
        )
    plt.close(fig)


def _chart(frame, x, series, title, ylabel, key, note=""):
    st.plotly_chart(
        interactive_lines(
            frame, x, series, title, ylabel, note, language=get_language()
        ),
        use_container_width=True,
        key=f"plot_{key}",
    )
    st.download_button(
        tr("下载图中数据 CSV", "Download chart data CSV"),
        csv_bytes(frame),
        f"aet_{key}.csv",
        key=f"csv_{key}",
    )
    if st.checkbox(
        tr(
            "生成论文图与下载（600 dpi PNG / SVG / PDF）",
            "Generate publication figure (600 dpi PNG / SVG / PDF)",
        ),
        key=f"paper_{key}",
    ):
        _paper_downloads(
            paper_lines(
                frame,
                x,
                series,
                title,
                ylabel,
                note,
                language=get_language(),
            ),
            key,
        )


def _inputs_export(values, key, scope):
    payload = {"source": SOURCE, "scope": scope, "inputs": values}
    st.download_button(
        tr(
            "下载本次输入与模型说明 JSON",
            "Download inputs and model scope JSON",
        ),
        json.dumps(payload, ensure_ascii=False, indent=2),
        f"aet_{key}_inputs.json",
        mime="application/json",
        key=f"inputs_{key}",
    )


def _cycle_paths(result, gas):
    frame = process_paths(result, properties=gas, points=60)
    frame["state_label"] = frame["state_label"].replace(
        {"1": "2", "2": "3", "3": "4", "4": "5"}
    )
    frame["process"] = frame["process"].replace(
        {"1-2": "2-3", "2-3": "3-4", "3-4": "4-5", "4-1": "5-2 (closure)"}
    )
    return frame


@st.cache_data(show_spinner=False, max_entries=12)
def _cycle_scan(inputs, compare):
    rows = []
    constant, variable = PerfectAir(), AirProperties()
    for rp in np.linspace(2, 60, 117):
        inp = replace(inputs, pressure_ratio=float(rp))
        row = {"Pressure ratio [-]": rp}
        cases = [
            ("Ideal constant cp", constant, True),
            ("Lossy constant cp", constant, False),
        ]
        if compare:
            cases += [("Lossy variable properties", variable, False)]
        for name, gas, ideal in cases:
            result = solve_cycle(inp, gas, ideal=ideal)
            row[f"{name} eta [%]"] = (
                result.thermal_efficiency * 100 if result.valid else np.nan
            )
            row[f"{name} work [kJ/kg]"] = (
                result.net_work_j_per_kg / 1000 if result.valid else np.nan
            )
            row[f"{name} validity"] = (
                "valid" if result.valid else ", ".join(result.issues)
            )
        rows.append(row)
    return pd.DataFrame(rows)


def cycle_lesson():
    st.header(
        tr(
            "01 · 从理想循环到部件损失",
            "01 · From the ideal cycle to component losses",
        )
    )
    st.caption(
        tr(
            (
                "教材：第 4 讲 Part A，PDF 第 75–93 "
                "页；变物性扩展对应第 103 页。"
            ),
            (
                "Notes: Lecture 4 Part A, PDF pp. 75–93; "
                "variable-property extension on p. 103."
            ),
        )
    )
    st.info(
        tr(
            (
                "这是输出轴功的空气循环：2→3 压缩，3→4 等压加热，4→5 "
                "膨胀。5→2 是等效闭合放热，不代表涡喷内部有一台冷却器"
                "。"
            ),
            (
                "This air-standard cycle delivers shaft work: 2→3 "
                "compression, 3→4 constant-pressure heat addition and "
                "4→5 expansion. The equivalent heat rejection 5→2 "
                "closes the cycle; it does not represent a cooler "
                "inside a turbojet."
            ),
        )
    )
    with st.form("cycle_inputs"):
        a, b, c = st.columns(3)
        t02 = a.number_input(
            tr("进口总温 T02 [K]", "Inlet stagnation temperature T02 [K]"),
            250.0,
            330.0,
            288.15,
            key="c_t02",
        )
        p02 = a.number_input(
            tr("进口总压 P02 [kPa]", "Inlet stagnation pressure P02 [kPa]"),
            50.0,
            150.0,
            101.325,
            key="c_p02",
        )
        rp = b.slider(
            tr("压气机压比 P03/P02", "Compressor pressure ratio P03/P02"),
            2.0,
            60.0,
            12.0,
            0.5,
            key="c_rp",
        )
        t04 = b.number_input(
            tr("涡轮进口总温 T04 [K]", "Turbine entry temperature T04 [K]"),
            1000.0,
            1800.0,
            1584.825,
            key="c_t04",
        )
        ec = c.slider(
            tr("压气机等熵效率 ηc", "Compressor isentropic efficiency ηc"),
            0.7,
            1.0,
            0.9,
            0.01,
            key="c_ec",
        )
        et = c.slider(
            tr("涡轮等熵效率 ηt", "Turbine isentropic efficiency ηt"),
            0.7,
            1.0,
            0.9,
            0.01,
            key="c_et",
        )
        variable = st.checkbox(
            tr(
                "当前状态点与 T–s 图使用变物性空气",
                (
                    "Use variable air properties for the current "
                    "stations and T–s diagram"
                ),
            ),
            key="c_variable",
        )
        compare = st.checkbox(
            tr(
                "压比扫描中加入变物性对照",
                ("Include variable properties in the pressure-ratio study"),
            ),
            value=True,
            key="c_compare",
        )
        st.form_submit_button(tr("更新循环分析", "Update cycle analysis"))
    inputs = CycleInputs(t02, p02 * 1000, rp, t04, ec, et)
    gas = AirProperties() if variable else PerfectAir()
    actual, ideal = (
        solve_cycle(inputs, gas),
        solve_cycle(inputs, gas, ideal=True),
    )
    st.caption(
        tr(
            f"T04/T02 = {t04 / t02:.3f}；定比热模式 "
            "γ=1.4、R=287 J/(kg·K)、cp=1004.5"
            " J/(kg·K)。无燃烧压降、无抽气、无燃料增质。",
            f"T04/T02 = {t04 / t02:.3f}; constant-specific-heat mode: "
            "γ=1.4, R=287 J/(kg·K), cp=1004.5 J/(kg·K). "
            "No combustor pressure loss, bleed or added fuel mass.",
        )
    )
    if actual.valid:
        cols = st.columns(4)
        cols[0].metric(
            tr("循环效率 ηcycle", "Cycle efficiency ηcycle"),
            f"{actual.thermal_efficiency:.2%}",
        )
        cols[1].metric(
            tr("净比功 [kJ/kg]", "Specific net work [kJ/kg]"),
            f"{actual.net_work_j_per_kg / 1000:.2f}",
        )
        cols[2].metric(
            tr("压气机比功 [kJ/kg]", "Compressor specific work [kJ/kg]"),
            f"{actual.compressor_work_j_per_kg / 1000:.2f}",
        )
        cols[3].metric(
            tr("涡轮比功 [kJ/kg]", "Turbine specific work [kJ/kg]"),
            f"{actual.turbine_work_j_per_kg / 1000:.2f}",
        )
        ap, ip = _cycle_paths(actual, gas), _cycle_paths(ideal, gas)
        figure = plotly_ts_diagram(ap, ip, language=get_language())
        figure.update_layout(
            title=tr(
                "空气循环总温–熵图",
                ("Air-cycle stagnation-temperature / entropy diagram"),
            )
        )
        figure.update_yaxes(
            title=tr("总温 T0 [K]", "Stagnation temperature T0 [K]")
        )
        figure.data[0].name = tr("非理想空气循环", "Lossy air cycle")
        figure.data[1].name = tr("等熵参考", "Isentropic reference")
        st.plotly_chart(figure, use_container_width=True)
        st.caption(
            tr(
                (
                    "非理想压缩/膨胀线仅为连接状态点的过程示意；不能把"
                    "其围成的面积当作净功。理想对照沿用当前所选物性，"
                    "并不总等于定比热公式。"
                ),
                (
                    "Non-isentropic compression and expansion paths "
                    "are schematic connections between stations; "
                    "their enclosed area must not be interpreted as "
                    "net work. The ideal reference uses the selected "
                    "air properties, so it need not equal the "
                    "constant-specific-heat formula."
                ),
            )
        )
        if st.checkbox(
            tr("生成 T–s 论文图", "Generate T–s publication figure"),
            key="paper_ts",
        ):
            fig = matplotlib_ts_diagram(ap, ip, language=get_language())
            fig.axes[0].set_title(
                tr(
                    "空气循环总温–熵图",
                    "Air-cycle stagnation-temperature / entropy diagram",
                )
            )
            fig.axes[0].set_ylabel(
                tr("总温 T0 [K]", "Stagnation temperature T0 [K]")
            )
            fig.supxlabel(
                tr(
                    "AET 第 4 讲；非等熵路径仅为示意。",
                    "AET L4; non-isentropic paths are schematic. ",
                )
                + (
                    tr("空气变物性。", "Variable air properties.")
                    if variable
                    else tr("定比热，γ=1.4。", "Constant cp, gamma=1.4.")
                ),
                fontsize=8,
            )
            _paper_downloads(fig, "ts")
        rows = [
            {
                "Station": str(int(label) + 1),
                "T0 [K]": s.temperature_k,
                "P0 [kPa]": s.pressure_pa / 1000,
                "h0 [kJ/kg]": s.enthalpy_j_per_kg / 1000,
                "cp [J/(kg K)]": s.cp_j_per_kg_k,
                "gamma [-]": s.gamma,
            }
            for label, s in actual.states.items()
        ]
        st.dataframe(
            _display_frame(pd.DataFrame(rows)),
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            tr("下载状态点 CSV", "Download station data CSV"),
            csv_bytes(pd.DataFrame(rows)),
            "aet_cycle_stations.csv",
            key="c_stations_csv",
        )
    else:
        st.warning(
            tr(
                "当前组合不能形成正净功循环（",
                (
                    "This combination does not produce a "
                    "positive-net-work cycle ("
                ),
            )
            + ", ".join(actual.issues)
            + tr(
                "）。下面的扫描仍可使用；试着降低压比或提高 T04。",
                (
                    "). The parameter study remains available; try a "
                    "lower pressure ratio or higher T04."
                ),
            )
        )
    with st.expander(
        tr("展开公式与计算步骤", "Equations and calculation sequence"),
        expanded=False,
    ):
        st.latex(
            (
                "a=(\\gamma-1)/\\gamma,\\quad T_{03s}=T_{02}r^a,\\quad "
                "T_{03}=T_{02}+\\frac{T_{03s}-T_{02}}{\\eta_c}"
            )
        )
        st.latex(
            (
                "T_{05s}=T_{04}r^{-a},\\quad T_{05}=T_{04}-\\eta_t(T_{04"
                "}-T_{05s})"
            )
        )
        st.latex(
            (
                "w_c=h_{03}-h_{02},\\quad w_t=h_{04}-h_{05},\\quad\\eta_{"
                "cycle}=\\frac{w_t-w_c}{h_{04}-h_{03}}"
            )
        )
        st.latex(
            (
                "\\eta_{cycle,ideal}=1-r^{-a}\\quad\\text{(constant "
                "specific heats only)}"
            )
        )
        st.write(
            tr(
                (
                    "前两行仅用于定比热；变物性模式按等熵状态与焓差求"
                    "解。循环效率分母为传入空气的热量；只有燃料热量全"
                    "部传入工质等假设成立时，才等于按燃料能量定义的热"
                    "效率。"
                ),
                (
                    "The first two relations assume constant specific "
                    "heats; variable-property calculations use "
                    "isentropic states and enthalpy differences. "
                    "Cycle efficiency is based on heat transferred to "
                    "the air. It equals fuel-based thermal efficiency "
                    "only when the fuel energy is fully transferred "
                    "to the working fluid and the other required "
                    "assumptions hold."
                ),
            )
        )
    scan = _cycle_scan(inputs, compare)
    st.subheader(
        tr(
            "压比研究 · 其余输入保持不变",
            "Pressure-ratio study · all other inputs fixed",
        )
    )
    _chart(
        scan,
        "Pressure ratio [-]",
        [c for c in scan if c.endswith("eta [%]")],
        "Cycle efficiency vs pressure ratio",
        "Cycle efficiency [%]",
        "cycle_eta",
        tr("AET 第 4 讲", "AET L4")
        + f" | T02={t02:g} K, T04={t04:g} K, ηc={ec:g}, ηt={et:g}",
    )
    _chart(
        scan,
        "Pressure ratio [-]",
        [c for c in scan if c.endswith("work [kJ/kg]")],
        "Specific net work vs pressure ratio",
        "Specific net work [kJ/kg]",
        "cycle_work",
        (
            "Air-standard model; gaps indicate inadmissible "
            "positive-work cycles."
        ),
    )
    st.write(
        tr(
            (
                "课堂实验：保持 T04/T02=5.5，把 ηc、ηt 从 0.90 改为 "
                "0.85，观察压比 40 的循环效率；再比较最大净功点与最大"
                "效率点是否重合。"
            ),
            (
                "Classroom exercise: hold T04/T02=5.5 and change ηc "
                "and ηt from 0.90 to 0.85. Examine cycle efficiency "
                "at a pressure ratio of 40, then compare the pressure "
                "ratios for maximum specific net work and maximum "
                "efficiency."
            ),
        )
    )
    _inputs_export(
        {
            **asdict(inputs),
            "variable_properties": variable,
            "compare_variable": compare,
        },
        "cycle",
        "Lecture 4 air-standard shaft-work cycle",
    )


def compressible_lesson():
    st.header(
        tr(
            "02 · 静态环境与发动机总参数",
            ("02 · Static conditions and engine stagnation properties"),
        )
    )
    st.caption(
        tr(
            ("教材：第 3 讲，PDF 第 62–68、73 页。全部速度以发动机为参考系。"),
            (
                "Notes: Lecture 3, PDF pp. 62–68 and 73. All "
                "velocities are relative to the engine."
            ),
        )
    )
    a, b, c = st.columns(3)
    t = a.number_input(
        tr("静温 T [K]", "Static temperature T [K]"),
        180.0,
        400.0,
        288.15,
        key="flow_t",
    )
    p = b.number_input(
        tr("静压 P [kPa]", "Static pressure P [kPa]"),
        5.0,
        150.0,
        101.325,
        key="flow_p",
    )
    m = c.slider(
        tr("马赫数 M", "Mach number M"), 0.0, 2.0, 0.8, 0.01, key="flow_m"
    )
    t0, p0, v = total_from_static(t, p * 1000, m)
    for col, label, value in zip(
        st.columns(3),
        (
            tr("总温 T0 [K]", "Stagnation temperature T0 [K]"),
            tr("总压 P0 [kPa]", "Stagnation pressure P0 [kPa]"),
            tr("速度 V [m/s]", "Velocity V [m/s]"),
        ),
        (t0, p0 / 1000, v),
    ):
        col.metric(label, f"{value:.2f}")
    st.latex(
        (
            "T_0/T=1+\\frac{\\gamma-1}{2}M^2,\\quad "
            "P_0/P=(T_0/T)^{\\gamma/(\\gamma-1)},\\quad V=M\\sqrt{\\gamma "
            "RT}"
        )
    )
    st.write(
        tr(
            (
                "总温来自绝热、无轴功减速；总压定义还要求等熵减速。环"
                "境量是静态量，循环部件通常使用总参数。这里不是进气道"
                "激波或压力损失模型。"
            ),
            (
                "Stagnation temperature follows from adiabatic "
                "deceleration with no shaft work; stagnation pressure "
                "additionally requires isentropic deceleration. "
                "Ambient conditions are static quantities, whereas "
                "cycle components usually use stagnation properties. "
                "This is not an intake shock or pressure-loss model."
            ),
        )
    )
    mach = np.linspace(0, 2, 201)
    frame = pd.DataFrame(
        {
            "Mach number [-]": mach,
            "T0/T [-]": 1 + 0.2 * mach**2,
            "P0/P [-]": (1 + 0.2 * mach**2) ** 3.5,
        }
    )
    _chart(
        frame,
        "Mach number [-]",
        ["T0/T [-]", "P0/P [-]"],
        "Stagnation-to-static ratios",
        "Ratio [-]",
        "total_static",
        "AET L3 | Calorically perfect air, gamma=1.4",
    )
    _inputs_export(
        {"static_temperature_K": t, "static_pressure_Pa": p * 1000, "Mach": m},
        "total_static",
        "Isentropic stagnation relations; gamma=1.4, R=287",
    )


def nozzle_lesson():
    st.header(
        tr(
            "03 · 收敛喷管：为什么会 choke？",
            "03 · The converging propelling nozzle: choking",
        )
    )
    st.caption(
        tr(
            (
                "教材：第 3 讲，PDF 第 69–73 "
                "页。等熵、一维、定比热；不求解激波。"
            ),
            (
                "Notes: Lecture 3, PDF pp. 69–73. One-dimensional, "
                "isentropic flow with constant specific heats; shocks "
                "are not solved."
            ),
        )
    )
    a, b, c = st.columns(3)
    t0 = a.number_input(
        tr("喷管总温 T07 [K]", "Nozzle stagnation temperature T07 [K]"),
        300.0,
        1800.0,
        900.0,
        key="n_t",
    )
    p0 = b.number_input(
        tr("喷管总压 P07 [kPa]", "Nozzle stagnation pressure P07 [kPa]"),
        110.0,
        1500.0,
        300.0,
        key="n_p",
    )
    pb = c.number_input(
        tr(
            "背压 / 环境压力 Pa [kPa]",
            "Back pressure / ambient pressure Pa [kPa]",
        ),
        5.0,
        150.0,
        101.325,
        key="n_pb",
    )
    mass = a.number_input(
        tr("设计流量 [kg/s]", "Design mass flow [kg/s]"),
        1.0,
        200.0,
        20.0,
        key="n_mass",
    )
    try:
        result = solve_nozzle(t0, p0 * 1000, pb * 1000, mass)
    except ValueError as exc:
        st.warning(_calculation_error(exc))
        result = None
    if result:
        cols = st.columns(4)
        cols[0].metric(
            tr("流动状态", "Flow regime"),
            tr("堵塞 · M=1", "Choked · M=1")
            if result.choked
            else tr("未堵塞 · M<1", "Unchoked · M<1"),
        )
        cols[1].metric(
            tr("出口静压 Pe [kPa]", "Exit static pressure Pe [kPa]"),
            f"{result.pressure_pa / 1000:.2f}",
        )
        cols[2].metric(
            tr("出口速度 Ve [m/s]", "Exit velocity Ve [m/s]"),
            f"{result.velocity_m_s:.2f}",
        )
        cols[3].metric(
            tr("所需出口面积 [m²]", "Required exit area [m²]"),
            f"{result.area_m2:.4f}",
        )
        st.write(
            tr(
                f"压力推力 = {result.pressure_thrust_n / 1000:.3f} kN；"
                "临界背压 ="
                f" {result.critical_pressure_pa / 1000:.2f} kPa。",
                f"Pressure thrust = {result.pressure_thrust_n / 1000:.3f} kN; "
                "critical back pressure = "
                f"{result.critical_pressure_pa / 1000:.2f} kPa.",
            )
        )
    st.latex(
        (
            "\\frac{p^*}{P_{07}}=\\left(\\frac{2}{\\gamma+1}\\right)^{\\gamm"
            "a/(\\gamma-1)}=0.52828\\quad(\\gamma=1.4)"
        )
    )
    st.write(
        tr(
            (
                "堵塞不是‘堵住不流动’，而是喉部达到声速。固定总温、总"
                "压和面积后，继续降低背压不能再提高质量流率。收敛喷管"
                "出口就是喉部，出口 M 不会超过 1。"
            ),
            (
                "Choking means sonic flow at the throat, not a "
                "blockage. At fixed stagnation temperature, "
                "stagnation pressure and area, reducing back pressure "
                "further cannot increase mass flow. The exit of a "
                "converging nozzle is its throat, so the exit Mach "
                "number cannot exceed 1."
            ),
        )
    )
    ratios = np.linspace(0.1, 0.999, 180)
    rows = []
    for ratio in ratios:
        n = solve_nozzle(t0, p0 * 1000, p0 * 1000 * ratio, mass)
        rows.append(
            {
                "Back pressure / P07 [-]": ratio,
                "Mass flux [kg/(s m2)]": n.mass_flux_kg_s_m2,
                "Exit Mach [-]": n.mach,
            }
        )
    frame = pd.DataFrame(rows)
    _chart(
        frame,
        "Back pressure / P07 [-]",
        ["Mass flux [kg/(s m2)]"],
        "Convergent-nozzle choking",
        "Mass flux [kg/(s m2)]",
        "choking",
        tr(
            f"AET 第 3 讲 | 固定 T07={t0:g} K、P07={p0:g} kPa；等熵空气",
            f"AET L3 | Fixed T07={t0:g} K, P07={p0:g} kPa; isentropic air",
        ),
    )
    flow = pd.DataFrame({"Mach number [-]": np.linspace(0, 2, 201)})
    flow["Normalized mass flow [-]"] = [
        nondimensional_flow(float(m)) for m in flow.iloc[:, 0]
    ]
    _chart(
        flow,
        "Mach number [-]",
        ["Normalized mass flow [-]"],
        "Non-dimensional mass-flow function",
        "m_dot sqrt(cp T0) / (A P0) [-]",
        "mass_flow",
        "AET L3 slide 31 | gamma=1.4; maximum at M=1",
    )
    st.caption(
        tr(
            (
                "这里的面积由给定设计流量反算，不是已知几何发动机的非"
                "设计点匹配。"
            ),
            (
                "Area is sized from the specified design mass flow; "
                "this is not off-design matching of an engine with "
                "fixed geometry."
            ),
        )
    )
    _inputs_export(
        {
            "T07_K": t0,
            "P07_Pa": p0 * 1000,
            "ambient_pressure_Pa": pb * 1000,
            "mass_flow_kg_s": mass,
        },
        "nozzle",
        "Isentropic convergent nozzle, gamma=1.4",
    )


@st.cache_data(show_spinner=False, max_entries=12)
def _jet_scan(inputs):
    rows = []
    for rp in np.linspace(2, 60, 117):
        row = {
            "Pressure ratio [-]": rp,
            "Net thrust [kN]": np.nan,
            "Overall efficiency [%]": np.nan,
            "TSFC [kg/(kN h)]": np.nan,
            "Validity": "valid",
        }
        try:
            r = solve_turbojet(replace(inputs, pressure_ratio=float(rp)))
            row["Net thrust [kN]"] = r.net_thrust_n / 1000
            if r.overall_efficiency is not None:
                row["Overall efficiency [%]"] = r.overall_efficiency * 100
            if r.tsfc_kg_n_s is not None:
                row["TSFC [kg/(kN h)]"] = r.tsfc_kg_n_s * 3.6e6
            if r.net_thrust_n <= 0:
                row["Validity"] = "non-positive net thrust"
        except ValueError as exc:
            row["Validity"] = str(exc)
        rows.append(row)
    return pd.DataFrame(rows)


def jet_lesson():
    st.header(
        tr(
            "04 · 从循环到基础涡喷推进",
            "04 · From cycle analysis to basic turbojet propulsion",
        )
    )
    st.caption(
        tr(
            (
                "教材：第 2 讲 PDF 第 55–56 页；第 3 "
                "讲总静参数与喷管；第 4 讲部件效率。"
            ),
            (
                "Notes: Lecture 2, PDF pp. 55–56; Lecture 3 "
                "stagnation properties and nozzles; Lecture 4 "
                "component efficiencies."
            ),
        )
    )
    st.info(
        tr(
            (
                "与轴功循环不同：涡轮只取出驱动压气机所需的功，不能先"
                "膨胀回环境压力，再给喷管虚构一份能量。"
            ),
            (
                "Unlike the shaft-work cycle, the turbine extracts "
                "only the work needed to drive the compressor. "
                "Expanding the turbine to ambient pressure first "
                "would leave no pressure ratio for the propelling "
                "nozzle."
            ),
        )
    )
    with st.form("jet_inputs"):
        a, b, c = st.columns(3)
        ta = a.number_input(
            tr("环境静温 Ta [K]", "Ambient static temperature Ta [K]"),
            180.0,
            330.0,
            288.15,
            key="j_ta",
        )
        pa = a.number_input(
            tr("环境静压 Pa [kPa]", "Ambient static pressure Pa [kPa]"),
            5.0,
            120.0,
            101.325,
            key="j_pa",
        )
        mach = a.slider(
            tr("飞行马赫数 M0", "Flight Mach number M0"),
            0.0,
            1.5,
            0.8,
            0.01,
            key="j_mach",
        )
        ma = b.number_input(
            tr("空气质量流率 [kg/s]", "Air mass flow [kg/s]"),
            1.0,
            200.0,
            20.0,
            key="j_ma",
        )
        rp = b.slider(
            tr("压气机压比", "Compressor pressure ratio"),
            2.0,
            60.0,
            12.0,
            0.5,
            key="j_rp",
        )
        t04 = b.number_input("T04 [K]", 1000.0, 1800.0, 1450.0, key="j_t04")
        ec = c.slider(
            tr("压气机等熵效率", "Compressor isentropic efficiency"),
            0.7,
            1.0,
            0.85,
            0.01,
            key="j_ec",
        )
        et = c.slider(
            tr("涡轮等熵效率", "Turbine isentropic efficiency"),
            0.7,
            1.0,
            0.9,
            0.01,
            key="j_et",
        )
        nozzle = c.selectbox(
            tr("喷管模型", "Propelling-nozzle model"),
            ["理想完全膨胀（面积随设计点匹配）", "收敛喷管（可堵塞）"],
            format_func=_nozzle_labels().__getitem__,
            key="j_nozzle",
        )
        with st.expander(
            tr("损失与燃料近似", "Losses and fuel approximations")
        ):
            d, e, f = st.columns(3)
            intake = d.slider(
                tr("进气总压恢复系数", "Intake stagnation-pressure recovery"),
                0.9,
                1.0,
                0.99,
                0.01,
                key="j_intake",
            )
            burner = e.slider(
                tr(
                    "燃烧室总压恢复系数",
                    "Combustor stagnation-pressure recovery",
                ),
                0.9,
                1.0,
                0.97,
                0.01,
                key="j_burner",
            )
            duct = f.slider(
                tr(
                    "尾管总压恢复系数", "Jet-pipe stagnation-pressure recovery"
                ),
                0.9,
                1.0,
                0.98,
                0.01,
                key="j_duct",
            )
            mech = d.slider(
                tr("轴机械效率", "Shaft mechanical efficiency"),
                0.95,
                1.0,
                0.99,
                0.01,
                key="j_mech",
            )
            burn_eff = e.slider(
                tr("燃烧效率", "Combustion efficiency"),
                0.9,
                1.0,
                0.99,
                0.01,
                key="j_burn_eff",
            )
            lhv = f.number_input(
                tr(
                    "燃料低热值 [MJ/kg]",
                    "Fuel lower calorific value (LCV) [MJ/kg]",
                ),
                40.0,
                50.0,
                43.0,
                key="j_lhv",
            )
            fuel_mass = st.checkbox(
                tr(
                    "计入燃料增质（仍保持同一 cp，不计算燃烧化学）",
                    (
                        "Include added fuel mass (same cp; no "
                        "combustion chemistry)"
                    ),
                ),
                key="j_fuel_mass",
            )
        st.form_submit_button(tr("更新涡喷分析", "Update turbojet analysis"))
    inputs = TurbojetInputs(
        ta,
        pa * 1000,
        mach,
        ma,
        rp,
        t04,
        ec,
        et,
        intake,
        burner,
        duct,
        mech,
        burn_eff,
        lhv * 1e6,
        fuel_mass,
        "fully_expanded" if nozzle.startswith("理想") else "convergent",
    )
    st.caption(
        tr(
            (
                "固定 cp=1004.5 J/(kg·K)、γ=1.4；稳态一维、单轴、无外"
                "部轴负载、无冷却/抽气/风扇/加力/安装阻力。输入环境量"
                "不自动对应某一海拔。"
            ),
            (
                "Constant cp=1004.5 J/(kg·K), γ=1.4; steady, "
                "one-dimensional, single-spool model with no external "
                "shaft load, cooling, bleed, fan, reheat or "
                "installation drag. Ambient inputs do not "
                "automatically correspond to an altitude."
            ),
        )
    )
    try:
        r = solve_turbojet(inputs)
    except ValueError as exc:
        st.warning(_calculation_error(exc))
        r = None
    if r:
        cols = st.columns(4)
        cols[0].metric(
            tr("净推力 FN [kN]", "Net thrust FN [kN]"),
            f"{r.net_thrust_n / 1000:.3f}",
        )
        cols[1].metric(
            tr("总推力 FG [kN]", "Gross thrust FG [kN]"),
            f"{r.gross_thrust_n / 1000:.3f}",
        )
        cols[2].metric(
            tr("压力推力 [kN]", "Pressure thrust [kN]"),
            f"{r.pressure_thrust_n / 1000:.3f}",
        )
        cols[3].metric(
            "TSFC [kg/(kN·h)]",
            (
                tr("不适用", "Not applicable")
                if r.tsfc_kg_n_s is None
                else f"{r.tsfc_kg_n_s * 3.6e6:.2f}"
            ),
        )
        cols = st.columns(3)
        for col, label, val in zip(
            cols,
            (
                tr("推进效率 ηp", "Propulsive efficiency ηp"),
                tr("喷流热效率 ηth", "Jet thermal efficiency ηth"),
                tr("总效率 ηo", "Overall efficiency ηo"),
            ),
            (
                r.propulsive_efficiency,
                r.thermal_efficiency,
                r.overall_efficiency,
            ),
        ):
            col.metric(
                label,
                tr("不适用", "Not applicable")
                if val is None
                else f"{val:.2%}",
            )
        if r.net_thrust_n <= 0:
            st.warning(
                tr(
                    (
                        "此组合净推力不为正；保留推力结果用于教学，但"
                        "不报告 TSFC 和推进效率。"
                    ),
                    (
                        "Net thrust is non-positive. Thrust results "
                        "are retained for interpretation, but TSFC "
                        "and propulsive efficiency are not reported."
                    ),
                )
            )
        elif r.propulsive_efficiency is None and r.pressure_thrust_n > 1e-6:
            st.warning(
                tr(
                    (
                        "出口欠膨胀，存在压力推力。教材仅基于喷流动能"
                        "的 ηp、ηth 简式在此不直接报告；净推力和 "
                        "ηo=FN·V0/(燃料流率×低热值) "
                        "仍计算。切换完全膨胀模型可研究效率分解。"
                    ),
                    (
                        "The jet is underexpanded and pressure thrust "
                        "is present. The notes' kinetic-energy-only "
                        "expressions for ηp and ηth are not reported "
                        "here. Net thrust and ηo=FN·V0/(fuel "
                        "flow×LCV) are still calculated. Select the "
                        "fully expanded model to study the efficiency "
                        "split."
                    ),
                )
            )
        elif r.propulsive_efficiency is None:
            st.warning(
                tr(
                    (
                        "此工况超出教材简单喷流动能效率分解的适用范围"
                        "：计入燃料增质、且喷速接近飞行速度时，遗漏携"
                        "带燃料动能的近似可能给出超过 100% "
                        "的比值，因此不报告 ηp、ηth，也不强行截断为 "
                        "100%。净推力与总效率仍显示。可取消燃料增质，"
                        "回到教材的基本近似。"
                    ),
                    (
                        "This condition is outside the scope of the "
                        "simple jet kinetic-energy efficiency split. "
                        "With added fuel mass and jet velocity close "
                        "to flight velocity, neglecting the carried "
                        "fuel's kinetic energy can give ratios above "
                        "100%. Therefore ηp and ηth are withheld, not "
                        "clipped to 100%. Net thrust and overall "
                        "efficiency remain available. Exclude fuel "
                        "mass to recover the notes' basic "
                        "approximation."
                    ),
                )
            )
        if mach == 0:
            st.caption(
                tr(
                    (
                        "静止试车 V0=0：可以有推力，但对飞机的推进功 "
                        "FN·V0 为零，推进/总效率因此为零（满足适用条件"
                        "时）。"
                    ),
                    (
                        "Static test, V0=0: thrust can be non-zero, "
                        "but propulsive power FN·V0 is zero. "
                        "Propulsive and overall efficiency are "
                        "therefore zero where their definitions apply."
                    ),
                )
            )
        st.write(
            tr(
                f"喷口 Me={r.nozzle.mach:.3f}，"
                f"Pe={r.nozzle.pressure_pa / 1000:.2f}"
                f" kPa，Ve={r.nozzle.velocity_m_s:.1f} m/s；所需出口面积"
                f" {r.nozzle.area_m2:.4f} m²。",
                f"Nozzle exit Me={r.nozzle.mach:.3f}, "
                f"Pe={r.nozzle.pressure_pa / 1000:.2f} kPa, "
                f"Ve={r.nozzle.velocity_m_s:.1f} m/s; "
                f"required exit area {r.nozzle.area_m2:.4f} m².",
            )
        )
        st.write(
            tr(
                f"空气流率 {ma:.3f} kg/s，燃料流率 {r.fuel_mass_flow_kg_s:.4f}"
                f" kg/s，模型排气流率 {r.exhaust_mass_flow_kg_s:.4f}"
                f" kg/s；冲压阻力 {r.ram_drag_n / 1000:.3f} kN。",
                f"Air mass flow {ma:.3f} kg/s; "
                f"fuel flow {r.fuel_mass_flow_kg_s:.4f} kg/s; "
                f"model exhaust flow {r.exhaust_mass_flow_kg_s:.4f} kg/s; "
                f"ram drag {r.ram_drag_n / 1000:.3f} kN.",
            )
        )
        station_rows = [
            {
                "Station": s.label,
                "Type": "total",
                "T [K]": s.temperature_k,
                "P [kPa]": s.pressure_pa / 1000,
                "h [kJ/kg]": s.enthalpy_j_per_kg / 1000,
            }
            for s in r.stations
        ]
        station_rows += [
            {
                "Station": "e (8=9 for convergent)",
                "Type": "static",
                "T [K]": r.nozzle.temperature_k,
                "P [kPa]": r.nozzle.pressure_pa / 1000,
                "h [kJ/kg]": PerfectAir().cp * r.nozzle.temperature_k / 1000,
            }
        ]
        st.dataframe(
            _display_frame(pd.DataFrame(station_rows)),
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            tr("下载涡喷状态点 CSV", "Download turbojet station data CSV"),
            csv_bytes(pd.DataFrame(station_rows)),
            "aet_jet_stations.csv",
            key="j_stations_csv",
        )
        summary = pd.DataFrame(
            [
                {
                    "net_thrust_N": r.net_thrust_n,
                    "gross_thrust_N": r.gross_thrust_n,
                    "net_momentum_thrust_N": r.momentum_thrust_n,
                    "pressure_thrust_N": r.pressure_thrust_n,
                    "ram_drag_N": r.ram_drag_n,
                    "fuel_flow_kg_s": r.fuel_mass_flow_kg_s,
                    "TSFC_kg_N_s": r.tsfc_kg_n_s,
                    "eta_p": r.propulsive_efficiency,
                    "eta_th": r.thermal_efficiency,
                    "eta_overall": r.overall_efficiency,
                    "nozzle_mode": inputs.nozzle_mode,
                    "exit_area_m2": r.nozzle.area_m2,
                    "fuel_mass_included": inputs.include_fuel_mass,
                }
            ]
        )
        st.download_button(
            tr(
                "下载当前推力与效率 CSV",
                "Download current thrust and efficiency CSV",
            ),
            csv_bytes(summary),
            "aet_jet_metrics.csv",
            key="j_metrics_csv",
        )
        with st.expander(
            tr(
                "推力、效率与轴功：逐步解释",
                "Thrust, efficiency and shaft power: step by step",
            ),
            expanded=True,
        ):
            st.latex(
                (
                    "F_N=\\underbrace{\\dot m_e V_e-\\dot m_a "
                    "V_0}_{\\text{net momentum thrust}}+\\underbrace{(p_"
                    "e-p_a)A_e}_{\\text{pressure thrust}}"
                )
            )
            st.latex(
                ("F_G=\\dot m_eV_e+(p_e-p_a)A_e,\\quad F_N=F_G-\\dot m_aV_0")
            )
            st.latex(
                (
                    "\\eta_m\\dot m_e c_p(T_{04}-T_{05})=\\dot m_a "
                    "c_p(T_{03}-T_{02})"
                )
            )
            st.write(
                tr(
                    f"压气机需 {r.compressor_power_w / 1000:.2f} kW；涡轮取出"
                    f" {r.turbine_power_w / 1000:.2f} kW；机械效率后平衡残差"
                    f" {r.shaft_residual_w:.3e} W"
                    "（代数自洽检查，不是实测精度）。",
                    f"Compressor power {r.compressor_power_w / 1000:.2f} kW; "
                    "turbine power extracted "
                    f"{r.turbine_power_w / 1000:.2f} kW; "
                    f"shaft balance residual after mechanical losses "
                    f"{r.shaft_residual_w:.3e} W "
                    "(an algebraic consistency check, not measured accuracy).",
                )
            )
            st.latex(
                (
                    "\\dot E_j=\\tfrac12(\\dot m_eV_e^2-\\dot "
                    "m_aV_0^2),\\quad\\eta_p=F_NV_0/\\dot "
                    "E_j,\\quad\\eta_{th}=\\dot E_j/(\\dot m_f LCV)"
                )
            )
            st.latex(
                (
                    "\\eta_o=\\frac{F_NV_0}{\\dot m_f "
                    "LCV}=\\eta_p\\eta_{th}\\quad(p_e=p_a)"
                )
            )
            st.write(
                tr(
                    (
                        "忽略燃料增质且完全膨胀时，ηp=2V0/(V0+Ve)。‘动"
                        "量/压力’是推力来源的分解；‘总/净’区别是是否扣"
                        "除了入口动量，二者不是同一组概念。"
                    ),
                    (
                        "With negligible fuel mass and a fully "
                        "expanded jet, ηp=2V0/(V0+Ve). Momentum and "
                        "pressure describe the sources of thrust; "
                        "gross and net distinguish whether inlet "
                        "momentum has been subtracted. These are "
                        "different decompositions."
                    ),
                )
            )
    scan = _jet_scan(inputs)
    st.subheader(tr("设计点参数研究", "Design-point parameter study"))
    st.caption(
        tr(
            (
                "每个压比点都会重新设计所需喷管面积；这不是同一台固定"
                "几何发动机的非设计点性能图。空缺表示该组合不可行，CSV"
                " 保留原因。"
            ),
            (
                "The required nozzle area is resized at each pressure "
                "ratio. This is not an off-design performance map of "
                "one fixed-geometry engine. Gaps indicate infeasible "
                "combinations; the CSV retains the reasons."
            ),
        )
    )
    _chart(
        scan,
        "Pressure ratio [-]",
        ["Net thrust [kN]"],
        "Turbojet net thrust vs pressure ratio",
        "Net thrust [kN]",
        "jet_thrust",
        tr(
            f"设计点尺寸匹配 | M0={mach:g}、T04={t04:g} K、"
            f"空气流率={ma:g} kg/s",
            f"Design-point sizing | M0={mach:g}, T04={t04:g} K, "
            f"air flow={ma:g} kg/s",
        ) + " | " + _nozzle_labels()[nozzle],
    )
    _chart(
        scan,
        "Pressure ratio [-]",
        ["Overall efficiency [%]"],
        "Turbojet overall efficiency",
        "Overall efficiency [%]",
        "jet_efficiency",
        ("Constant cp air; no cooling, bleed, fan or component maps."),
    )
    _inputs_export(
        asdict(inputs),
        "turbojet",
        (
            "Single-spool constant-cp design-point model; pressure "
            "thrust retained; KE efficiency split only at matched "
            "exit pressure"
        ),
    )


@st.cache_data(show_spinner=False, max_entries=12)
def _fan_scan(inputs):
    """Scan BPR at fixed core flow/pressure ratios; resize both nozzles."""
    rows = []
    output_columns = (
        "Net thrust [kN]",
        "Core net thrust [kN]",
        "Bypass net thrust [kN]",
        "TSFC [kg/(kN h)]",
        "Overall efficiency [%]",
        "Propulsive efficiency [%]",
        "Thermal efficiency [%]",
        "Core jet speed [m/s]",
        "Bypass jet speed [m/s]",
    )
    for bypass_ratio in np.linspace(0, 20, 101):
        row = {"Bypass ratio [-]": bypass_ratio}
        try:
            result = solve_turbofan(
                replace(inputs, bypass_ratio=float(bypass_ratio))
            )
        except ValueError as exc:
            row.update({name: np.nan for name in output_columns})
            row["Validity"] = str(exc)
        else:
            row.update(
                {
                    "Net thrust [kN]": result.net_thrust_n / 1000,
                    "Core net thrust [kN]": result.core_net_thrust_n / 1000,
                    "Bypass net thrust [kN]": (
                        result.bypass_net_thrust_n / 1000
                    ),
                    "Core jet speed [m/s]": result.core_nozzle.velocity_m_s,
                    "Bypass jet speed [m/s]": (
                        result.bypass_nozzle.velocity_m_s
                        if result.bypass_nozzle is not None
                        else np.nan
                    ),
                    "TSFC [kg/(kN h)]": (
                        result.tsfc_kg_n_s * 3.6e6
                        if result.tsfc_kg_n_s is not None
                        else np.nan
                    ),
                    "Validity": (
                        "valid"
                        if result.net_thrust_n > 0
                        else (
                            "Nonpositive net thrust; "
                            "TSFC/efficiencies withheld"
                        )
                    ),
                }
            )
            for label, value in (
                ("Overall", result.overall_efficiency),
                ("Propulsive", result.propulsive_efficiency),
                ("Thermal", result.thermal_efficiency),
            ):
                row[f"{label} efficiency [%]"] = (
                    value * 100 if value is not None else np.nan
                )
            row["KE efficiency split"] = (
                "applicable"
                if result.propulsive_efficiency is not None
                else "not applicable: exit pressure or thrust condition"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def fan_lesson():
    st.header(
        tr("05 · 基础涡扇推进", "05 · Basic separate-flow turbofan propulsion")
    )
    st.caption(
        tr(
            "教材第 6 讲 · 内外涵分别排气 · 双轴轴功平衡",
            (
                "Notes: Lecture 6 · separate core and bypass exhausts "
                "· two-spool power balance"
            ),
        )
    )
    st.markdown(
        tr(
            (
                "**核心流**：进气道 → 内涵风扇 → 高压压气机 → 燃烧室 "
                "→ 高压涡轮 → 低压涡轮 → 核心喷管  "
                "\n**外涵流**：进气道 → 外涵风扇 → 外涵喷管"
            ),
            (
                "**Core stream**: intake → core fan → HP compressor → "
                "combustor → HP turbine → LP turbine → core "
                "propelling nozzle  \n**Bypass stream**: intake → "
                "bypass fan → bypass propelling nozzle"
            ),
        )
    )
    with st.form("fan_design"):
        left, middle, right = st.columns(3)
        ambient_temperature = left.number_input(
            tr("环境静温 Ta [K]", "Ambient static temperature Ta [K]"),
            150.0,
            450.0,
            228.0,
            key="f_ta",
        )
        ambient_pressure_kpa = middle.number_input(
            tr("环境静压 Pa [kPa]", "Ambient static pressure Pa [kPa]"),
            1.0,
            200.0,
            30.0,
            key="f_pa",
        )
        flight_mach = right.number_input(
            tr("飞行马赫数 M0", "Flight Mach number M0"),
            0.0,
            2.0,
            0.8,
            0.05,
            key="f_mach",
        )
        core_mass_flow = left.number_input(
            tr("核心空气流率 [kg/s]", "Core air mass flow [kg/s]"),
            0.1,
            1000.0,
            20.0,
            key="f_mc",
        )
        bypass_ratio = middle.slider(
            tr(
                "涵道比 β = 外涵 / 核心流率",
                "Bypass ratio β = bypass / core mass flow",
            ),
            0.0,
            20.0,
            6.0,
            0.1,
            key="f_bpr",
        )
        turbine_inlet_temperature = right.number_input(
            tr("燃烧室出口总温 T04 [K]", "Turbine entry temperature T04 [K]"),
            600.0,
            2200.0,
            1450.0,
            key="f_t04",
        )
        overall_pressure_ratio = left.slider(
            tr(
                "总压比 P03/P02（含内涵风扇）",
                ("Overall pressure ratio P03/P02 (including core fan)"),
            ),
            2.0,
            60.0,
            30.0,
            0.5,
            key="f_opr",
        )
        fan_pressure_ratio = middle.slider(
            tr("外涵风扇压比 P013/P02", "Bypass fan pressure ratio P013/P02"),
            1.0,
            3.0,
            1.5,
            0.05,
            key="f_fpr",
        )
        nozzle_mode_label = right.selectbox(
            tr(
                "两股喷流的喷管模型",
                "Propelling-nozzle model for both streams",
            ),
            ["理想完全膨胀（面积随设计点匹配）", "收敛喷管（可堵塞）"],
            format_func=_nozzle_labels().__getitem__,
            key="f_nozzle",
        )
        with st.expander(
            tr(
                "部件效率、损失与内涵风扇设置",
                ("Component efficiencies, losses and core-fan settings"),
            )
        ):
            left, middle, right = st.columns(3)
            core_fan_setting = left.number_input(
                tr(
                    "内涵风扇压比（0 = 沿用外涵）",
                    ("Core fan pressure ratio (0 = same as bypass fan)"),
                ),
                0.0,
                10.0,
                0.0,
                0.1,
                key="f_inner_fpr",
                help=tr(
                    ("教材中内外涵风扇压比可以不同。非零值必须 ≥ 1。"),
                    (
                        "The notes allow different core and bypass "
                        "fan pressure ratios. A non-zero value must "
                        "be ≥ 1."
                    ),
                ),
            )
            fan_efficiency = middle.slider(
                tr("风扇等熵效率 ηf", "Fan isentropic efficiency ηf"),
                0.5,
                1.0,
                0.90,
                key="f_ef",
            )
            compressor_efficiency = right.slider(
                tr(
                    "高压压气机等熵效率 ηc",
                    "HP compressor isentropic efficiency ηc",
                ),
                0.5,
                1.0,
                0.85,
                key="f_ec",
            )
            hp_turbine_efficiency = left.slider(
                tr("高压涡轮等熵效率", "HP turbine isentropic efficiency"),
                0.5,
                1.0,
                0.90,
                key="f_eth",
            )
            lp_turbine_efficiency = middle.slider(
                tr("低压涡轮等熵效率", "LP turbine isentropic efficiency"),
                0.5,
                1.0,
                0.90,
                key="f_etl",
            )
            mechanical_efficiency = right.slider(
                tr(
                    "每根轴的机械效率 ηm",
                    "Mechanical efficiency of each shaft ηm",
                ),
                0.8,
                1.0,
                0.99,
                key="f_em",
            )
            intake_recovery = left.slider(
                tr(
                    "进气道总压恢复系数", "Intake stagnation-pressure recovery"
                ),
                0.8,
                1.0,
                0.99,
                key="f_si",
            )
            combustor_recovery = middle.slider(
                tr(
                    "燃烧室总压恢复系数",
                    "Combustor stagnation-pressure recovery",
                ),
                0.8,
                1.0,
                0.97,
                key="f_sb",
            )
            combustion_efficiency = right.slider(
                tr("燃烧效率 ηb", "Combustion efficiency ηb"),
                0.8,
                1.0,
                0.99,
                key="f_eb",
            )
            core_duct_recovery = left.slider(
                tr(
                    "核心尾管总压恢复系数",
                    "Core jet-pipe stagnation-pressure recovery",
                ),
                0.8,
                1.0,
                0.98,
                key="f_sc",
            )
            bypass_duct_recovery = middle.slider(
                tr(
                    "外涵管道总压恢复系数",
                    "Bypass-duct stagnation-pressure recovery",
                ),
                0.8,
                1.0,
                0.98,
                key="f_sby",
            )
            fuel_lhv_mj_kg = right.number_input(
                tr(
                    "燃料低热值 [MJ/kg]",
                    "Fuel lower calorific value (LCV) [MJ/kg]",
                ),
                10.0,
                60.0,
                43.0,
                key="f_lhv",
            )
        st.form_submit_button(
            tr("计算涡扇设计点", "Calculate turbofan design point"),
            type="primary",
        )

    inputs = TurbofanInputs(
        ambient_temperature_k=ambient_temperature,
        ambient_pressure_pa=ambient_pressure_kpa * 1000,
        flight_mach=flight_mach,
        core_mass_flow_kg_s=core_mass_flow,
        bypass_ratio=bypass_ratio,
        overall_pressure_ratio=overall_pressure_ratio,
        fan_pressure_ratio=fan_pressure_ratio,
        core_fan_pressure_ratio=(
            fan_pressure_ratio if core_fan_setting == 0 else core_fan_setting
        ),
        turbine_inlet_temperature_k=turbine_inlet_temperature,
        fan_efficiency=fan_efficiency,
        compressor_efficiency=compressor_efficiency,
        hp_turbine_efficiency=hp_turbine_efficiency,
        lp_turbine_efficiency=lp_turbine_efficiency,
        mechanical_efficiency=mechanical_efficiency,
        intake_pressure_recovery=intake_recovery,
        combustor_pressure_recovery=combustor_recovery,
        core_duct_pressure_recovery=core_duct_recovery,
        bypass_duct_pressure_recovery=bypass_duct_recovery,
        combustion_efficiency=combustion_efficiency,
        fuel_lhv_j_kg=fuel_lhv_mj_kg * 1e6,
        nozzle_mode=(
            "fully_expanded"
            if nozzle_mode_label.startswith("理想")
            else "convergent"
        ),
    )
    st.caption(
        tr(
            (
                "固定 cp=1004.5 J/(kg·K)、γ=1.4；燃料供热但忽略其增质"
                "。无冷却、抽气、增压级、混合器或安装阻力。环境输入不"
                "自动对应海拔。"
            ),
            (
                "Constant cp=1004.5 J/(kg·K), γ=1.4; fuel supplies "
                "heat but its added mass is neglected. No cooling, "
                "bleed, booster, mixer or installation drag. Ambient "
                "inputs do not automatically correspond to an "
                "altitude."
            ),
        )
    )
    st.write(
        tr(
            "高压压气机压比 = 总压比 / 内涵风扇压比 = "
            f"{overall_pressure_ratio / inputs.core_fan_pressure_ratio:.3f}。",
            "HP compressor pressure ratio = overall pressure ratio / "
            "core fan pressure ratio = "
            f"{overall_pressure_ratio / inputs.core_fan_pressure_ratio:.3f}.",
        )
    )
    try:
        result = solve_turbofan(inputs)
    except ValueError as exc:
        st.warning(_calculation_error(exc))
        result = None

    if result is not None:
        cols = st.columns(4)
        for col, label, thrust in zip(
            cols[:3],
            (
                tr("净推力 FN [kN]", "Net thrust FN [kN]"),
                tr("核心净推力 [kN]", "Core net thrust [kN]"),
                tr("外涵净推力 [kN]", "Bypass net thrust [kN]"),
            ),
            (
                result.net_thrust_n,
                result.core_net_thrust_n,
                result.bypass_net_thrust_n,
            ),
        ):
            col.metric(label, f"{thrust / 1000:.3f}")
        cols[3].metric(
            "TSFC [kg/(kN·h)]",
            (
                tr("不适用", "Not applicable")
                if result.tsfc_kg_n_s is None
                else f"{result.tsfc_kg_n_s * 3.6e6:.2f}"
            ),
        )
        for col, label, efficiency in zip(
            st.columns(3),
            (
                tr("推进效率 ηp", "Propulsive efficiency ηp"),
                tr("喷流热效率 ηth", "Jet thermal efficiency ηth"),
                tr("总效率 ηo", "Overall efficiency ηo"),
            ),
            (
                result.propulsive_efficiency,
                result.thermal_efficiency,
                result.overall_efficiency,
            ),
        ):
            col.metric(
                label,
                tr("不适用", "Not applicable")
                if efficiency is None
                else f"{efficiency:.2%}",
            )
        if result.net_thrust_n <= 0:
            st.warning(
                tr(
                    ("净推力不为正：保留推力分量，不报告 TSFC 和效率。"),
                    (
                        "Net thrust is non-positive: thrust "
                        "components are retained; TSFC and "
                        "efficiencies are not reported."
                    ),
                )
            )
        elif result.propulsive_efficiency is None:
            st.warning(
                tr(
                    (
                        "至少一股喷流欠膨胀，存在压力推力。保留净推力"
                        "和总效率，不报告仅基于喷流动能的 ηp、ηth。"
                    ),
                    (
                        "At least one jet is underexpanded, producing "
                        "pressure thrust. Net thrust and overall "
                        "efficiency are retained; the "
                        "kinetic-energy-only ηp and ηth are not "
                        "reported."
                    ),
                )
            )
        if flight_mach == 0:
            st.caption(
                tr(
                    ("静止试车的推进功 FN·V0 为零；有推力不等于有推进功。"),
                    (
                        "Propulsive power FN·V0 is zero in a static "
                        "test; thrust does not imply non-zero "
                        "propulsive power."
                    ),
                )
            )
        st.write(
            tr(
                f"总空气流率 {result.total_mass_flow_kg_s:.2f} kg/s；"
                f"燃料流率 {result.fuel_mass_flow_kg_s:.4f} kg/s；"
                f"总推力 {result.gross_thrust_n / 1000:.3f} kN − "
                f"冲压阻力 {result.ram_drag_n / 1000:.3f} kN = 净推力。",
                f"Total air mass flow {result.total_mass_flow_kg_s:.2f} kg/s; "
                f"fuel flow {result.fuel_mass_flow_kg_s:.4f} kg/s; "
                f"gross thrust {result.gross_thrust_n / 1000:.3f} kN − "
                f"ram drag {result.ram_drag_n / 1000:.3f} kN = net thrust.",
            )
        )
        nozzle_rows = []
        for name, nozzle in (
            ("Core (9)", result.core_nozzle),
            ("Bypass (19)", result.bypass_nozzle),
        ):
            if nozzle is not None:
                nozzle_rows.append(
                    {
                        "Nozzle": name,
                        "Exit Mach [-]": nozzle.mach,
                        "Exit speed [m/s]": nozzle.velocity_m_s,
                        "Static T [K]": nozzle.temperature_k,
                        "Static P [kPa]": nozzle.pressure_pa / 1000,
                        "Exit area [m2]": nozzle.area_m2,
                        "Pressure thrust [kN]": (
                            nozzle.pressure_thrust_n / 1000
                        ),
                        "Choked": nozzle.choked,
                    }
                )
        nozzle_frame = pd.DataFrame(nozzle_rows)
        st.dataframe(
            _display_frame(nozzle_frame),
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            tr("下载双喷管结果 CSV", "Download both nozzle results CSV"),
            csv_bytes(nozzle_frame),
            "aet_fan_nozzles.csv",
            key="f_nozzle_csv",
        )
        with st.expander(
            tr(
                "总参数站位与双轴功平衡",
                "Stagnation stations and two-spool power balance",
            ),
            expanded=True,
        ):
            st.caption(
                tr(
                    (
                        "21：内涵风扇出口；13：外涵风扇出口；45：高压"
                        "涡轮出口；5：低压涡轮出口；7 / "
                        "18：双喷管入口。总参数记号前缀为 0，如 T045 "
                        "表示站位 45 的总温。"
                    ),
                    (
                        "21: core fan exit; 13: bypass fan exit; 45: "
                        "HP turbine exit; 5: LP turbine exit; 7 / 18: "
                        "core / bypass nozzle entry. The prefix 0 "
                        "denotes stagnation properties; for example, "
                        "T045 is stagnation temperature at station 45."
                    ),
                )
            )
            station_frame = pd.DataFrame(
                [
                    {
                        "Station": state.label,
                        "Type": "total",
                        "T [K]": state.temperature_k,
                        "P [kPa]": state.pressure_pa / 1000,
                        "h [kJ/kg]": state.enthalpy_j_per_kg / 1000,
                    }
                    for state in result.stations
                ]
            )
            st.dataframe(
                _display_frame(station_frame),
                hide_index=True,
                use_container_width=True,
            )
            st.download_button(
                tr("下载涡扇状态点 CSV", "Download turbofan station data CSV"),
                csv_bytes(station_frame),
                "aet_fan_stations.csv",
                key="f_stations_csv",
            )
            st.latex(
                (
                    "\\eta_m\\dot m_c c_p(T_{04}-T_{045})=\\dot m_c "
                    "c_p(T_{03}-T_{021})"
                )
            )
            st.latex(
                (
                    "\\eta_m\\dot m_c c_p(T_{045}-T_{05})=\\dot m_c "
                    "c_p(T_{021}-T_{02})+\\dot m_b c_p(T_{013}-T_{02})"
                )
            )
            st.write(
                tr(
                    f"高压压气机需 {result.compressor_power_w / 1000:.2f} kW；"
                    f"内外涵风扇共需 {result.fan_power_w / 1000:.2f} kW。"
                    f"高 / 低压轴平衡残差：{result.hp_shaft_residual_w:.3e} / "
                    f"{result.lp_shaft_residual_w:.3e} W（代数一致性检查）。",
                    "HP compressor power "
                    f"{result.compressor_power_w / 1000:.2f} kW; "
                    "combined core/bypass fan power "
                    f"{result.fan_power_w / 1000:.2f} kW. "
                    "HP / LP shaft balance residuals: "
                    f"{result.hp_shaft_residual_w:.3e} / "
                    f"{result.lp_shaft_residual_w:.3e} W "
                    "(algebraic consistency check).",
                )
            )
        with st.expander(
            tr(
                "双流路的推力与效率公式",
                "Two-stream thrust and efficiency equations",
            )
        ):
            st.latex(r"\beta=\dot m_b/\dot m_c,\quad F_N=F_{Nc}+F_{Nb}")
            st.latex(
                (
                    "F_{Nk}=\\dot m_k(V_{jk}-V_0)+(p_{jk}-p_a)A_{jk},\\q"
                    "uad k\\in\\{c,b\\}"
                )
            )
            st.latex(
                (
                    "\\dot E_j=\\tfrac12\\dot m_c(V_{jc}^2-V_0^2)+\\tfrac1"
                    "2\\dot m_b(V_{jb}^2-V_0^2)"
                )
            )
            st.latex(
                (
                    "\\eta_p=\\frac{F_NV_0}{\\dot "
                    "E_j},\\quad\\eta_{th}=\\frac{\\dot E_j}{\\dot m_f "
                    "LCV},\\quad\\eta_o=\\frac{F_NV_0}{\\dot m_f LCV}"
                )
            )
            st.write(
                tr(
                    (
                        "ηp 和 ηth 的这组简式要求两股喷流都完全膨胀。"
                        "本页给定涵道比后分别计算两股喷速，不强制相等"
                        "；教材第 126 页还介绍了由目标喷速比反求涵道比"
                        "的方法。"
                    ),
                    (
                        "These expressions for ηp and ηth require "
                        "both jets to be fully expanded. Here bypass "
                        "ratio is specified and the two jet "
                        "velocities are calculated independently, not "
                        "forced equal. PDF p. 126 also describes "
                        "determining bypass ratio from a specified "
                        "jet-velocity ratio."
                    ),
                )
            )
        metrics = {
            name: value
            for name, value in asdict(result).items()
            if name
            not in ("inputs", "stations", "core_nozzle", "bypass_nozzle")
        }
        st.download_button(
            tr(
                "下载当前推力、功率与效率 CSV",
                "Download current thrust, power and efficiency CSV",
            ),
            csv_bytes(pd.DataFrame([metrics])),
            "aet_fan_metrics.csv",
            key="f_metrics_csv",
        )

    st.subheader(tr("涵道比参数研究", "Bypass-ratio parameter study"))
    st.caption(
        tr(
            (
                "固定核心流率、总压比、内外涵风扇压比、T04 "
                "和飞行条件；改变涵道比会改变总流率及低压涡轮负荷。每"
                "一点重新匹配喷管面积。这不是固定几何非设计点计算，也"
                "未计入尺寸、重量与阻力的代价。空缺代表不可行或效率公"
                "式不适用，CSV 保留原因。"
            ),
            (
                "Core mass flow, overall pressure ratio, both fan "
                "pressure ratios, T04 and flight conditions are "
                "fixed. Changing bypass ratio changes total mass flow "
                "and LP turbine load. Both nozzle areas are resized "
                "at each point. This is not fixed-geometry off-design "
                "analysis; size, weight and drag penalties are "
                "excluded. Gaps indicate infeasibility or "
                "inapplicable efficiency expressions; the CSV retains "
                "the reasons."
            ),
        )
    )
    scan = _fan_scan(inputs)
    note = tr(
        f"固定核心流率={core_mass_flow:g} kg/s、总压比="
        f"{overall_pressure_ratio:g}、外涵风扇压比={fan_pressure_ratio:g}；",
        f"Fixed core flow={core_mass_flow:g} kg/s, OPR="
        f"{overall_pressure_ratio:g}, bypass FPR={fan_pressure_ratio:g}; ",
    ) + _nozzle_labels()[nozzle_mode_label]
    _chart(
        scan,
        "Bypass ratio [-]",
        ["Net thrust [kN]", "Core net thrust [kN]", "Bypass net thrust [kN]"],
        "Turbofan thrust distribution",
        "Net thrust [kN]",
        "fan_thrust",
        note,
    )
    _chart(
        scan,
        "Bypass ratio [-]",
        ["TSFC [kg/(kN h)]"],
        "Turbofan fuel consumption",
        "TSFC [kg/(kN h)]",
        "fan_tsfc",
        note,
    )
    _chart(
        scan,
        "Bypass ratio [-]",
        [
            "Overall efficiency [%]",
            "Propulsive efficiency [%]",
            "Thermal efficiency [%]",
        ],
        "Turbofan efficiencies",
        "Efficiency [%]",
        "fan_efficiency",
        note,
    )
    _chart(
        scan,
        "Bypass ratio [-]",
        ["Core jet speed [m/s]", "Bypass jet speed [m/s]"],
        "Core and bypass jet speeds",
        "Jet speed [m/s]",
        "fan_speed",
        note,
    )
    _inputs_export(
        asdict(inputs),
        "turbofan",
        (
            "Two-spool separate-exhaust constant-cp design points; "
            "fuel mass neglected; HPT drives HPC; LPT drives both fan "
            "streams; nozzle areas resized; KE efficiency split only "
            "at matched pressures"
        ),
    )


def sources_lesson():
    st.header(
        tr(
            "06 · 教材对应、近似与校核",
            "06 · Notes, assumptions and verification",
        )
    )
    st.write(
        tr(
            (
                "页码采用 PDF 文件自然页码（1–257），不是每讲重新编号"
                "的幻灯片页码。仅记录公式与建模依据，不随项目分发教材"
                "或教材截图。"
            ),
            (
                "References use PDF file page numbers (1–257), not "
                "the slide numbers restarted for each lecture. Only "
                "equation and model references are recorded; the "
                "notes and screenshots are not redistributed with "
                "this project."
            ),
        )
    )
    st.table(
        pd.DataFrame(
            [
                [
                    tr(
                        "推力 / 推进效率 / 总效率",
                        (
                            "Thrust / propulsive efficiency / overall "
                            "efficiency"
                        ),
                    ),
                    "55–56",
                    tr(
                        "完全膨胀；燃料增质近似可切换",
                        (
                            "Fully expanded jet; optional fuel-mass "
                            "approximation"
                        ),
                    ),
                ],
                [
                    tr(
                        "总静参数与等熵关系",
                        (
                            "Stagnation/static properties and "
                            "isentropic relations"
                        ),
                    ),
                    "62–68",
                    tr(
                        "定比热理想气体，发动机参考系",
                        (
                            "Calorically perfect gas; engine-relative "
                            "reference frame"
                        ),
                    ),
                ],
                [
                    tr(
                        "堵塞与无量纲流量",
                        "Choking and non-dimensional mass flow",
                    ),
                    "69–73",
                    tr(
                        "收敛喷管；完全膨胀是匹配设计参照",
                        (
                            "Converging nozzle; fully expanded model "
                            "is a matched-design reference"
                        ),
                    ),
                ],
                [
                    tr(
                        "站位与空气循环", "Stations and the air-standard cycle"
                    ),
                    "77–84",
                    tr(
                        "站位 2、3、4、5；总温/总压",
                        (
                            "Stations 2, 3, 4, 5; stagnation "
                            "temperature/pressure"
                        ),
                    ),
                ],
                [
                    tr(
                        "部件效率与参数研究",
                        ("Component efficiencies and parameter studies"),
                    ),
                    "88–93",
                    tr(
                        "等熵效率、净功与循环效率",
                        (
                            "Isentropic efficiency, specific net work "
                            "and cycle efficiency"
                        ),
                    ),
                ],
                [
                    tr("变物性对照", "Variable-property comparison"),
                    "103",
                    tr(
                        "HEOS::Air 是空气，不是燃烧产物",
                        ("HEOS::Air represents air, not combustion products"),
                    ),
                ],
                [
                    tr(
                        "涡扇 / 涵道比 / 双轴功",
                        "Turbofan / bypass ratio / two-spool power",
                    ),
                    "116–131",
                    tr(
                        "分别排气、定比热；给定涵道比正向求解",
                        (
                            "Separate exhausts, constant cp; forward "
                            "solution at specified bypass ratio"
                        ),
                    ),
                ],
            ],
            columns=[
                tr("内容", "Topic"),
                tr("PDF 页码", "PDF pages"),
                tr("适用条件", "Conditions of applicability"),
            ],
        )
    )
    st.subheader(
        tr(
            "已核对的排版 / 公式问题",
            "Checked typographical and equation issues",
        )
    )
    st.markdown(
        tr(
            (
                "\n- 第 79 页（第 4 讲 slide 9）：总焓差前不应再乘 "
                "cp；原页红笔也划去了该项。\n- 第 89 页（slide "
                "30）：涡轮等熵效率应为 **实际输出 / "
                "等熵输出**，符号用 ηt；\n  "
                "原页上方分式与下方功公式不一致。程序采用后者对应的标"
                "准定义。\n- 第 90 页（slide 31）：代入压气机温升后，\n "
                " 效率分母应为 τ − [1 + (rᵃ − "
                "1)/ηc]，避免原页展开式括号中的符号错误。\n- 第 73 "
                "页（第 3 讲 slide 31）：固定面积、马赫数、气体性质时"
                "，\n  流率正比于 **P0/√T0**，不是倒数。\n  slide 32 "
                "的概括不用于求解收敛—扩张喷管的激波位置。\n"
            ),
            (
                "\n- PDF p. 79 (Lecture 4, slide 9): the "
                "stagnation-enthalpy difference must not be "
                "multiplied by cp again; this factor is also crossed "
                "out in red in the notes.\n- PDF p. 89 (slide 30): "
                "turbine isentropic efficiency is **actual output / "
                "isentropic output**, denoted ηt. The upper ratio "
                "conflicts with the lower work equation; the code "
                "uses the standard definition consistent with the "
                "latter.\n- PDF p. 90 (slide 31): after substituting "
                "the compressor temperature rise, the efficiency "
                "denominator is τ − [1 + (rᵃ − 1)/ηc], correcting the "
                "sign inside the expanded expression.\n- PDF p. 73 "
                "(Lecture 3, slide 31): at fixed area, Mach number "
                "and gas properties, mass flow is proportional to "
                "**P0/√T0**, not its reciprocal. The summary on slide "
                "32 is not used to determine shock position in a "
                "converging–diverging nozzle.\n"
            ),
        )
    )
    st.subheader(tr("可复算的课堂检查", "Reproducible classroom checks"))
    examples = []
    for eta in (0.9, 0.85):
        inp = CycleInputs(
            pressure_ratio=40,
            turbine_inlet_temperature_k=288.15 * 5.5,
            compressor_efficiency=eta,
            turbine_efficiency=eta,
        )
        r = solve_cycle(inp, PerfectAir())
        examples.append(
            {
                tr(
                    "讲义条件", "Notes conditions"
                ): f"r=40, T04/T02=5.5, ηc=ηt={eta}",
                tr(
                    "循环效率 [%]", "Cycle efficiency [%]"
                ): r.thermal_efficiency * 100,
            }
        )
    st.table(pd.DataFrame(examples))
    st.write(
        tr(
            f"γ=1.4 时，临界静压/总压 = {(2 / 2.4) ** 3.5:.6f}，"
            "无量纲流量峰值 ="
            f" {nondimensional_flow(1):.6f}（M=1）。",
            f"For γ=1.4, critical static/stagnation pressure ratio = "
            f"{(2 / 2.4) ** 3.5:.6f}; "
            "peak non-dimensional mass-flow function = "
            f"{nondimensional_flow(1):.6f} (M=1).",
        )
    )
    st.warning(
        tr(
            (
                "这是讲义原理的交互式实现，不是 GasTurb "
                "的替代品，也未复现教材的全部 GasTurb "
                "数值。涡喷、涡扇页使用定比热；变物性研究保留在循环页"
                "。无部件特性图、喘振裕度、冷却、真实化学或固定几何非"
                "设计点匹配。"
            ),
            (
                "This is an interactive implementation of the notes' "
                "principles, not a replacement for GasTurb, nor a "
                "reproduction of all GasTurb results in the notes. "
                "Turbojet and turbofan pages use constant specific "
                "heats; variable-property studies are on the cycle "
                "page. Component maps, surge margin, cooling, "
                "detailed chemistry and fixed-geometry off-design "
                "matching are excluded."
            ),
        )
    )
    st.write(
        tr("教材来源：", "Source: ")
        + SOURCE
        + tr(
            (
                "，Aircraft Engine Technology 2025–26，Imperial "
                "College London。"
            ),
            (", Aircraft Engine Technology 2025–26, Imperial College London."),
        )
    )
    st.markdown(
        tr(
            (
                "补充核对：[NASA 推力定义](https://www.grc.nasa.gov/ww"
                "w/k-12/airplane/specth.html)；[NASA "
                "涡轮热力学](https://www.grc.nasa.gov/www/k-12/airplan"
                "e/powtrbth.html)。"
            ),
            (
                "Additional references: [NASA specific "
                "thrust](https://www.grc.nasa.gov/www/k-12/airplane/sp"
                "ecth.html); [NASA turbine thermodynamics](https://www"
                ".grc.nasa.gov/www/k-12/airplane/powtrbth.html)."
            ),
        )
    )


def main():
    st.title(
        tr(
            "AET · 航空发动机简化模型",
            "AET · Simplified Aircraft Engine Model",
        )
    )
    st.caption(
        tr(
            "Aircraft Engine Technology · 循环与推进性能分析",
            (
                "Aircraft Engine Technology · Cycle and propulsion "
                "performance analysis"
            ),
        )
    )
    chapter_labels = dict(
        zip(CHAPTERS, CHAPTERS_EN if get_language() == "en" else CHAPTERS)
    )
    chapter = st.sidebar.radio(
        tr("教学章节", "Topics"),
        CHAPTERS,
        format_func=chapter_labels.__getitem__,
        key="aet_chapter",
    )
    st.sidebar.caption(
        tr(
            ("本模式使用教材近似；燃烧化学与变组分计算请切换至完整模型。"),
            (
                "This mode uses the notes' approximations. For "
                "combustion chemistry and variable composition, "
                "select the full model."
            ),
        )
    )
    st.sidebar.markdown(
        tr(
            (
                "**符号**：0 表示总参数；随后数字为站位。T04 是站位 4 "
                "的总温，不是 0.4。"
            ),
            (
                "**Notation**: 0 denotes stagnation properties; "
                "subsequent digits identify the station. T04 is "
                "stagnation temperature at station 4, not 0.4."
            ),
        )
    )
    (
        cycle_lesson,
        compressible_lesson,
        nozzle_lesson,
        jet_lesson,
        fan_lesson,
        sources_lesson,
    )[CHAPTERS.index(chapter)]()
