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
from .models import CycleInputs
from .paths import process_paths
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


def _paper_downloads(fig, key):
    st.pyplot(fig)
    for col, fmt in zip(st.columns(3), ("png", "svg", "pdf")):
        col.download_button(
            f"下载 {fmt.upper()}"
            + (" · 600 dpi" if fmt == "png" else " · 矢量"),
            figure_bytes(fig, fmt, dpi=600),
            f"aet_{key}.{fmt}",
            key=f"{key}_{fmt}",
        )
    plt.close(fig)


def _chart(frame, x, series, title, ylabel, key, note=""):
    st.plotly_chart(
        interactive_lines(frame, x, series, title, ylabel, note),
        use_container_width=True,
        key=f"plot_{key}",
    )
    st.download_button(
        "下载图中数据 CSV",
        csv_bytes(frame),
        f"aet_{key}.csv",
        key=f"csv_{key}",
    )
    if st.checkbox(
        "生成论文图与下载（600 dpi PNG / SVG / PDF）", key=f"paper_{key}"
    ):
        _paper_downloads(
            paper_lines(frame, x, series, title, ylabel, note), key
        )


def _inputs_export(values, key, scope):
    payload = {"source": SOURCE, "scope": scope, "inputs": values}
    st.download_button(
        "下载本次输入与模型说明 JSON",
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
    st.header("01 · 从理想循环到部件损失")
    st.caption(
        "教材：第 4 讲 Part A，PDF 第 75–93 页；变物性扩展对应第 103 页。"
    )
    st.info(
        "这是输出轴功的空气循环：2→3 压缩，3→4 等压加热，4→5 膨胀。5→2"
        " 是等效闭合放热，不代表涡喷内部有一台冷却器。"
    )
    with st.form("cycle_inputs"):
        a, b, c = st.columns(3)
        t02 = a.number_input(
            "进口总温 T02 [K]", 250.0, 330.0, 288.15, key="c_t02"
        )
        p02 = a.number_input(
            "进口总压 P02 [kPa]", 50.0, 150.0, 101.325, key="c_p02"
        )
        rp = b.slider("压气机压比 P03/P02", 2.0, 60.0, 12.0, 0.5, key="c_rp")
        t04 = b.number_input(
            "涡轮进口总温 T04 [K]", 1000.0, 1800.0, 1584.825, key="c_t04"
        )
        ec = c.slider("压气机等熵效率 ηc", 0.7, 1.0, 0.9, 0.01, key="c_ec")
        et = c.slider("涡轮等熵效率 ηt", 0.7, 1.0, 0.9, 0.01, key="c_et")
        variable = st.checkbox(
            "当前状态点与 T–s 图使用变物性空气", key="c_variable"
        )
        compare = st.checkbox(
            "压比扫描中加入变物性对照", value=True, key="c_compare"
        )
        st.form_submit_button("更新循环分析")
    inputs = CycleInputs(t02, p02 * 1000, rp, t04, ec, et)
    gas = AirProperties() if variable else PerfectAir()
    actual, ideal = solve_cycle(inputs, gas), solve_cycle(
        inputs, gas, ideal=True
    )
    st.caption(
        f"T04/T02 = {t04/t02:.3f}；定比热模式 γ=1.4、R=287 J/(kg·K)、cp=1004.5"
        " J/(kg·K)。无燃烧压降、无抽气、无燃料增质。"
    )
    if actual.valid:
        cols = st.columns(4)
        cols[0].metric("循环效率 ηcycle", f"{actual.thermal_efficiency:.2%}")
        cols[1].metric(
            "净比功 [kJ/kg]", f"{actual.net_work_j_per_kg/1000:.2f}"
        )
        cols[2].metric(
            "压气机比功 [kJ/kg]", f"{actual.compressor_work_j_per_kg/1000:.2f}"
        )
        cols[3].metric(
            "涡轮比功 [kJ/kg]", f"{actual.turbine_work_j_per_kg/1000:.2f}"
        )
        ap, ip = _cycle_paths(actual, gas), _cycle_paths(ideal, gas)
        figure = plotly_ts_diagram(ap, ip)
        figure.update_layout(
            title="Air-cycle total-temperature / entropy diagram"
        )
        figure.update_yaxes(title="Total temperature T0 [K]")
        figure.data[0].name = "Lossy air cycle"
        figure.data[1].name = "Isentropic reference"
        st.plotly_chart(figure, use_container_width=True)
        st.caption(
            "非理想压缩/膨胀线仅为连接状态点的过程示意；不能把其围成的面积当作净功。"
            "理想对照沿用当前所选物性，并不总等于定比热公式。"
        )
        if st.checkbox("生成 T–s 论文图", key="paper_ts"):
            fig = matplotlib_ts_diagram(ap, ip)
            fig.axes[0].set_ylabel("Total temperature T0 [K]")
            fig.supxlabel(
                "AET L4; non-isentropic paths are schematic. "
                + (
                    "Variable air properties."
                    if variable
                    else "Constant cp, gamma=1.4."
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
            pd.DataFrame(rows), hide_index=True, use_container_width=True
        )
        st.download_button(
            "下载状态点 CSV",
            csv_bytes(pd.DataFrame(rows)),
            "aet_cycle_stations.csv",
        )
    else:
        st.warning(
            "当前组合不能形成正净功循环（"
            + ", ".join(actual.issues)
            + "）。下面的扫描仍可使用；试着降低压比或提高 T04。"
        )
    with st.expander("展开公式与计算步骤", expanded=False):
        st.latex(
            r"a=(\gamma-1)/\gamma,\quad T_{03s}=T_{02}r^a,\quad"
            r" T_{03}=T_{02}+\frac{T_{03s}-T_{02}}{\eta_c}"
        )
        st.latex(
            r"T_{05s}=T_{04}r^{-a},\quad T_{05}=T_{04}-\eta_t(T_{04}-T_{05s})"
        )
        st.latex(
            r"w_c=h_{03}-h_{02},\quad"
            r" w_t=h_{04}-h_{05},\quad"
            r"\eta_{cycle}=\frac{w_t-w_c}{h_{04}-h_{03}}"
        )
        st.latex(
            r"\eta_{cycle,ideal}=1-r^{-a}\quad\text{(constant specific heats"
            r" only)}"
        )
        st.write(
            "前两行仅用于定比热；变物性模式按等熵状态与焓差求解。"
            "循环效率分母为传入空气的热量；只有燃料热量全部传入工质等假设成立时，"
            "才等于按燃料能量定义的热效率。"
        )
    scan = _cycle_scan(inputs, compare)
    st.subheader("压比研究 · 其余输入保持不变")
    _chart(
        scan,
        "Pressure ratio [-]",
        [c for c in scan if c.endswith("eta [%]")],
        "Cycle efficiency vs pressure ratio",
        "Cycle efficiency [%]",
        "cycle_eta",
        f"AET L4 | T02={t02:g} K, T04={t04:g} K, eta_c={ec:g}, eta_t={et:g}",
    )
    _chart(
        scan,
        "Pressure ratio [-]",
        [c for c in scan if c.endswith("work [kJ/kg]")],
        "Specific net work vs pressure ratio",
        "Specific net work [kJ/kg]",
        "cycle_work",
        "Air-standard model; gaps indicate inadmissible positive-work cycles.",
    )
    st.write(
        "课堂实验：保持 T04/T02=5.5，把 ηc、ηt 从 0.90 改为 0.85，观察压比 40"
        " 的循环效率；再比较最大净功点与最大效率点是否重合。"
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
    st.header("02 · 静态环境与发动机总参数")
    st.caption(
        "教材：第 3 讲，PDF 第 62–68、73 页。全部速度以发动机为参考系。"
    )
    a, b, c = st.columns(3)
    t = a.number_input("静温 T [K]", 180.0, 400.0, 288.15, key="flow_t")
    p = b.number_input("静压 P [kPa]", 5.0, 150.0, 101.325, key="flow_p")
    m = c.slider("马赫数 M", 0.0, 2.0, 0.8, 0.01, key="flow_m")
    t0, p0, v = total_from_static(t, p * 1000, m)
    for col, label, value in zip(
        st.columns(3),
        ("总温 T0 [K]", "总压 P0 [kPa]", "速度 V [m/s]"),
        (t0, p0 / 1000, v),
    ):
        col.metric(label, f"{value:.2f}")
    st.latex(
        r"T_0/T=1+\frac{\gamma-1}{2}M^2,\quad"
        r" P_0/P=(T_0/T)^{\gamma/(\gamma-1)},\quad V=M\sqrt{\gamma RT}"
    )
    st.write(
        "总温来自绝热、无轴功减速；总压定义还要求等熵减速。环境量是静态量，"
        "循环部件通常使用总参数。这里不是进气道激波或压力损失模型。"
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
    st.header("03 · 收敛喷管：为什么会 choke？")
    st.caption(
        "教材：第 3 讲，PDF 第 69–73 页。等熵、一维、定比热；不求解激波。"
    )
    a, b, c = st.columns(3)
    t0 = a.number_input("喷管总温 T07 [K]", 300.0, 1800.0, 900.0, key="n_t")
    p0 = b.number_input("喷管总压 P07 [kPa]", 110.0, 1500.0, 300.0, key="n_p")
    pb = c.number_input(
        "背压 / 环境压力 Pa [kPa]", 5.0, 150.0, 101.325, key="n_pb"
    )
    mass = a.number_input("设计流量 [kg/s]", 1.0, 200.0, 20.0, key="n_mass")
    try:
        result = solve_nozzle(t0, p0 * 1000, pb * 1000, mass)
    except ValueError as exc:
        st.warning(str(exc))
        result = None
    if result:
        cols = st.columns(4)
        cols[0].metric(
            "流动状态", "堵塞 · M=1" if result.choked else "未堵塞 · M<1"
        )
        cols[1].metric("出口静压 Pe [kPa]", f"{result.pressure_pa/1000:.2f}")
        cols[2].metric("出口速度 Ve [m/s]", f"{result.velocity_m_s:.2f}")
        cols[3].metric("所需出口面积 [m²]", f"{result.area_m2:.4f}")
        st.write(
            f"压力推力 = {result.pressure_thrust_n/1000:.3f} kN；临界背压 ="
            f" {result.critical_pressure_pa/1000:.2f} kPa。"
        )
    st.latex(
        r"\frac{p^*}{P_{07}}=\left(\frac{2}{\gamma+1}\right)^{\gamma/(\gamma-1)}=0.52828\quad(\gamma=1.4)"
    )
    st.write(
        "堵塞不是‘堵住不流动’，而是喉部达到声速。固定总温、总压和面积后，"
        "继续降低背压不能再提高质量流率。收敛喷管出口就是喉部，出口 M"
        " 不会超过 1。"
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
        f"AET L3 | Fixed T07={t0:g} K, P07={p0:g} kPa; isentropic air",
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
        "这里的面积由给定设计流量反算，不是已知几何发动机的非设计点匹配。"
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
    st.header("04 · 从循环到基础涡喷推进")
    st.caption(
        "教材：第 2 讲 PDF 第 55–56 页；"
        "第 3 讲总静参数与喷管；第 4 讲部件效率。"
    )
    st.info(
        "与轴功循环不同：涡轮只取出驱动压气机所需的功，不能先膨胀回环境压力，"
        "再给喷管虚构一份能量。"
    )
    with st.form("jet_inputs"):
        a, b, c = st.columns(3)
        ta = a.number_input(
            "环境静温 Ta [K]", 180.0, 330.0, 288.15, key="j_ta"
        )
        pa = a.number_input(
            "环境静压 Pa [kPa]", 5.0, 120.0, 101.325, key="j_pa"
        )
        mach = a.slider("飞行马赫数 M0", 0.0, 1.5, 0.8, 0.01, key="j_mach")
        ma = b.number_input(
            "空气质量流率 [kg/s]", 1.0, 200.0, 20.0, key="j_ma"
        )
        rp = b.slider("压气机压比", 2.0, 60.0, 12.0, 0.5, key="j_rp")
        t04 = b.number_input("T04 [K]", 1000.0, 1800.0, 1450.0, key="j_t04")
        ec = c.slider("压气机等熵效率", 0.7, 1.0, 0.85, 0.01, key="j_ec")
        et = c.slider("涡轮等熵效率", 0.7, 1.0, 0.9, 0.01, key="j_et")
        nozzle = c.selectbox(
            "喷管模型",
            ["理想完全膨胀（面积随设计点匹配）", "收敛喷管（可堵塞）"],
            key="j_nozzle",
        )
        with st.expander("损失与燃料近似"):
            d, e, f = st.columns(3)
            intake = d.slider(
                "进气总压恢复系数", 0.9, 1.0, 0.99, 0.01, key="j_intake"
            )
            burner = e.slider(
                "燃烧室总压恢复系数", 0.9, 1.0, 0.97, 0.01, key="j_burner"
            )
            duct = f.slider(
                "尾管总压恢复系数", 0.9, 1.0, 0.98, 0.01, key="j_duct"
            )
            mech = d.slider("轴机械效率", 0.95, 1.0, 0.99, 0.01, key="j_mech")
            burn_eff = e.slider(
                "燃烧效率", 0.9, 1.0, 0.99, 0.01, key="j_burn_eff"
            )
            lhv = f.number_input(
                "燃料低热值 [MJ/kg]", 40.0, 50.0, 43.0, key="j_lhv"
            )
            fuel_mass = st.checkbox(
                "计入燃料增质（仍保持同一 cp，不计算燃烧化学）",
                key="j_fuel_mass",
            )
        st.form_submit_button("更新涡喷分析")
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
        "固定 cp=1004.5 J/(kg·K)、γ=1.4；稳态一维、单轴、无外部轴负载、"
        "无冷却/抽气/风扇/加力/安装阻力。输入环境量不自动对应某一海拔。"
    )
    try:
        r = solve_turbojet(inputs)
    except ValueError as exc:
        st.warning(str(exc))
        r = None
    if r:
        cols = st.columns(4)
        cols[0].metric("净推力 FN [kN]", f"{r.net_thrust_n/1000:.3f}")
        cols[1].metric("总推力 FG [kN]", f"{r.gross_thrust_n/1000:.3f}")
        cols[2].metric("压力推力 [kN]", f"{r.pressure_thrust_n/1000:.3f}")
        cols[3].metric(
            "TSFC [kg/(kN·h)]",
            (
                "不适用"
                if r.tsfc_kg_n_s is None
                else f"{r.tsfc_kg_n_s*3.6e6:.2f}"
            ),
        )
        cols = st.columns(3)
        for col, label, val in zip(
            cols,
            ("推进效率 ηp", "喷流热效率 ηth", "总效率 ηo"),
            (
                r.propulsive_efficiency,
                r.thermal_efficiency,
                r.overall_efficiency,
            ),
        ):
            col.metric(label, "不适用" if val is None else f"{val:.2%}")
        if r.net_thrust_n <= 0:
            st.warning(
                "此组合净推力不为正；保留推力结果用于教学，"
                "但不报告 TSFC 和推进效率。"
            )
        elif r.propulsive_efficiency is None and r.pressure_thrust_n > 1e-6:
            st.warning(
                "出口欠膨胀，存在压力推力。教材仅基于喷流动能的 ηp、ηth"
                " 简式在此不直接报告；净推力和 ηo=FN·V0/(燃料流率×低热值)"
                " 仍计算。切换完全膨胀模型可研究效率分解。"
            )
        elif r.propulsive_efficiency is None:
            st.warning(
                "此工况超出教材简单喷流动能效率分解的适用范围：计入燃料增质、"
                "且喷速接近飞行速度时，遗漏携带燃料动能的近似可能给出超过 100%"
                " 的比值，因此不报告 ηp、ηth，也不强行截断为 100%。"
                "净推力与总效率仍显示。可取消燃料增质，回到教材的基本近似。"
            )
        if mach == 0:
            st.caption(
                "静止试车 V0=0：可以有推力，但对飞机的推进功 FN·V0 为零，"
                "推进/总效率因此为零（满足适用条件时）。"
            )
        st.write(
            f"喷口 Me={r.nozzle.mach:.3f}，Pe={r.nozzle.pressure_pa/1000:.2f}"
            f" kPa，Ve={r.nozzle.velocity_m_s:.1f} m/s；所需出口面积"
            f" {r.nozzle.area_m2:.4f} m²。"
        )
        st.write(
            f"空气流率 {ma:.3f} kg/s，燃料流率 {r.fuel_mass_flow_kg_s:.4f}"
            f" kg/s，模型排气流率 {r.exhaust_mass_flow_kg_s:.4f}"
            f" kg/s；冲压阻力 {r.ram_drag_n/1000:.3f} kN。"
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
            pd.DataFrame(station_rows),
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            "下载涡喷状态点 CSV",
            csv_bytes(pd.DataFrame(station_rows)),
            "aet_jet_stations.csv",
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
            "下载当前推力与效率 CSV", csv_bytes(summary), "aet_jet_metrics.csv"
        )
        with st.expander("推力、效率与轴功：逐步解释", expanded=True):
            st.latex(
                r"F_N=\underbrace{\dot m_e V_e-\dot m_a V_0}_{\text{net"
                r" momentum thrust}}+\underbrace{(p_e-p_a)A_e}_{\text{pressure"
                r" thrust}}"
            )
            st.latex(r"F_G=\dot m_eV_e+(p_e-p_a)A_e,\quad F_N=F_G-\dot m_aV_0")
            st.latex(
                r"\eta_m\dot m_e c_p(T_{04}-T_{05})=\dot m_a"
                r" c_p(T_{03}-T_{02})"
            )
            st.write(
                f"压气机需 {r.compressor_power_w/1000:.2f} kW；涡轮取出"
                f" {r.turbine_power_w/1000:.2f} kW；机械效率后平衡残差"
                f" {r.shaft_residual_w:.3e} W（代数自洽检查，不是实测精度）。"
            )
            st.latex(
                r"\dot E_j=\tfrac12(\dot m_eV_e^2-\dot"
                r" m_aV_0^2),\quad\eta_p=F_NV_0/\dot E_j,\quad\eta_{th}=\dot"
                r" E_j/(\dot m_f LCV)"
            )
            st.latex(
                r"\eta_o=\frac{F_NV_0}{\dot m_f"
                r" LCV}=\eta_p\eta_{th}\quad(p_e=p_a)"
            )
            st.write(
                "忽略燃料增质且完全膨胀时，ηp=2V0/(V0+Ve)。"
                "‘动量/压力’是推力来源的分解；‘总/净’区别是是否扣除了入口动量，"
                "二者不是同一组概念。"
            )
    scan = _jet_scan(inputs)
    st.subheader("设计点参数研究")
    st.caption(
        "每个压比点都会重新设计所需喷管面积；这不是同一台固定几何发动机的非设计点性能图。"
        "空缺表示该组合不可行，CSV 保留原因。"
    )
    _chart(
        scan,
        "Pressure ratio [-]",
        ["Net thrust [kN]"],
        "Turbojet net thrust vs pressure ratio",
        "Net thrust [kN]",
        "jet_thrust",
        f"Design-point sizing | M0={mach:g}, T04={t04:g} K, air flow={ma:g}"
        f" kg/s | {inputs.nozzle_mode}",
    )
    _chart(
        scan,
        "Pressure ratio [-]",
        ["Overall efficiency [%]"],
        "Turbojet overall efficiency",
        "Overall efficiency [%]",
        "jet_efficiency",
        "Constant cp air; no cooling, bleed, fan or component maps.",
    )
    _inputs_export(
        asdict(inputs),
        "turbojet",
        "Single-spool constant-cp design-point model; pressure thrust"
        " retained; KE efficiency split only at matched exit pressure",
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
                            "Nonpositive net thrust; TSFC/efficiencies"
                            " withheld"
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
    st.header("05 · 基础涡扇推进")
    st.caption("教材第 6 讲 · 内外涵分别排气 · 双轴轴功平衡")
    st.markdown(
        "**核心流**：进气道 → 内涵风扇 → 高压压气机 → 燃烧室 → "
        "高压涡轮 → 低压涡轮 → 核心喷管  \n"
        "**外涵流**：进气道 → 外涵风扇 → 外涵喷管"
    )
    with st.form("fan_design"):
        left, middle, right = st.columns(3)
        ambient_temperature = left.number_input(
            "环境静温 Ta [K]", 150.0, 450.0, 228.0, key="f_ta"
        )
        ambient_pressure_kpa = middle.number_input(
            "环境静压 Pa [kPa]", 1.0, 200.0, 30.0, key="f_pa"
        )
        flight_mach = right.number_input(
            "飞行马赫数 M0", 0.0, 2.0, 0.8, 0.05, key="f_mach"
        )
        core_mass_flow = left.number_input(
            "核心空气流率 [kg/s]", 0.1, 1000.0, 20.0, key="f_mc"
        )
        bypass_ratio = middle.slider(
            "涵道比 β = 外涵 / 核心流率",
            0.0,
            20.0,
            6.0,
            0.1,
            key="f_bpr",
        )
        turbine_inlet_temperature = right.number_input(
            "燃烧室出口总温 T04 [K]",
            600.0,
            2200.0,
            1450.0,
            key="f_t04",
        )
        overall_pressure_ratio = left.slider(
            "总压比 P03/P02（含内涵风扇）",
            2.0,
            60.0,
            30.0,
            0.5,
            key="f_opr",
        )
        fan_pressure_ratio = middle.slider(
            "外涵风扇压比 P013/P02",
            1.0,
            3.0,
            1.5,
            0.05,
            key="f_fpr",
        )
        nozzle_mode_label = right.selectbox(
            "两股喷流的喷管模型",
            ["理想完全膨胀（面积随设计点匹配）", "收敛喷管（可堵塞）"],
            key="f_nozzle",
        )
        with st.expander("部件效率、损失与内涵风扇设置"):
            left, middle, right = st.columns(3)
            core_fan_setting = left.number_input(
                "内涵风扇压比（0 = 沿用外涵）",
                0.0,
                10.0,
                0.0,
                0.1,
                key="f_inner_fpr",
                help="教材中内外涵风扇压比可以不同。非零值必须 ≥ 1。",
            )
            fan_efficiency = middle.slider(
                "风扇等熵效率 ηf", 0.5, 1.0, 0.90, key="f_ef"
            )
            compressor_efficiency = right.slider(
                "高压压气机等熵效率 ηc", 0.5, 1.0, 0.85, key="f_ec"
            )
            hp_turbine_efficiency = left.slider(
                "高压涡轮等熵效率", 0.5, 1.0, 0.90, key="f_eth"
            )
            lp_turbine_efficiency = middle.slider(
                "低压涡轮等熵效率", 0.5, 1.0, 0.90, key="f_etl"
            )
            mechanical_efficiency = right.slider(
                "每根轴的机械效率 ηm", 0.8, 1.0, 0.99, key="f_em"
            )
            intake_recovery = left.slider(
                "进气道总压恢复系数", 0.8, 1.0, 0.99, key="f_si"
            )
            combustor_recovery = middle.slider(
                "燃烧室总压恢复系数", 0.8, 1.0, 0.97, key="f_sb"
            )
            combustion_efficiency = right.slider(
                "燃烧效率 ηb", 0.8, 1.0, 0.99, key="f_eb"
            )
            core_duct_recovery = left.slider(
                "核心尾管总压恢复系数", 0.8, 1.0, 0.98, key="f_sc"
            )
            bypass_duct_recovery = middle.slider(
                "外涵管道总压恢复系数", 0.8, 1.0, 0.98, key="f_sby"
            )
            fuel_lhv_mj_kg = right.number_input(
                "燃料低热值 [MJ/kg]", 10.0, 60.0, 43.0, key="f_lhv"
            )
        st.form_submit_button("计算涡扇设计点", type="primary")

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
        "固定 cp=1004.5 J/(kg·K)、γ=1.4；燃料供热但忽略其增质。"
        "无冷却、抽气、增压级、混合器或安装阻力。环境输入不自动对应海拔。"
    )
    st.write(
        "高压压气机压比 = 总压比 / 内涵风扇压比 = "
        f"{overall_pressure_ratio / inputs.core_fan_pressure_ratio:.3f}。"
    )
    try:
        result = solve_turbofan(inputs)
    except ValueError as exc:
        st.warning(str(exc))
        result = None

    if result is not None:
        cols = st.columns(4)
        for col, label, thrust in zip(
            cols[:3],
            ("净推力 FN [kN]", "核心净推力 [kN]", "外涵净推力 [kN]"),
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
                "不适用"
                if result.tsfc_kg_n_s is None
                else f"{result.tsfc_kg_n_s * 3.6e6:.2f}"
            ),
        )
        for col, label, efficiency in zip(
            st.columns(3),
            ("推进效率 ηp", "喷流热效率 ηth", "总效率 ηo"),
            (
                result.propulsive_efficiency,
                result.thermal_efficiency,
                result.overall_efficiency,
            ),
        ):
            col.metric(
                label, "不适用" if efficiency is None else f"{efficiency:.2%}"
            )
        if result.net_thrust_n <= 0:
            st.warning("净推力不为正：保留推力分量，不报告 TSFC 和效率。")
        elif result.propulsive_efficiency is None:
            st.warning(
                "至少一股喷流欠膨胀，存在压力推力。"
                "保留净推力和总效率，不报告仅基于喷流动能的 ηp、ηth。"
            )
        if flight_mach == 0:
            st.caption("静止试车的推进功 FN·V0 为零；有推力不等于有推进功。")
        st.write(
            f"总空气流率 {result.total_mass_flow_kg_s:.2f} kg/s；"
            f"燃料流率 {result.fuel_mass_flow_kg_s:.4f} kg/s；"
            f"总推力 {result.gross_thrust_n / 1000:.3f} kN − "
            f"冲压阻力 {result.ram_drag_n / 1000:.3f} kN = 净推力。"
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
        st.dataframe(nozzle_frame, hide_index=True, use_container_width=True)
        st.download_button(
            "下载双喷管结果 CSV",
            csv_bytes(nozzle_frame),
            "aet_fan_nozzles.csv",
            key="f_nozzle_csv",
        )
        with st.expander("总参数站位与双轴功平衡", expanded=True):
            st.caption(
                "21：内涵风扇出口；13：外涵风扇出口；"
                "45：高压涡轮出口；5：低压涡轮出口；7 / 18：双喷管入口。"
                "总参数记号前缀为 0，如 T045 表示站位 45 的总温。"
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
                station_frame, hide_index=True, use_container_width=True
            )
            st.download_button(
                "下载涡扇状态点 CSV",
                csv_bytes(station_frame),
                "aet_fan_stations.csv",
                key="f_stations_csv",
            )
            st.latex(
                r"\eta_m\dot m_c c_p(T_{04}-T_{045})"
                r"=\dot m_c c_p(T_{03}-T_{021})"
            )
            st.latex(
                r"\eta_m\dot m_c c_p(T_{045}-T_{05})="
                r"\dot m_c c_p(T_{021}-T_{02})+"
                r"\dot m_b c_p(T_{013}-T_{02})"
            )
            st.write(
                f"高压压气机需 {result.compressor_power_w / 1000:.2f} kW；"
                f"内外涵风扇共需 {result.fan_power_w / 1000:.2f} kW。"
                f"高 / 低压轴平衡残差：{result.hp_shaft_residual_w:.3e} / "
                f"{result.lp_shaft_residual_w:.3e} W（代数一致性检查）。"
            )
        with st.expander("双流路的推力与效率公式"):
            st.latex(r"\beta=\dot m_b/\dot m_c,\quad F_N=F_{Nc}+F_{Nb}")
            st.latex(
                r"F_{Nk}=\dot m_k(V_{jk}-V_0)+(p_{jk}-p_a)A_{jk},"
                r"\quad k\in\{c,b\}"
            )
            st.latex(
                r"\dot E_j=\tfrac12\dot m_c(V_{jc}^2-V_0^2)"
                r"+\tfrac12\dot m_b(V_{jb}^2-V_0^2)"
            )
            st.latex(
                r"\eta_p=\frac{F_NV_0}{\dot E_j},\quad"
                r"\eta_{th}=\frac{\dot E_j}{\dot m_f LCV},\quad"
                r"\eta_o=\frac{F_NV_0}{\dot m_f LCV}"
            )
            st.write(
                "ηp 和 ηth 的这组简式要求两股喷流都完全膨胀。"
                "本页给定涵道比后分别计算两股喷速，不强制相等；"
                "教材第 126 页还介绍了由目标喷速比反求涵道比的方法。"
            )
        metrics = {
            name: value
            for name, value in asdict(result).items()
            if name
            not in ("inputs", "stations", "core_nozzle", "bypass_nozzle")
        }
        st.download_button(
            "下载当前推力、功率与效率 CSV",
            csv_bytes(pd.DataFrame([metrics])),
            "aet_fan_metrics.csv",
            key="f_metrics_csv",
        )

    st.subheader("涵道比参数研究")
    st.caption(
        "固定核心流率、总压比、内外涵风扇压比、T04 和飞行条件；"
        "改变涵道比会改变总流率及低压涡轮负荷。每一点重新匹配喷管面积。"
        "这不是固定几何非设计点计算，也未计入尺寸、重量与阻力的代价。"
        "空缺代表不可行或效率公式不适用，CSV 保留原因。"
    )
    scan = _fan_scan(inputs)
    note = (
        f"Fixed core flow={core_mass_flow:g} kg/s, OPR="
        f"{overall_pressure_ratio:g}, outer FPR={fan_pressure_ratio:g}; "
        f"{inputs.nozzle_mode}"
    )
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
        "Two-spool separate-exhaust constant-cp design points; fuel mass "
        "neglected; HPT drives HPC; LPT drives both fan streams; "
        "nozzle areas resized; KE efficiency split only at matched pressures",
    )


def sources_lesson():
    st.header("06 · 教材对应、近似与校核")
    st.write(
        "页码采用 PDF 文件自然页码（1–257），不是每讲重新编号的幻灯片页码。"
        "仅记录公式与建模依据，不随项目分发教材或教材截图。"
    )
    st.table(
        pd.DataFrame(
            [
                [
                    "推力 / 推进效率 / 总效率",
                    "55–56",
                    "完全膨胀；燃料增质近似可切换",
                ],
                [
                    "总静参数与等熵关系",
                    "62–68",
                    "定比热理想气体，发动机参考系",
                ],
                [
                    "堵塞与无量纲流量",
                    "69–73",
                    "收敛喷管；完全膨胀是匹配设计参照",
                ],
                ["站位与空气循环", "77–84", "站位 2、3、4、5；总温/总压"],
                ["部件效率与参数研究", "88–93", "等熵效率、净功与循环效率"],
                ["变物性对照", "103", "HEOS::Air 是空气，不是燃烧产物"],
                [
                    "涡扇 / 涵道比 / 双轴功",
                    "116–131",
                    "分别排气、定比热；给定涵道比正向求解",
                ],
            ],
            columns=["内容", "PDF 页码", "适用条件"],
        )
    )
    st.subheader("已核对的排版 / 公式问题")
    st.markdown(
        """
- 第 79 页（第 4 讲 slide 9）：总焓差前不应再乘 cp；原页红笔也划去了该项。
- 第 89 页（slide 30）：涡轮等熵效率应为 **实际输出 / 等熵输出**，符号用 ηt；
  原页上方分式与下方功公式不一致。程序采用后者对应的标准定义。
- 第 90 页（slide 31）：代入压气机温升后，
  效率分母应为 τ − [1 + (rᵃ − 1)/ηc]，避免原页展开式括号中的符号错误。
- 第 73 页（第 3 讲 slide 31）：固定面积、马赫数、气体性质时，
  流率正比于 **P0/√T0**，不是倒数。
  slide 32 的概括不用于求解收敛—扩张喷管的激波位置。
"""
    )
    st.subheader("可复算的课堂检查")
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
                "讲义条件": f"r=40, T04/T02=5.5, ηc=ηt={eta}",
                "循环效率 [%]": r.thermal_efficiency * 100,
            }
        )
    st.table(pd.DataFrame(examples))
    st.write(
        f"γ=1.4 时，临界静压/总压 = {(2/2.4)**3.5:.6f}，无量纲流量峰值 ="
        f" {nondimensional_flow(1):.6f}（M=1）。"
    )
    st.warning(
        "这是讲义原理的交互式实现，不是 GasTurb 的替代品，也未复现教材的全部"
        " GasTurb 数值。涡喷、涡扇页使用定比热；变物性研究保留在循环页。"
        "无部件特性图、喘振裕度、冷却、真实化学或固定几何非设计点匹配。"
    )
    st.write(
        "教材来源："
        + SOURCE
        + "，Aircraft Engine Technology 2025–26，Imperial College London。"
    )
    st.markdown(
        "补充核对：[NASA"
        " 推力定义](https://www.grc.nasa.gov/www/k-12/airplane/specth.html)；[NASA"
        " 涡轮热力学](https://www.grc.nasa.gov/www/k-12/airplane/powtrbth.html)。"
    )


def main():
    st.title("AET · 航空发动机简化模型")
    st.caption("Aircraft Engine Technology · 循环与推进性能分析")
    chapter = st.sidebar.radio("教学章节", CHAPTERS, key="aet_chapter")
    st.sidebar.caption(
        "本模式使用教材近似；燃烧化学与变组分计算请切换至完整模型。"
    )
    st.sidebar.markdown(
        "**符号**：0 表示总参数；随后数字为站位。"
        "T04 是站位 4 的总温，不是 0.4。"
    )
    (
        cycle_lesson,
        compressible_lesson,
        nozzle_lesson,
        jet_lesson,
        fan_lesson,
        sources_lesson,
    )[CHAPTERS.index(chapter)]()
