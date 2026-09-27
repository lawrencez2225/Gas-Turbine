"""Shared scientific chart definitions for Plotly and 600 dpi paper exports."""

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go

from .plot_style import (
    BLUE,
    GRID,
    INK,
    ORANGE,
    PAPER_RC,
    PLOTLY_FONT,
    PURPLE,
    TEAL,
    apply_paper_fonts,
)

COLORS = (BLUE, ORANGE, TEAL, PURPLE)
DASHES = ("solid", "dash", "dot", "dashdot")
STYLES = ("-", "--", ":", "-.")

# Display labels only: dataframe keys remain stable for calculation and export.
_CHINESE_LABELS = {
    "Pressure ratio [-]": "压比 [-]",
    "Cycle efficiency [%]": "循环效率 [%]",
    "Specific net work [kJ/kg]": "净比功 [kJ/kg]",
    "Mach number [-]": "马赫数 [-]",
    "Ratio [-]": "比值 [-]",
    "Back pressure / P07 [-]": "背压 / P07 [-]",
    "Mass flux [kg/(s m2)]": "质量通量 [kg/(s m²)]",
    "Normalized mass flow [-]": "无量纲质量流率 [-]",
    "Net thrust [kN]": "净推力 [kN]",
    "Overall efficiency [%]": "总效率 [%]",
    "Propulsive efficiency [%]": "推进效率 [%]",
    "Thermal efficiency [%]": "热效率 [%]",
    "Efficiency [%]": "效率 [%]",
    "Bypass ratio [-]": "涵道比 [-]",
    "Core net thrust [kN]": "核心净推力 [kN]",
    "Bypass net thrust [kN]": "外涵净推力 [kN]",
    "Core jet speed [m/s]": "核心喷速 [m/s]",
    "Bypass jet speed [m/s]": "外涵喷速 [m/s]",
    "Jet speed [m/s]": "喷流速度 [m/s]",
    "TSFC [kg/(kN h)]": "推力耗油率 TSFC [kg/(kN·h)]",
    "Cycle efficiency vs pressure ratio": "循环效率随压比变化",
    "Specific net work vs pressure ratio": "净比功随压比变化",
    "Stagnation-to-static ratios": "总参数与静参数之比",
    "Convergent-nozzle choking": "收敛喷管堵塞特性",
    "Non-dimensional mass-flow function": "无量纲质量流量函数",
    "Turbojet net thrust vs pressure ratio": "涡喷净推力随压比变化",
    "Turbojet overall efficiency": "涡喷总效率",
    "Turbofan thrust distribution": "涡扇推力分配",
    "Turbofan fuel consumption": "涡扇耗油率",
    "Turbofan efficiencies": "涡扇效率",
    "Core and bypass jet speeds": "核心与外涵喷流速度",
    (
        "Air-standard model; gaps indicate inadmissible positive-work cycles."
    ): "空气标准循环；空缺表示不能形成正净功循环。",
    "AET L3 | Calorically perfect air, gamma=1.4": (
        "AET 第 3 讲 | 定比热理想空气，γ=1.4"
    ),
    "AET L3 slide 31 | gamma=1.4; maximum at M=1": (
        "AET 第 3 讲 slide 31 | γ=1.4；M=1 时达到最大值"
    ),
    "Constant cp air; no cooling, bleed, fan or component maps.": (
        "定比热空气；无冷却、抽气、风扇或部件特性图。"
    ),
}


def _display_label(text: str, language: str) -> str:
    """Translate the fixed AET chart vocabulary without changing data keys."""
    if language == "en":
        return text
    if language != "zh":
        raise ValueError("language must be 'zh' or 'en'")
    for prefix, translated in (
        ("Ideal constant cp", "理想定比热"),
        ("Lossy constant cp", "非理想定比热"),
        ("Lossy variable properties", "非理想变物性"),
    ):
        if text.startswith(prefix):
            return translated + text[len(prefix) :].replace(
                " eta [%]", " 效率 [%]"
            ).replace(" work [kJ/kg]", " 净比功 [kJ/kg]")
    return _CHINESE_LABELS.get(text, text)


def _series_color(name: str, index: int) -> str:
    """Keep reference and recurring air-property series visually stable."""
    if name.startswith("Ideal constant cp"):
        return INK
    if name.startswith("Lossy constant cp"):
        return BLUE
    if name.startswith("Lossy variable properties"):
        return ORANGE
    return COLORS[index % len(COLORS)]


def interactive_lines(
    frame: pd.DataFrame,
    x: str,
    series: list[str],
    title: str,
    ylabel: str,
    note: str = "",
    *,
    language: str = "en",
) -> go.Figure:
    fig = go.Figure()
    for index, name in enumerate(series):
        fig.add_scatter(
            x=frame[x],
            y=frame[name],
            name=_display_label(name, language),
            mode="lines",
            connectgaps=False,
            line=dict(
                color=_series_color(name, index),
                dash=DASHES[index % 4],
                width=2.3,
            ),
            hovertemplate=(
                f"{_display_label(x, language)}: %{{x:.3f}}<br>"
                f"{_display_label(name, language)}: %{{y:.4g}}<extra></extra>"
            ),
        )
    fig.update_layout(
        title=_display_label(title, language),
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=460,
        font=dict(family=PLOTLY_FONT, size=14, color=INK),
        xaxis_title=_display_label(x, language),
        yaxis_title=_display_label(ylabel, language),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.04, x=0),
        margin=dict(l=65, r=20, t=100, b=95 if note else 60),
    )
    fig.update_xaxes(showline=True, linecolor=INK, gridcolor=GRID)
    fig.update_yaxes(
        showline=True, linecolor=INK, gridcolor=GRID, zeroline=True
    )
    # Retain the requested scan domain when endpoint designs are infeasible.
    if frame[x].min() < frame[x].max():
        fig.update_xaxes(range=[frame[x].min(), frame[x].max()])
    if note:
        fig.add_annotation(
            text=_display_label(note, language),
            x=0,
            y=-0.22,
            xref="paper",
            yref="paper",
            showarrow=False,
            xanchor="left",
            font=dict(size=11),
        )
    return fig


def paper_lines(
    frame: pd.DataFrame,
    x: str,
    series: list[str],
    title: str,
    ylabel: str,
    note: str = "",
    *,
    language: str = "en",
):
    with plt.rc_context(
        {
            **PAPER_RC,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.7), layout="constrained")
        for index, name in enumerate(series):
            ax.plot(
                frame[x],
                frame[name],
                label=_display_label(name, language),
                color=_series_color(name, index),
                linestyle=STYLES[index % 4],
                linewidth=1.6,
            )
        ax.set(
            xlabel=_display_label(x, language),
            ylabel=_display_label(ylabel, language),
            title=_display_label(title, language),
        )
        if frame[x].min() < frame[x].max():
            ax.set_xlim(frame[x].min(), frame[x].max())
        ax.grid(alpha=1.0, linewidth=0.6)
        ax.legend(frameon=False, fontsize=8)
        if note:
            fig.supxlabel(_display_label(note, language), fontsize=8)
        return apply_paper_fonts(fig)
