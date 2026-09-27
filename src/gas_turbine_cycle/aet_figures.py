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
)

COLORS = (BLUE, ORANGE, TEAL, PURPLE)
DASHES = ("solid", "dash", "dot", "dashdot")
STYLES = ("-", "--", ":", "-.")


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
) -> go.Figure:
    fig = go.Figure()
    for index, name in enumerate(series):
        fig.add_scatter(
            x=frame[x],
            y=frame[name],
            name=name,
            mode="lines",
            connectgaps=False,
            line=dict(
                color=_series_color(name, index),
                dash=DASHES[index % 4],
                width=2.3,
            ),
            hovertemplate=(
                f"{x}: %{{x:.3f}}<br>{name}: %{{y:.4g}}<extra></extra>"
            ),
        )
    fig.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=460,
        font=dict(family=PLOTLY_FONT, size=14, color=INK),
        xaxis_title=x,
        yaxis_title=ylabel,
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
            text=note,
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
                label=name,
                color=_series_color(name, index),
                linestyle=STYLES[index % 4],
                linewidth=1.6,
            )
        ax.set(xlabel=x, ylabel=ylabel, title=title)
        if frame[x].min() < frame[x].max():
            ax.set_xlim(frame[x].min(), frame[x].max())
        ax.grid(alpha=1.0, linewidth=0.6)
        ax.legend(frameon=False, fontsize=8)
        if note:
            fig.supxlabel(note, fontsize=8)
        return fig
