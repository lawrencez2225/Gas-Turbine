"""Interactive and publication figures built only from solved cycle data."""

from __future__ import annotations

from typing import Protocol

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.figure import Figure
from plotly.subplots import make_subplots


BLUE = "#1F5A94"
ORANGE = "#D97706"
INK = "#1F2933"
GRID = "#D9E0E7"


class _StateLike(Protocol):
    temperature_k: float
    entropy_j_per_kg_k: float


class _CycleLike(Protocol):
    def state(self, label: str) -> _StateLike: ...


def _ts_trace(result: _CycleLike, *, name: str, color: str, dash: str) -> go.Scatter:
    labels = ("1", "2", "3", "4", "1")
    states = [result.state(label) for label in labels]
    entropy_origin = result.state("1").entropy_j_per_kg_k
    relative_entropy = [
        (state.entropy_j_per_kg_k - entropy_origin) / 1_000.0 for state in states
    ]
    temperatures = [state.temperature_k for state in states]
    return go.Scatter(
        x=relative_entropy,
        y=temperatures,
        text=labels,
        customdata=labels,
        mode="lines+markers+text",
        name=name,
        line={"color": color, "width": 2.4, "dash": dash},
        marker={"size": 7, "color": "white", "line": {"color": color, "width": 1.8}},
        textposition="top center",
        hovertemplate=(
            "State %{customdata}<br>"
            "s - s1 = %{x:.4f} kJ/(kg·K)<br>"
            "T = %{y:.1f} K<extra>%{fullData.name}</extra>"
        ),
    )


def plotly_ts_diagram(actual: _CycleLike, ideal: _CycleLike) -> go.Figure:
    """Return an interactive T-s overlay from the supplied solved state points."""

    figure = go.Figure(
        data=[
            _ts_trace(actual, name="Actual", color=BLUE, dash="solid"),
            _ts_trace(ideal, name="Ideal", color=ORANGE, dash="dash"),
        ]
    )
    figure.update_layout(
        title={"text": "Brayton-cycle T-s diagram", "x": 0.02, "xanchor": "left"},
        xaxis_title="Relative entropy, s - s1 [kJ/(kg·K)]",
        yaxis_title="Temperature, T [K]",
        template="plotly_white",
        font={"family": "Arial, sans-serif", "color": INK, "size": 13},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 1.0, "xanchor": "right"},
        margin={"l": 72, "r": 28, "t": 78, "b": 64},
        hovermode="closest",
    )
    figure.update_xaxes(showline=True, linecolor=INK, gridcolor=GRID, zeroline=False)
    figure.update_yaxes(showline=True, linecolor=INK, gridcolor=GRID, zeroline=False)
    return figure

def plotly_sweep(sweep, *, selected_pressure_ratio: float | None = None) -> go.Figure:
    """Plot actual/ideal efficiency and net work from a solved one-dimensional sweep."""

    pressure_ratios = np.asarray(sweep.pressure_ratios, dtype=float)
    valid = np.asarray(sweep.valid_mask, dtype=bool)
    efficiency = np.where(
        valid, np.asarray(sweep.thermal_efficiency, dtype=float) * 100.0, np.nan
    )
    net_work = np.where(
        valid, np.asarray(sweep.net_work_kj_per_kg, dtype=float), np.nan
    )
    ideal_efficiency = (
        np.asarray(sweep.ideal_thermal_efficiency, dtype=float) * 100.0
    )
    ideal_net_work = np.asarray(sweep.ideal_net_work_kj_per_kg, dtype=float)

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=("Thermal efficiency", "Net specific work"),
    )
    series = (
        (efficiency, "Actual", BLUE, "solid", 1, True),
        (ideal_efficiency, "Ideal", ORANGE, "dash", 1, True),
        (net_work, "Actual", BLUE, "solid", 2, False),
        (ideal_net_work, "Ideal", ORANGE, "dash", 2, False),
    )
    for values, name, color, dash, row, showlegend in series:
        figure.add_trace(
            go.Scatter(
                x=pressure_ratios,
                y=values,
                name=name,
                legendgroup=name,
                showlegend=showlegend,
                mode="lines+markers" if name == "Actual" else "lines",
                line={"color": color, "width": 2.2, "dash": dash},
                marker={
                    "size": 5,
                    "symbol": "circle-open",
                    "color": color,
                },
                hovertemplate=(
                    "rp = %{x:.2f}<br>value = %{y:.3f}"
                    "<extra>%{fullData.name}</extra>"
                ),
            ),
            row=row,
            col=1,
        )
    if selected_pressure_ratio is not None:
        figure.add_vline(
            x=float(selected_pressure_ratio),
            line={"color": "#5B6573", "width": 1.2, "dash": "dot"},
            annotation_text="Selected",
            annotation_position="top right",
        )
    figure.update_yaxes(
        title_text="Thermal efficiency, \u03b7th [%]", row=1, col=1
    )
    figure.update_yaxes(
        title_text="Net specific work, wnet [kJ/kg]", row=2, col=1
    )
    figure.update_xaxes(
        title_text="Compressor pressure ratio, rp [-]",
        range=[2.0, 60.0],
        row=2,
        col=1,
    )
    figure.update_layout(
        title={
            "text": "Pressure-ratio performance sweep",
            "x": 0.02,
            "xanchor": "left",
        },
        template="plotly_white",
        font={"family": "Arial, sans-serif", "color": INK, "size": 13},
        legend={
            "orientation": "h",
            "y": 1.04,
            "yanchor": "bottom",
            "x": 1.0,
            "xanchor": "right",
        },
        margin={"l": 82, "r": 28, "t": 92, "b": 64},
        height=680,
        hovermode="x unified",
    )
    figure.update_xaxes(
        showline=True, linecolor=INK, gridcolor=GRID, zeroline=False
    )
    figure.update_yaxes(
        showline=True, linecolor=INK, gridcolor=GRID, zeroline=False
    )
    return figure


plotly_pressure_ratio_sweep = plotly_sweep

def _masked_values(values, valid_mask, *, scale: float = 1.0) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    mask = np.asarray(valid_mask, dtype=bool)
    if array.shape != mask.shape:
        raise ValueError("performance values and valid_mask must have matching shapes")
    return np.where(mask, array * scale, np.nan)


def _finite_optimum(
    values: np.ndarray,
    pressure_ratios: np.ndarray,
    temperatures: np.ndarray,
) -> tuple[float, float]:
    if not np.isfinite(values).any():
        raise ValueError("performance map contains no valid finite values")
    row, column = np.unravel_index(np.nanargmax(values), values.shape)
    return float(pressure_ratios[column]), float(temperatures[row])


def _map_marker(
    point: tuple[float, float],
    *,
    name: str,
    symbol: str,
    color: str,
    showlegend: bool,
) -> go.Scatter:
    return go.Scatter(
        x=[point[0]],
        y=[point[1]],
        mode="markers",
        name=name,
        legendgroup=name,
        showlegend=showlegend,
        marker={
            "symbol": symbol,
            "size": 12,
            "color": color,
            "line": {"color": "white", "width": 1.2},
        },
        hovertemplate=(
            "rp = %{x:.2f}<br>TIT = %{y:.1f} K"
            "<extra>%{fullData.name}</extra>"
        ),
    )


def plotly_heatmaps(
    performance_map,
    *,
    selected_point: tuple[float, float] | None = None,
) -> go.Figure:
    """Plot masked efficiency and net-work maps from a solved two-dimensional grid."""

    pressure_ratios = np.asarray(performance_map.pressure_ratios, dtype=float)
    temperatures = np.asarray(
        performance_map.turbine_inlet_temperatures_k, dtype=float
    )
    efficiency = _masked_values(
        performance_map.thermal_efficiency,
        performance_map.valid_mask,
        scale=100.0,
    )
    net_work = _masked_values(
        performance_map.net_work_kj_per_kg,
        performance_map.valid_mask,
    )
    expected_shape = (temperatures.size, pressure_ratios.size)
    if efficiency.shape != expected_shape or net_work.shape != expected_shape:
        raise ValueError(
            "performance map arrays must have shape (len(TIT), len(pressure_ratio))"
        )

    figure = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.14,
        subplot_titles=("Thermal efficiency", "Net specific work"),
    )
    contour_style = {
        "showlines": True,
        "showlabels": True,
        "labelfont": {"size": 10, "color": INK},
    }
    figure.add_trace(
        go.Contour(
            x=pressure_ratios,
            y=temperatures,
            z=efficiency,
            name="Efficiency",
            colorscale="Viridis",
            contours=contour_style,
            colorbar={"title": {"text": "%"}, "x": 0.43, "len": 0.82},
            hovertemplate=(
                "rp = %{x:.2f}<br>TIT = %{y:.1f} K"
                "<br>eta = %{z:.2f}%<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Contour(
            x=pressure_ratios,
            y=temperatures,
            z=net_work,
            name="Net work",
            colorscale="Cividis",
            contours=contour_style,
            colorbar={"title": {"text": "kJ/kg"}, "x": 1.0, "len": 0.82},
            hovertemplate=(
                "rp = %{x:.2f}<br>TIT = %{y:.1f} K"
                "<br>wnet = %{z:.2f} kJ/kg<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )

    if selected_point is not None:
        figure.add_trace(
            _map_marker(
                selected_point,
                name="Selected",
                symbol="star",
                color=INK,
                showlegend=True,
            ),
            row=1,
            col=1,
        )
        figure.add_trace(
            _map_marker(
                selected_point,
                name="Selected",
                symbol="star",
                color=INK,
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    efficiency_optimum = _finite_optimum(
        efficiency, pressure_ratios, temperatures
    )
    work_optimum = _finite_optimum(net_work, pressure_ratios, temperatures)
    figure.add_trace(
        _map_marker(
            efficiency_optimum,
            name="Optimum",
            symbol="x",
            color=ORANGE,
            showlegend=True,
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        _map_marker(
            work_optimum,
            name="Optimum",
            symbol="x",
            color=ORANGE,
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    for column in (1, 2):
        figure.update_xaxes(
            title_text="Compressor pressure ratio, rp [-]",
            range=[2.0, 60.0],
            showline=True,
            linecolor=INK,
            gridcolor=GRID,
            zeroline=False,
            row=1,
            col=column,
        )
        figure.update_yaxes(
            title_text="Turbine inlet temperature, TIT [K]",
            range=[1_000.0, 1_800.0],
            showline=True,
            linecolor=INK,
            gridcolor=GRID,
            zeroline=False,
            row=1,
            col=column,
        )
    figure.update_layout(
        title={
            "text": "Pressure-ratio and turbine-temperature performance maps",
            "x": 0.02,
            "xanchor": "left",
        },
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="#E8ECEF",
        font={"family": "Arial, sans-serif", "color": INK, "size": 12},
        legend={
            "orientation": "h",
            "y": 1.04,
            "yanchor": "bottom",
            "x": 1.0,
            "xanchor": "right",
        },
        margin={"l": 78, "r": 86, "t": 92, "b": 64},
        height=590,
    )
    return figure


plotly_performance_maps = plotly_heatmaps

def _positive_energy(value: float, name: str) -> float:
    converted = float(value) / 1_000.0
    if not np.isfinite(converted) or converted < 0.0:
        raise ValueError(f"{name} must be a non-negative finite energy")
    return converted


def plotly_energy_sankeys(result) -> go.Figure:
    """Return cycle and shaft Sankey panels from one solved cycle result."""

    heat_input = _positive_energy(result.heat_input_j_per_kg, "heat input")
    heat_rejected = _positive_energy(
        result.heat_rejected_j_per_kg, "heat rejected"
    )
    turbine_work = _positive_energy(result.turbine_work_j_per_kg, "turbine work")
    compressor_work = _positive_energy(
        result.compressor_work_j_per_kg, "compressor work"
    )
    net_work = _positive_energy(result.net_work_j_per_kg, "net work")

    cycle = go.Sankey(
        domain={"x": [0.0, 0.46], "y": [0.0, 1.0]},
        arrangement="fixed",
        node={
            "label": ["qin", "wnet", "qout"],
            "x": [0.02, 0.93, 0.93],
            "y": [0.50, 0.24, 0.76],
            "pad": 22,
            "thickness": 18,
            "color": [ORANGE, BLUE, "#A7B0BA"],
            "line": {"color": INK, "width": 0.8},
            "customdata": [heat_input, net_work, heat_rejected],
            "hovertemplate": "%{label}: %{customdata:.2f} kJ/kg<extra></extra>",
        },
        link={
            "source": [0, 0],
            "target": [1, 2],
            "value": [net_work, heat_rejected],
            "color": ["rgba(31,90,148,0.48)", "rgba(167,176,186,0.55)"],
            "hovertemplate": "%{value:.2f} kJ/kg<extra></extra>",
        },
        name="Cycle balance",
    )
    shaft = go.Sankey(
        domain={"x": [0.54, 1.0], "y": [0.0, 1.0]},
        arrangement="fixed",
        node={
            "label": ["wt", "wc", "wnet"],
            "x": [0.02, 0.93, 0.93],
            "y": [0.50, 0.76, 0.24],
            "pad": 22,
            "thickness": 18,
            "color": [ORANGE, "#A7B0BA", BLUE],
            "line": {"color": INK, "width": 0.8},
            "customdata": [turbine_work, compressor_work, net_work],
            "hovertemplate": "%{label}: %{customdata:.2f} kJ/kg<extra></extra>",
        },
        link={
            "source": [0, 0],
            "target": [1, 2],
            "value": [compressor_work, net_work],
            "color": ["rgba(167,176,186,0.55)", "rgba(31,90,148,0.48)"],
            "hovertemplate": "%{value:.2f} kJ/kg<extra></extra>",
        },
        name="Shaft balance",
    )
    figure = go.Figure(data=[cycle, shaft])
    figure.update_layout(
        title={
            "text": "Specific-energy conservation",
            "x": 0.02,
            "xanchor": "left",
        },
        annotations=[
            {
                "text": "Cycle balance: qin = wnet + qout",
                "x": 0.23,
                "y": 1.06,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"size": 14, "color": INK},
            },
            {
                "text": "Shaft balance: wt = wc + wnet",
                "x": 0.77,
                "y": 1.06,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"size": 14, "color": INK},
            },
        ],
        template="plotly_white",
        font={"family": "Arial, sans-serif", "color": INK, "size": 13},
        margin={"l": 28, "r": 28, "t": 105, "b": 32},
        height=480,
    )
    return figure


plotly_energy_sankey = plotly_energy_sankeys


_PATH_COLUMNS = frozenset(
    {
        "process",
        "state_label",
        "entropy_kj_per_kg_k",
        "temperature_k",
        "pressure_kpa",
    }
)
_PROCESS_ORDER = ("1-2", "2-3", "3-4", "4-1")
_PAPER_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.alpha": 0.9,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def _is_path_frame(value) -> bool:
    columns = getattr(value, "columns", ())
    return _PATH_COLUMNS.issubset(set(columns))


def _plotly_path_traces(frame, *, name: str, color: str, dash: str) -> list[go.Scatter]:
    entropy = np.asarray(frame["entropy_kj_per_kg_k"], dtype=float)
    entropy_origin = float(entropy[0])
    traces: list[go.Scatter] = []
    for index, process in enumerate(_PROCESS_ORDER):
        segment = frame.loc[frame["process"] == process]
        if segment.empty:
            continue
        traces.append(
            go.Scatter(
                x=np.asarray(segment["entropy_kj_per_kg_k"], dtype=float)
                - entropy_origin,
                y=np.asarray(segment["temperature_k"], dtype=float),
                customdata=np.column_stack(
                    (
                        np.asarray(segment["pressure_kpa"], dtype=float),
                        np.full(len(segment), process),
                    )
                ),
                mode="lines",
                name=name,
                legendgroup=name,
                showlegend=index == 0,
                line={"color": color, "width": 2.4, "dash": dash},
                hovertemplate=(
                    "Process %{customdata[1]}<br>"
                    "s - s1 = %{x:.4f} kJ/(kg K)<br>"
                    "T = %{y:.1f} K<br>P = %{customdata[0]:.2f} kPa"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )
    states = frame.loc[frame["state_label"] != ""].drop_duplicates("state_label")
    traces.append(
        go.Scatter(
            x=np.asarray(states["entropy_kj_per_kg_k"], dtype=float) - entropy_origin,
            y=np.asarray(states["temperature_k"], dtype=float),
            text=list(states["state_label"]),
            customdata=np.asarray(states["pressure_kpa"], dtype=float),
            mode="markers+text",
            name=f"{name} states",
            legendgroup=name,
            showlegend=False,
            marker={
                "size": 7,
                "color": "white",
                "symbol": "circle" if name == "Actual" else "square",
                "line": {"color": color, "width": 1.8},
            },
            textposition="top center",
            hovertemplate=(
                "State %{text}<br>s - s1 = %{x:.4f} kJ/(kg K)<br>"
                "T = %{y:.1f} K<br>P = %{customdata:.2f} kPa"
                "<extra>%{fullData.name}</extra>"
            ),
        )
    )
    return traces


def plotly_ts_diagram(actual, ideal) -> go.Figure:
    """Return an endpoint-consistent actual/ideal T-s overlay."""

    if _is_path_frame(actual) and _is_path_frame(ideal):
        traces = [
            *_plotly_path_traces(actual, name="Actual", color=BLUE, dash="solid"),
            *_plotly_path_traces(ideal, name="Ideal", color=ORANGE, dash="dash"),
        ]
    else:
        traces = [
            _ts_trace(actual, name="Actual", color=BLUE, dash="solid"),
            _ts_trace(ideal, name="Ideal", color=ORANGE, dash="dash"),
        ]
    figure = go.Figure(data=traces)
    figure.update_layout(
        title={"text": "Brayton-cycle T-s diagram", "x": 0.02, "xanchor": "left"},
        xaxis_title="Relative entropy, s - s1 [kJ/(kg K)]",
        yaxis_title="Temperature, T [K]",
        template="plotly_white",
        font={"family": "Arial, sans-serif", "color": INK, "size": 13},
        legend={
            "orientation": "h",
            "y": 1.02,
            "yanchor": "bottom",
            "x": 1.0,
            "xanchor": "right",
        },
        margin={"l": 72, "r": 28, "t": 78, "b": 64},
        hovermode="closest",
    )
    figure.update_xaxes(showline=True, linecolor=INK, gridcolor=GRID, zeroline=False)
    figure.update_yaxes(showline=True, linecolor=INK, gridcolor=GRID, zeroline=False)
    return figure


def _paper_subplots(*args, **kwargs):
    with plt.rc_context(_PAPER_RC):
        return plt.subplots(*args, layout="constrained", **kwargs)


def _plot_matplotlib_ts(axis, data, *, name: str, color: str, linestyle: str) -> None:
    if _is_path_frame(data):
        origin = float(data.iloc[0]["entropy_kj_per_kg_k"])
        for index, process in enumerate(_PROCESS_ORDER):
            segment = data.loc[data["process"] == process]
            if segment.empty:
                continue
            axis.plot(
                np.asarray(segment["entropy_kj_per_kg_k"], dtype=float) - origin,
                np.asarray(segment["temperature_k"], dtype=float),
                color=color,
                linestyle=linestyle,
                linewidth=1.7,
                label=name if index == 0 else None,
            )
        states = data.loc[data["state_label"] != ""].drop_duplicates("state_label")
        x_values = np.asarray(states["entropy_kj_per_kg_k"], dtype=float) - origin
        y_values = np.asarray(states["temperature_k"], dtype=float)
        axis.scatter(
            x_values,
            y_values,
            s=26,
            marker="o" if name == "Actual" else "s",
            facecolor="white",
            edgecolor=color,
            linewidth=1.1,
            zorder=4,
        )
        if name == "Actual":
            for x_value, y_value, label in zip(
                x_values, y_values, states["state_label"], strict=True
            ):
                axis.annotate(
                    str(label),
                    (x_value, y_value),
                    xytext=(4, 5),
                    textcoords="offset points",
                    color=INK,
                    fontsize=8,
                )
        return

    labels = ("1", "2", "3", "4", "1")
    states = [data.state(label) for label in labels]
    origin = states[0].entropy_j_per_kg_k
    x_values = np.array(
        [(state.entropy_j_per_kg_k - origin) / 1000.0 for state in states]
    )
    y_values = np.array([state.temperature_k for state in states])
    axis.plot(
        x_values,
        y_values,
        color=color,
        linestyle=linestyle,
        linewidth=1.7,
        marker="o" if name == "Actual" else "s",
        markersize=4.2,
        markerfacecolor="white",
        label=name,
    )


def matplotlib_ts_diagram(actual, ideal) -> Figure:
    """Create a publication-style actual/ideal T-s figure."""

    figure, axis = _paper_subplots(figsize=(6.4, 4.2))
    _plot_matplotlib_ts(axis, actual, name="Actual", color=BLUE, linestyle="-")
    _plot_matplotlib_ts(axis, ideal, name="Ideal", color=ORANGE, linestyle="--")
    axis.set_title("Variable-property Brayton cycle")
    axis.set_xlabel(r"Relative entropy, $s-s_1$ [kJ kg$^{-1}$ K$^{-1}$]")
    axis.set_ylabel(r"Temperature, $T$ [K]")
    axis.legend(loc="best")
    return figure


def matplotlib_sweep(sweep) -> Figure:
    """Create stacked publication plots for the pressure-ratio sweep."""

    pressure_ratios = np.asarray(sweep.pressure_ratios, dtype=float)
    valid = np.asarray(sweep.valid_mask, dtype=bool)
    efficiency = np.where(
        valid, np.asarray(sweep.thermal_efficiency, dtype=float) * 100.0, np.nan
    )
    work = np.where(valid, np.asarray(sweep.net_work_kj_per_kg, dtype=float), np.nan)
    ideal_efficiency = np.asarray(sweep.ideal_thermal_efficiency, dtype=float) * 100.0
    ideal_work = np.asarray(sweep.ideal_net_work_kj_per_kg, dtype=float)

    figure, axes = _paper_subplots(
        2,
        1,
        figsize=(6.8, 6.0),
        sharex=True,
        gridspec_kw={"hspace": 0.08},
    )
    axes[0].plot(pressure_ratios, efficiency, color=BLUE, linewidth=1.7, label="Actual")
    axes[0].plot(
        pressure_ratios,
        ideal_efficiency,
        color=ORANGE,
        linewidth=1.5,
        linestyle="--",
        label="Ideal",
    )
    axes[0].set_ylabel(r"Thermal efficiency, $\eta_{th}$ [%]")
    axes[0].legend(loc="best")

    axes[1].plot(pressure_ratios, work, color=BLUE, linewidth=1.7, label="Actual")
    axes[1].plot(
        pressure_ratios,
        ideal_work,
        color=ORANGE,
        linewidth=1.5,
        linestyle="--",
        label="Ideal",
    )
    if np.isfinite(work).any():
        optimum = int(np.nanargmax(work))
        axes[1].scatter(
            pressure_ratios[optimum],
            work[optimum],
            color=ORANGE,
            marker="x",
            s=40,
            linewidth=1.4,
            zorder=4,
            label="Maximum actual work",
        )
    axes[1].set_ylabel(r"Net specific work [kJ kg$^{-1}$]")
    axes[1].set_xlabel(r"Compressor pressure ratio, $\pi_c$ [-]")
    axes[1].set_xlim(2.0, 60.0)
    axes[1].legend(loc="best")
    figure.suptitle("Pressure-ratio performance sweep", fontsize=11)
    return figure


def _masked_map(values, valid_mask, *, scale: float = 1.0):
    return np.ma.masked_invalid(_masked_values(values, valid_mask, scale=scale))


def matplotlib_heatmaps(performance_map) -> Figure:
    """Create side-by-side publication performance maps."""

    pressure_ratios = np.asarray(performance_map.pressure_ratios, dtype=float)
    temperatures = np.asarray(
        performance_map.turbine_inlet_temperatures_k, dtype=float
    )
    efficiency = _masked_map(
        performance_map.thermal_efficiency,
        performance_map.valid_mask,
        scale=100.0,
    )
    work = _masked_map(
        performance_map.net_work_kj_per_kg,
        performance_map.valid_mask,
    )
    figure, axes = _paper_subplots(1, 2, figsize=(10.2, 4.25), sharey=True)
    panels = (
        (axes[0], efficiency, "viridis", "Thermal efficiency", "%"),
        (axes[1], work, "cividis", "Net specific work", r"kJ kg$^{-1}$"),
    )
    for axis, values, color_map, title, colorbar_label in panels:
        mesh = axis.pcolormesh(
            pressure_ratios,
            temperatures,
            values,
            shading="auto",
            cmap=color_map,
            rasterized=True,
        )
        figure.colorbar(mesh, ax=axis, label=colorbar_label, pad=0.02)
        if np.isfinite(values.filled(np.nan)).any():
            optimum = int(np.nanargmax(values.filled(np.nan)))
            row, column = np.unravel_index(optimum, values.shape)
            axis.scatter(
                pressure_ratios[column],
                temperatures[row],
                marker="x",
                color=ORANGE,
                s=42,
                linewidth=1.5,
                zorder=4,
            )
        axis.set_title(title)
        axis.set_xlabel(r"Pressure ratio, $\pi_c$ [-]")
        axis.set_xlim(2.0, 60.0)
        axis.set_ylim(1000.0, 1800.0)
    axes[0].set_ylabel(r"Turbine inlet temperature, $T_3$ [K]")
    figure.suptitle("Variable-property Brayton-cycle performance maps", fontsize=11)
    return figure


def matplotlib_energy_balance(result) -> Figure:
    """Create a publication-ready paired conservation balance."""

    heat_input = _positive_energy(result.heat_input_j_per_kg, "heat input")
    heat_rejected = _positive_energy(result.heat_rejected_j_per_kg, "heat rejected")
    turbine_work = _positive_energy(result.turbine_work_j_per_kg, "turbine work")
    compressor_work = _positive_energy(
        result.compressor_work_j_per_kg, "compressor work"
    )
    net_work = _positive_energy(result.net_work_j_per_kg, "net work")

    figure, axis = _paper_subplots(figsize=(7.2, 3.25))
    positions = np.array([1.0, 0.0])
    net_components = np.array([net_work, net_work])
    other_components = np.array([heat_rejected, compressor_work])
    totals = np.array([heat_input, turbine_work])
    axis.barh(
        positions,
        net_components,
        height=0.46,
        color=BLUE,
        edgecolor="white",
        label=r"$w_{net}$",
    )
    axis.barh(
        positions,
        other_components,
        left=net_components,
        height=0.46,
        color=[GRID, ORANGE],
        edgecolor="white",
        label="Rejected heat / compressor work",
    )
    axis.set_yticks(
        positions,
        labels=(
            r"Cycle: $q_{in}=w_{net}+q_{out}$",
            r"Shaft: $w_t=w_c+w_{net}$",
        ),
    )
    for position, total in zip(positions, totals, strict=True):
        axis.text(total, position, f"  {total:.1f}", va="center", color=INK)
    axis.set_xlabel(r"Specific energy [kJ kg$^{-1}$]")
    axis.set_title("Specific-energy conservation")
    axis.set_xlim(0.0, float(np.max(totals)) * 1.14)
    axis.legend(loc="lower right")
    return figure


_plotly_ts_diagram_base = plotly_ts_diagram


def plotly_ts_diagram(actual, ideal) -> go.Figure:
    """Apply the shared scientific unit convention to the T-s chart."""

    figure = _plotly_ts_diagram_base(actual, ideal)
    figure.update_xaxes(
        title_text="Relative entropy, s - s1 [kJ/(kg" + chr(183) + "K)]"
    )
    return figure


def _plotly_path_traces(frame, *, name: str, color: str, dash: str) -> list[go.Scatter]:
    """Represent one complete precomputed cycle as one interactive trace."""

    entropy = np.asarray(frame["entropy_kj_per_kg_k"], dtype=float)
    temperatures = np.asarray(frame["temperature_k"], dtype=float)
    pressures = np.asarray(frame["pressure_kpa"], dtype=float)
    processes = np.asarray(frame["process"], dtype=object)
    labels = np.asarray(frame["state_label"], dtype=object)
    return [
        go.Scatter(
            x=entropy - float(entropy[0]),
            y=temperatures,
            text=labels,
            customdata=np.column_stack((pressures, processes)),
            mode="lines+markers+text",
            name=name,
            legendgroup=name,
            line={"color": color, "width": 2.4, "dash": dash},
            marker={
                "size": [7 if str(label) else 0 for label in labels],
                "color": "white",
                "symbol": "circle" if name == "Actual" else "square",
                "line": {"color": color, "width": 1.8},
            },
            textposition="top center",
            hovertemplate=(
                "Process %{customdata[1]}<br>"
                "s - s1 = %{x:.4f} kJ/(kg K)<br>"
                "T = %{y:.1f} K<br>P = %{customdata[0]:.2f} kPa"
                "<extra>%{fullData.name}</extra>"
            ),
        )
    ]


def _plot_matplotlib_ts(axis, data, *, name: str, color: str, linestyle: str) -> None:
    """Render each actual/ideal cycle as exactly one publication line."""

    if _is_path_frame(data):
        entropy = np.asarray(data["entropy_kj_per_kg_k"], dtype=float)
        temperatures = np.asarray(data["temperature_k"], dtype=float)
        axis.plot(
            entropy - float(entropy[0]),
            temperatures,
            color=color,
            linestyle=linestyle,
            linewidth=1.7,
            label=name,
        )
        states = data.loc[data["state_label"] != ""].drop_duplicates("state_label")
        state_x = (
            np.asarray(states["entropy_kj_per_kg_k"], dtype=float) - float(entropy[0])
        )
        state_y = np.asarray(states["temperature_k"], dtype=float)
        axis.scatter(
            state_x,
            state_y,
            s=26,
            marker="o" if name == "Actual" else "s",
            facecolor="white",
            edgecolor=color,
            linewidth=1.1,
            zorder=4,
        )
        if name == "Actual":
            for x_value, y_value, label in zip(
                state_x, state_y, states["state_label"], strict=True
            ):
                axis.annotate(
                    str(label),
                    (x_value, y_value),
                    xytext=(4, 5),
                    textcoords="offset points",
                    color=INK,
                    fontsize=8,
                )
        return

    labels = ("1", "2", "3", "4", "1")
    states = [data.state(label) for label in labels]
    origin = states[0].entropy_j_per_kg_k
    x_values = np.array(
        [(state.entropy_j_per_kg_k - origin) / 1000.0 for state in states]
    )
    y_values = np.array([state.temperature_k for state in states])
    axis.plot(
        x_values,
        y_values,
        color=color,
        linestyle=linestyle,
        linewidth=1.7,
        marker="o" if name == "Actual" else "s",
        markersize=4.2,
        markerfacecolor="white",
        label=name,
    )


_matplotlib_ts_diagram_base = matplotlib_ts_diagram


def matplotlib_ts_diagram(actual, ideal) -> Figure:
    """Apply the shared scientific unit convention to the paper T-s chart."""

    figure = _matplotlib_ts_diagram_base(actual, ideal)
    figure.axes[0].set_xlabel(
        "Relative entropy, s - s1 [kJ/(kg" + chr(183) + "K)]"
    )
    return figure
