"""Scientific figures built exclusively from solved turbofan result data."""

from __future__ import annotations

from math import isfinite
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

from .turbofan_models import (
    STATION_ORDER,
    CombustionResult,
    FiniteRateResult,
    SpoolBalance,
    TurbofanMapData,
    TurbofanResult,
)

BLUE = "#1F5A94"
ORANGE = "#D97706"
TEAL = "#0F766E"
RED = "#B42318"
INK = "#1F2933"
GRID = "#D9E0E7"
NEUTRAL = "#8A96A3"

_NOX_FAMILY = frozenset({"NO", "NO2", "N2O", "NOX"})
_MAJOR_SPECIES_THRESHOLD = 1.0e-3
_CORE_STATION_PATH = ("0", "2", "13", "25", "3", "4", "45", "5", "7", "8")
_BYPASS_STATION_PATH = ("13", "17", "18")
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

_MAP_METRICS = {
    "net_thrust_kn": ("Net thrust", "kN", "Viridis"),
    "specific_thrust_n_per_kg_s": (
        "Specific thrust",
        "N/(kg/s)",
        "Cividis",
    ),
    "tsfc_kg_per_kn_h": ("TSFC", "kg/(kN h)", "Magma_r"),
}

_AXIS_LABELS = {
    "fan_pressure_ratio": "Fan pressure ratio, pi_f [-]",
    "bypass_ratio": "Bypass ratio, BPR [-]",
    "overall_pressure_ratio": "Overall pressure ratio, OPR [-]",
    "turbine_inlet_temperature_k": "Turbine inlet temperature, TIT [K]",
    "flight_mach": "Flight Mach number, M0 [-]",
    "altitude_m": "Altitude, h [m]",
}


def _require_fields(result: TurbofanResult, *names: str) -> None:
    missing = [name for name in names if getattr(result, name, None) is None]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(
            f"complete turbofan result required; missing: {joined}"
        )


def _ordered_stations(result: TurbofanResult):
    missing = [
        label for label in STATION_ORDER if label not in result.stations
    ]
    if missing:
        raise ValueError(
            "complete station set required; missing: " + ", ".join(missing)
        )
    return tuple(result.stations[label] for label in STATION_ORDER)


def _style_plotly(
    figure: go.Figure, title: str, *, height: int = 500
) -> go.Figure:
    figure.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left"},
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"family": "Arial, sans-serif", "color": INK, "size": 13},
        legend={
            "orientation": "h",
            "y": 1.03,
            "yanchor": "bottom",
            "x": 1.0,
            "xanchor": "right",
        },
        margin={"l": 76, "r": 60, "t": 92, "b": 68},
        height=height,
        hovermode="closest",
    )
    figure.update_xaxes(
        showline=True,
        linecolor=INK,
        gridcolor=GRID,
        zeroline=False,
    )
    figure.update_yaxes(
        showline=True,
        linecolor=INK,
        gridcolor=GRID,
        zeroline=False,
    )
    return figure


def _paper_subplots(*args, **kwargs):
    with plt.rc_context(_PAPER_RC):
        return plt.subplots(*args, layout="constrained", **kwargs)


def plotly_station_conditions(result: TurbofanResult) -> go.Figure:
    """Plot solved station temperature and pressure in the standard order."""
    stations = _ordered_stations(result)
    labels = list(STATION_ORDER)
    kinds = [station.kind for station in stations]
    temperatures = [station.temperature_k for station in stations]
    pressures_kpa = [station.pressure_pa / 1_000.0 for station in stations]
    custom = list(zip(kinds, pressures_kpa, strict=True))
    by_label = dict(zip(labels, stations, strict=True))

    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Scatter(
            x=labels,
            y=temperatures,
            customdata=custom,
            mode="markers",
            name="Temperature",
            marker={"size": 7, "symbol": "circle-open", "color": BLUE},
            hovertemplate=(
                "Station %{x} (%{customdata[0]})<br>"
                "T = %{y:.1f} K<br>p = %{customdata[1]:.2f} kPa"
                "<extra></extra>"
            ),
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=labels,
            y=pressures_kpa,
            customdata=kinds,
            mode="markers",
            name="Pressure",
            marker={"size": 7, "symbol": "square-open", "color": ORANGE},
            hovertemplate=(
                "Station %{x} (%{customdata})<br>p = %{y:.2f} kPa"
                "<extra></extra>"
            ),
        ),
        secondary_y=True,
    )
    for path_name, path, dash in (
        ("Core flow path", _CORE_STATION_PATH, "solid"),
        ("Bypass flow path", _BYPASS_STATION_PATH, "dash"),
    ):
        path_stations = [by_label[label] for label in path]
        figure.add_trace(
            go.Scatter(
                x=path,
                y=[station.temperature_k for station in path_stations],
                mode="lines",
                name=path_name,
                line={"color": BLUE, "width": 2.2, "dash": dash},
                hoverinfo="skip",
            ),
            secondary_y=False,
        )
        figure.add_trace(
            go.Scatter(
                x=path,
                y=[station.pressure_pa / 1_000.0 for station in path_stations],
                mode="lines",
                name=path_name,
                legendgroup=path_name,
                showlegend=False,
                line={"color": ORANGE, "width": 2.0, "dash": dash},
                hoverinfo="skip",
            ),
            secondary_y=True,
        )
    figure.update_xaxes(
        title_text="Standard flow station",
        categoryorder="array",
        categoryarray=labels,
    )
    figure.update_yaxes(
        title_text="Station temperature, T or Tt [K]",
        secondary_y=False,
    )
    figure.update_yaxes(
        title_text="Station pressure, p or Pt [kPa]",
        type="log",
        secondary_y=True,
    )
    return _style_plotly(figure, "Turbofan station conditions", height=540)


def plotly_thrust_waterfall(result: TurbofanResult) -> go.Figure:
    """Show the additive thrust ledger and its exact net-thrust total."""
    _require_fields(result, "core_nozzle", "bypass_nozzle", "thrust")
    values_kn = (
        result.core_nozzle.gross_momentum_thrust_n / 1_000.0,
        result.bypass_nozzle.gross_momentum_thrust_n / 1_000.0,
        result.thrust.pressure_thrust_n / 1_000.0,
        -result.thrust.ram_drag_n / 1_000.0,
        result.thrust.net_thrust_n / 1_000.0,
    )
    figure = go.Figure(
        go.Waterfall(
            x=(
                "Core momentum",
                "Bypass momentum",
                "Pressure thrust",
                "Ram drag",
                "Net thrust",
            ),
            y=values_kn,
            measure=("relative", "relative", "relative", "relative", "total"),
            text=[f"{value:+.2f}" for value in values_kn[:-1]]
            + [f"{values_kn[-1]:.2f}"],
            textposition="outside",
            connector={"line": {"color": NEUTRAL, "width": 1.0}},
            increasing={"marker": {"color": BLUE}},
            decreasing={"marker": {"color": NEUTRAL}},
            totals={"marker": {"color": ORANGE}},
            hovertemplate="%{x}<br>%{y:.3f} kN<extra></extra>",
        )
    )
    figure.update_yaxes(title_text="Thrust contribution [kN]")
    figure.update_layout(showlegend=False)
    return _style_plotly(figure, "Net-thrust accounting", height=510)


def _nozzle_labels_and_values(result: TurbofanResult):
    _require_fields(result, "ambient", "core_nozzle", "bypass_nozzle")
    named_nozzles = (
        ("Core nozzle", result.core_nozzle),
        ("Bypass nozzle", result.bypass_nozzle),
    )
    labels = tuple(
        f"{name} ({'CHOKED' if nozzle.choked else 'UNCHOKED'})"
        for name, nozzle in named_nozzles
    )

    def pressure_kpa(value: float | None) -> float:
        return np.nan if value is None else value / 1_000.0

    inlet = tuple(
        nozzle.inlet.pressure_pa / 1_000.0 for _, nozzle in named_nozzles
    )
    critical = tuple(
        pressure_kpa(nozzle.critical_pressure_pa)
        for _, nozzle in named_nozzles
    )
    exit_pressure = tuple(
        pressure_kpa(
            nozzle.exit.pressure_pa if nozzle.exit is not None else None
        )
        for _, nozzle in named_nozzles
    )
    ambient = (result.ambient.pressure_pa / 1_000.0,) * 2
    exit_mach = tuple(nozzle.exit_mach_number for _, nozzle in named_nozzles)
    return labels, inlet, critical, exit_pressure, ambient, exit_mach


def plotly_nozzle_operating_points(result: TurbofanResult) -> go.Figure:
    """Compare core/bypass pressures and exit Mach numbers by category."""
    labels, inlet, critical, exit_pressure, ambient, exit_mach = (
        _nozzle_labels_and_values(result)
    )
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    pressure_series = (
        (inlet, "Inlet pressure, Pt", BLUE),
        (critical, "Critical pressure, p*", ORANGE),
        (exit_pressure, "Exit pressure, pe", TEAL),
        (ambient, "Ambient pressure, p0", NEUTRAL),
    )
    for values, name, color in pressure_series:
        figure.add_trace(
            go.Bar(
                x=labels,
                y=values,
                name=name,
                marker={"color": color},
                hovertemplate=(
                    "%{x}<br>%{fullData.name} = %{y:.2f} kPa<extra></extra>"
                ),
            ),
            secondary_y=False,
        )
    figure.add_trace(
        go.Scatter(
            x=labels,
            y=exit_mach,
            mode="markers",
            name="Exit Mach, Me",
            marker={
                "color": RED,
                "symbol": "diamond-open",
                "size": 11,
                "line": {"width": 2},
            },
            hovertemplate="%{x}<br>Me = %{y:.3f}<extra></extra>",
        ),
        secondary_y=True,
    )
    figure.update_layout(barmode="group")
    figure.update_yaxes(
        title_text="Pressure [kPa]",
        type="log",
        secondary_y=False,
    )
    figure.update_yaxes(
        title_text="Exit Mach number, Me [-]", secondary_y=True
    )
    return _style_plotly(
        figure, "Separate-flow nozzle operating points", height=550
    )


def _spool_values(
    balance: SpoolBalance,
    core_air_mass_flow_kg_s: float,
) -> tuple[float, float, float]:
    if not isfinite(core_air_mass_flow_kg_s) or core_air_mass_flow_kg_s <= 0.0:
        raise ValueError("core air mass flow must be a positive finite value")
    to_megawatts = core_air_mass_flow_kg_s / 1.0e6
    gas = balance.turbine_gas_power_j_per_kg_core_air * to_megawatts
    delivered = balance.delivered_shaft_power_j_per_kg_core_air * to_megawatts
    loss = balance.mechanical_loss_j_per_kg_core_air * to_megawatts
    values = (gas, delivered, loss)
    if any(not isfinite(value) or value < 0.0 for value in values):
        raise ValueError("spool powers must be non-negative finite values")
    return values


def plotly_spool_power(result: TurbofanResult) -> go.Figure:
    """Render exact high- and low-spool power allocations."""
    _require_fields(result, "high_spool", "low_spool")
    mass_flow = result.inputs.core_air_mass_flow_kg_s
    high_gas, high_delivered, high_loss = _spool_values(
        result.high_spool, mass_flow
    )
    low_gas, low_delivered, low_loss = _spool_values(
        result.low_spool, mass_flow
    )
    labels = (
        "HPT gas power",
        "Delivered to HPC",
        "HP mechanical loss",
        "LPT gas power",
        "Delivered to fan",
        "LP mechanical loss",
    )
    figure = go.Figure(
        go.Sankey(
            arrangement="fixed",
            node={
                "label": labels,
                "x": (0.02, 0.45, 0.45, 0.55, 0.98, 0.98),
                "y": (0.25, 0.12, 0.42, 0.75, 0.62, 0.92),
                "pad": 18,
                "thickness": 18,
                "color": (ORANGE, BLUE, NEUTRAL, ORANGE, TEAL, NEUTRAL),
                "line": {"color": INK, "width": 0.7},
                "customdata": (
                    high_gas,
                    high_delivered,
                    high_loss,
                    low_gas,
                    low_delivered,
                    low_loss,
                ),
                "hovertemplate": (
                    "%{label}: %{customdata:.3f} MW<extra></extra>"
                ),
            },
            link={
                "source": (0, 0, 3, 3),
                "target": (1, 2, 4, 5),
                "value": (high_delivered, high_loss, low_delivered, low_loss),
                "color": (
                    "rgba(31,90,148,0.48)",
                    "rgba(138,150,163,0.45)",
                    "rgba(15,118,110,0.48)",
                    "rgba(138,150,163,0.45)",
                ),
                "hovertemplate": "%{value:.3f} MW<extra></extra>",
            },
        )
    )
    figure.update_layout(
        annotations=[
            {
                "text": "High spool: HPT to HPC",
                "x": 0.20,
                "y": 1.05,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"color": INK, "size": 13},
            },
            {
                "text": "Low spool: LPT to fan",
                "x": 0.80,
                "y": 1.05,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"color": INK, "size": 13},
            },
        ]
    )
    return _style_plotly(figure, "Two-spool power balance", height=500)


def _filtered_species(
    composition: Sequence[tuple[str, float]], *, supports_nox: bool
) -> tuple[tuple[str, float], ...]:
    filtered: list[tuple[str, float]] = []
    for name, raw_value in composition:
        value = float(raw_value)
        if not supports_nox and name.upper() in _NOX_FAMILY:
            continue
        if isfinite(value) and value > 0.0:
            filtered.append((str(name), value))
    return tuple(sorted(filtered, key=lambda item: item[1], reverse=True))


def _split_species(combustion: CombustionResult):
    species = _filtered_species(
        combustion.mole_fractions,
        supports_nox=combustion.supports_nox,
    )
    major = tuple(
        item for item in species if item[1] >= _MAJOR_SPECIES_THRESHOLD
    )
    trace = tuple(
        item for item in species if item[1] < _MAJOR_SPECIES_THRESHOLD
    )
    return major, trace


def plotly_equilibrium_species(combustion: CombustionResult) -> go.Figure:
    """Separate equilibrium mole fractions into major and trace panels."""
    major, trace = _split_species(combustion)
    figure = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.13,
        subplot_titles=("Major species", "Trace species"),
    )
    figure.add_trace(
        go.Bar(
            x=[name for name, _ in major],
            y=[value for _, value in major],
            name="Major species",
            marker={"color": BLUE},
            hovertemplate="%{x}<br>X = %{y:.5f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=[name for name, _ in trace],
            y=[value for _, value in trace],
            name="Trace species",
            marker={"color": ORANGE},
            hovertemplate="%{x}<br>X = %{y:.3e}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    figure.update_yaxes(
        title_text="Mole fraction, X [-]", type="linear", row=1, col=1
    )
    figure.update_yaxes(
        title_text="Mole fraction, X [-]", type="log", row=1, col=2
    )
    return _style_plotly(
        figure,
        f"Equilibrium product species ({combustion.mechanism_key})",
        height=520,
    )


def _composition_value(
    composition: Sequence[tuple[str, float]], name: str
) -> float:
    sought = name.upper()
    for candidate, value in composition:
        if candidate.upper() == sought:
            return float(value)
    return float("nan")


def _nox_value(composition: Sequence[tuple[str, float]]) -> float:
    combined = _composition_value(composition, "NOx")
    if isfinite(combined):
        return combined
    components = (
        _composition_value(composition, "NO"),
        _composition_value(composition, "NO2"),
    )
    finite_components = [value for value in components if isfinite(value)]
    return sum(finite_components) if finite_components else float("nan")


def _positive_or_nan(value: float) -> float:
    return value if isfinite(value) and value > 0.0 else float("nan")


def plotly_finite_rate(finite_rate: FiniteRateResult) -> go.Figure:
    """Plot finite-rate temperature and dry-emission residence-time trends."""
    ordered = tuple(
        sorted(finite_rate.points, key=lambda point: point.residence_time_s)
    )
    residence_times = [point.residence_time_s for point in ordered]
    primary_temperatures = [point.primary_temperature_k for point in ordered]
    diluted_temperatures = [point.diluted_temperature_k for point in ordered]
    co_ppm = [
        _positive_or_nan(_composition_value(point.dry_ppm, "CO"))
        for point in ordered
    ]
    nox_ppm = [
        _positive_or_nan(_nox_value(point.dry_ppm)) for point in ordered
    ]

    figure = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.14,
        subplot_titles=(
            "Primary-zone and diluted temperature",
            "Dry emissions",
        ),
    )
    for values, name, color, dash in (
        (primary_temperatures, "Primary-zone temperature", ORANGE, "solid"),
        (diluted_temperatures, "Diluted temperature", BLUE, "dash"),
    ):
        figure.add_trace(
            go.Scatter(
                x=residence_times,
                y=values,
                mode="lines+markers",
                name=name,
                line={"color": color, "width": 2.2, "dash": dash},
                marker={"size": 6},
                hovertemplate=(
                    "tau = %{x:.3e} s<br>T = %{y:.1f} K"
                    "<extra>%{fullData.name}</extra>"
                ),
            ),
            row=1,
            col=1,
        )
    figure.add_trace(
        go.Scatter(
            x=residence_times,
            y=co_ppm,
            mode="lines+markers",
            name="CO (dry)",
            line={"color": TEAL, "width": 2.2},
            marker={"size": 6, "symbol": "circle-open"},
            hovertemplate=(
                "tau = %{x:.3e} s<br>CO = %{y:.3g} ppm<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )
    if finite_rate.supports_nox:
        figure.add_trace(
            go.Scatter(
                x=residence_times,
                y=nox_ppm,
                mode="lines+markers",
                name="NOx (dry)",
                line={"color": RED, "width": 2.2, "dash": "dot"},
                marker={"size": 6, "symbol": "square-open"},
                hovertemplate=(
                    "tau = %{x:.3e} s<br>NOx = %{y:.3g} ppm<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )
    for column in (1, 2):
        figure.update_xaxes(
            title_text="Residence time, tau [s]",
            type="log",
            row=1,
            col=column,
        )
    figure.update_yaxes(title_text="Temperature [K]", row=1, col=1)
    figure.update_yaxes(
        title_text="Dry concentration [ppm]", type="log", row=1, col=2
    )
    return _style_plotly(
        figure,
        f"Finite-rate combustor screening ({finite_rate.mechanism_key})",
        height=540,
    )


def _map_values(map_data: TurbofanMapData, metric: str) -> np.ndarray:
    if metric not in _MAP_METRICS:
        choices = ", ".join(_MAP_METRICS)
        raise ValueError(f"metric must be one of: {choices}")
    values = np.asarray(getattr(map_data, metric), dtype=float)
    valid = np.asarray(map_data.valid_mask, dtype=bool)
    expected = (len(map_data.y_values), len(map_data.x_values))
    if values.shape != expected or valid.shape != expected:
        raise ValueError(
            "map arrays must have shape (len(y_values), len(x_values))"
        )
    return np.where(valid, values, np.nan)


def _map_axis_label(name: str) -> str:
    return _AXIS_LABELS.get(name, name.replace("_", " ").title())


def plotly_turbofan_map(
    map_data: TurbofanMapData,
    *,
    metric: str = "net_thrust_kn",
) -> go.Figure:
    """Render a masked turbofan field with y-row/x-column orientation."""
    values = _map_values(map_data, metric)
    title, unit, colorscale = _MAP_METRICS[metric]
    figure = go.Figure(
        go.Contour(
            x=np.asarray(map_data.x_values, dtype=float),
            y=np.asarray(map_data.y_values, dtype=float),
            z=values,
            colorscale=colorscale,
            connectgaps=False,
            hoverongaps=False,
            contours={
                "showlines": True,
                "showlabels": True,
                "labelfont": {"size": 10, "color": INK},
            },
            colorbar={"title": {"text": unit}},
            hovertemplate=(
                "%{x:.4g}<br>%{y:.4g}<br>"
                + title
                + " = %{z:.4g} "
                + unit
                + "<extra></extra>"
            ),
        )
    )
    figure.update_xaxes(title_text=_map_axis_label(map_data.x_name))
    figure.update_yaxes(title_text=_map_axis_label(map_data.y_name))
    return _style_plotly(
        figure,
        f"{title}: {map_data.kind.replace('_', ' / ').upper()} map",
        height=570,
    )


def matplotlib_station_conditions(result: TurbofanResult) -> Figure:
    """Create a paper-style station temperature and log-pressure chart."""
    stations = _ordered_stations(result)
    positions = np.arange(len(STATION_ORDER))
    temperatures = np.asarray([station.temperature_k for station in stations])
    pressures_kpa = (
        np.asarray([station.pressure_pa for station in stations]) / 1_000.0
    )
    by_label = dict(zip(STATION_ORDER, stations, strict=True))
    station_positions = dict(zip(STATION_ORDER, positions, strict=True))

    figure, temperature_axis = _paper_subplots(figsize=(8.2, 4.25))
    pressure_axis = temperature_axis.twinx()
    temperature_points = temperature_axis.scatter(
        positions,
        temperatures,
        s=28,
        marker="o",
        facecolors="white",
        edgecolors=BLUE,
        linewidths=1.1,
        label="Temperature",
        zorder=4,
    )
    pressure_points = pressure_axis.scatter(
        positions,
        pressures_kpa,
        s=28,
        marker="s",
        facecolors="white",
        edgecolors=ORANGE,
        linewidths=1.1,
        label="Pressure",
        zorder=4,
    )
    path_handles = []
    for path_name, path, linestyle in (
        ("Core flow path", _CORE_STATION_PATH, "-"),
        ("Bypass flow path", _BYPASS_STATION_PATH, "--"),
    ):
        path_positions = [station_positions[label] for label in path]
        path_stations = [by_label[label] for label in path]
        (temperature_line,) = temperature_axis.plot(
            path_positions,
            [station.temperature_k for station in path_stations],
            color=BLUE,
            linewidth=1.7,
            linestyle=linestyle,
            label=path_name,
        )
        path_handles.append(temperature_line)
        pressure_axis.plot(
            path_positions,
            [station.pressure_pa / 1_000.0 for station in path_stations],
            color=ORANGE,
            linewidth=1.6,
            linestyle=linestyle,
        )

    pressure_axis.set_yscale("log")
    temperature_axis.set_xticks(positions, STATION_ORDER)
    temperature_axis.set_xlabel("Standard flow station")
    temperature_axis.set_ylabel("Station temperature, T or Tt [K]", color=BLUE)
    pressure_axis.set_ylabel("Station pressure, p or Pt [kPa]", color=ORANGE)
    temperature_axis.tick_params(axis="y", colors=BLUE)
    pressure_axis.tick_params(axis="y", colors=ORANGE)
    pressure_axis.grid(False)
    temperature_axis.set_title("Turbofan station conditions")
    handles = [temperature_points, pressure_points, *path_handles]
    temperature_axis.legend(
        handles,
        [handle.get_label() for handle in handles],
        loc="best",
    )
    return figure


def matplotlib_thrust_breakdown(result: TurbofanResult) -> Figure:
    """Create a signed component chart that closes to net thrust."""
    _require_fields(result, "core_nozzle", "bypass_nozzle", "thrust")
    labels = (
        "Core\nmomentum",
        "Bypass\nmomentum",
        "Pressure\nthrust",
        "Ram\ndrag",
    )
    values = (
        np.asarray(
            (
                result.core_nozzle.gross_momentum_thrust_n,
                result.bypass_nozzle.gross_momentum_thrust_n,
                result.thrust.pressure_thrust_n,
                -result.thrust.ram_drag_n,
            )
        )
        / 1_000.0
    )
    net_thrust = result.thrust.net_thrust_n / 1_000.0
    colors = (BLUE, TEAL, ORANGE, NEUTRAL)

    figure, axis = _paper_subplots(figsize=(6.8, 3.8))
    bars = axis.bar(
        labels, values, color=colors, edgecolor="white", width=0.68
    )
    axis.axhline(
        net_thrust,
        color=RED,
        linewidth=1.4,
        linestyle="--",
        label=f"Net thrust = {net_thrust:.2f} kN",
    )
    axis.axhline(0.0, color=INK, linewidth=0.8)
    axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    axis.set_ylabel("Thrust contribution [kN]")
    axis.set_title("Net-thrust accounting")
    axis.legend(loc="best")
    return figure


def matplotlib_spool_balance(result: TurbofanResult) -> Figure:
    """Create grouped high/low-spool power-balance bars."""
    _require_fields(result, "high_spool", "low_spool")
    balances = (result.high_spool, result.low_spool)
    mass_flow = result.inputs.core_air_mass_flow_kg_s
    values = tuple(_spool_values(balance, mass_flow) for balance in balances)
    gas = np.asarray([value[0] for value in values])
    delivered = np.asarray([value[1] for value in values])
    loss = np.asarray([value[2] for value in values])
    positions = np.arange(2)
    width = 0.24

    figure, axis = _paper_subplots(figsize=(6.8, 3.9))
    axis.bar(
        positions - width,
        gas,
        width,
        color=ORANGE,
        label="Turbine gas power",
    )
    axis.bar(
        positions, delivered, width, color=BLUE, label="Delivered shaft power"
    )
    axis.bar(
        positions + width,
        loss,
        width,
        color=NEUTRAL,
        label="Mechanical loss",
    )
    axis.set_xticks(positions, ("High spool: HPT-HPC", "Low spool: LPT-fan"))
    axis.set_ylabel("Shaft power [MW]")
    axis.set_title("Two-spool power balance")
    axis.legend(loc="best")
    return figure


def matplotlib_equilibrium_species(combustion: CombustionResult) -> Figure:
    """Create paired linear-major and logarithmic-trace species panels."""
    major, trace = _split_species(combustion)
    figure, axes = _paper_subplots(1, 2, figsize=(9.0, 3.9))
    axes[0].bar(
        [name for name, _ in major],
        [value for _, value in major],
        color=BLUE,
        edgecolor="white",
    )
    axes[1].bar(
        [name for name, _ in trace],
        [value for _, value in trace],
        color=ORANGE,
        edgecolor="white",
    )
    axes[0].set_title("Major species")
    axes[1].set_title("Trace species")
    axes[0].set_ylabel(r"Mole fraction, $X$ [-]")
    axes[1].set_ylabel(r"Mole fraction, $X$ [-]")
    axes[1].set_yscale("log")
    for axis in axes:
        axis.tick_params(axis="x", labelrotation=35)
    figure.suptitle(
        f"Equilibrium product species ({combustion.mechanism_key})"
    )
    return figure


def matplotlib_turbofan_map(
    map_data: TurbofanMapData,
    *,
    metric: str = "net_thrust_kn",
) -> Figure:
    """Create a publication-ready masked turbofan parametric map."""
    values = np.ma.masked_invalid(_map_values(map_data, metric))
    title, unit, colorscale = _MAP_METRICS[metric]
    color_map = {
        "Viridis": "viridis",
        "Cividis": "cividis",
        "Magma_r": "magma_r",
    }[colorscale]
    figure, axis = _paper_subplots(figsize=(6.8, 4.6))
    mesh = axis.pcolormesh(
        np.asarray(map_data.x_values, dtype=float),
        np.asarray(map_data.y_values, dtype=float),
        values,
        shading="auto",
        cmap=color_map,
        rasterized=True,
    )
    figure.colorbar(mesh, ax=axis, label=unit, pad=0.02)
    axis.set_xlabel(_map_axis_label(map_data.x_name))
    axis.set_ylabel(_map_axis_label(map_data.y_name))
    axis.set_title(f"{title}: {map_data.kind.replace('_', ' / ').upper()} map")
    return figure


__all__ = [
    "matplotlib_equilibrium_species",
    "matplotlib_spool_balance",
    "matplotlib_station_conditions",
    "matplotlib_thrust_breakdown",
    "matplotlib_turbofan_map",
    "plotly_equilibrium_species",
    "plotly_finite_rate",
    "plotly_nozzle_operating_points",
    "plotly_spool_power",
    "plotly_station_conditions",
    "plotly_thrust_waterfall",
    "plotly_turbofan_map",
]
