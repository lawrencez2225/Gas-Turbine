"""Scientific figures built exclusively from solved turbofan result data."""

from __future__ import annotations

from math import isfinite
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

from .i18n import tr
from .plot_style import (
    BLUE,
    GRID,
    INK,
    NEUTRAL,
    ORANGE,
    PAPER_RC,
    PAPER_SCALES,
    PLOTLY_FONT,
    PLOTLY_SCALES,
    TEAL,
    apply_paper_fonts,
)
from .turbofan_models import (
    STATION_ORDER,
    CombustionResult,
    FiniteRateResult,
    SpoolBalance,
    TurbofanMapData,
    TurbofanResult,
)

RED = ORANGE

_NOX_FAMILY = frozenset({"NO", "NO2", "N2O", "NOX"})
_MAJOR_SPECIES_THRESHOLD = 1.0e-3
_CORE_STATION_PATH = ("0", "2", "13", "25", "3", "4", "45", "5", "7", "8")
_BYPASS_STATION_PATH = ("13", "17", "18")
_PAPER_RC = PAPER_RC

_MAP_METRICS = {
    "net_thrust_kn": ("Net thrust", "kN", "blue"),
    "specific_thrust_n_per_kg_s": (
        "Specific thrust (total air flow)",
        "N/(kg/s)",
        "teal",
    ),
    "tsfc_kg_per_kn_h": ("TSFC", "kg/(kN h)", "amber"),
}

_AXIS_LABELS = {
    "fan_pressure_ratio": "Fan pressure ratio, pi_f [-]",
    "bypass_ratio": "Bypass ratio, BPR [-]",
    "overall_pressure_ratio": "Overall pressure ratio, OPR [-]",
    "turbine_inlet_temperature_k": "Turbine entry temperature, TET [K]",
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
        font={"family": PLOTLY_FONT, "color": INK, "size": 13},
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


def plotly_station_conditions(
    result: TurbofanResult, *, language: str = "en"
) -> go.Figure:
    """Plot solved station temperature and pressure in the standard order."""
    stations = _ordered_stations(result)
    labels = list(STATION_ORDER)
    kinds = [
        tr(
            "静态" if station.kind == "static" else "总态",
            station.kind,
            language=language,
        )
        for station in stations
    ]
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
            name=tr("温度", "Temperature", language=language),
            marker={"size": 7, "symbol": "circle-open", "color": BLUE},
            hovertemplate=(
                tr(
                    "截面 %{x}（%{customdata[0]}）<br>",
                    "Station %{x} (%{customdata[0]})<br>",
                    language=language,
                )
                + "T = %{y:.1f} K<br>p = %{customdata[1]:.2f} kPa"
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
            name=tr("压力", "Pressure", language=language),
            marker={"size": 7, "symbol": "square-open", "color": ORANGE},
            hovertemplate=(
                tr(
                    "截面 %{x}（%{customdata}）<br>p = %{y:.2f} kPa",
                    "Station %{x} (%{customdata})<br>p = %{y:.2f} kPa",
                    language=language,
                )
                + "<extra></extra>"
            ),
        ),
        secondary_y=True,
    )
    for path_name, path, dash in (
        (
            tr("核心流路", "Core flow path", language=language),
            _CORE_STATION_PATH,
            "solid",
        ),
        (
            tr("外涵流路", "Bypass flow path", language=language),
            _BYPASS_STATION_PATH,
            "dash",
        ),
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
        title_text=tr(
            "标准流动截面", "Standard flow station", language=language
        ),
        categoryorder="array",
        categoryarray=labels,
    )
    figure.update_yaxes(
        title_text=tr(
            "截面温度 T 或 Tt [K]",
            "Station temperature, T or Tt [K]",
            language=language,
        ),
        secondary_y=False,
    )
    figure.update_yaxes(
        title_text=tr(
            "截面压力 p 或 Pt [kPa]",
            "Station pressure, p or Pt [kPa]",
            language=language,
        ),
        type="log",
        secondary_y=True,
    )
    return _style_plotly(
        figure,
        tr("涡扇截面参数", "Turbofan station conditions", language=language),
        height=540,
    )


def plotly_thrust_waterfall(
    result: TurbofanResult, *, language: str = "en"
) -> go.Figure:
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
                tr("核心流动量推力", "Core momentum", language=language),
                tr("外涵流动量推力", "Bypass momentum", language=language),
                tr("压力推力", "Pressure thrust", language=language),
                tr("冲压阻力", "Ram drag", language=language),
                tr("净推力", "Net thrust", language=language),
            ),
            y=values_kn,
            measure=("relative", "relative", "relative", "relative", "total"),
            text=[f"{value:+.2f}" for value in values_kn[:-1]]
            + [f"{values_kn[-1]:.2f}"],
            textposition="outside",
            connector={"line": {"color": NEUTRAL, "width": 1.0}},
            increasing={"marker": {"color": BLUE}},
            decreasing={"marker": {"color": ORANGE}},
            totals={"marker": {"color": NEUTRAL}},
            hovertemplate="%{x}<br>%{y:.3f} kN<extra></extra>",
        )
    )
    figure.update_yaxes(
        title_text=tr(
            "推力分量 [kN]", "Thrust contribution [kN]", language=language
        )
    )
    figure.update_layout(showlegend=False)
    return _style_plotly(
        figure,
        tr("净推力分解", "Net-thrust accounting", language=language),
        height=510,
    )


def _nozzle_labels_and_values(result: TurbofanResult, *, language: str = "en"):
    _require_fields(result, "ambient", "core_nozzle", "bypass_nozzle")
    named_nozzles = (
        (
            tr("核心流喷管", "Core nozzle", language=language),
            result.core_nozzle,
        ),
        (
            tr("外涵流喷管", "Bypass nozzle", language=language),
            result.bypass_nozzle,
        ),
    )
    labels = tuple(
        f"{name} ("
        + (
            tr("阻塞", "CHOKED", language=language)
            if nozzle.choked
            else tr("未阻塞", "UNCHOKED", language=language)
        )
        + ")"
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


def plotly_nozzle_operating_points(
    result: TurbofanResult, *, language: str = "en"
) -> go.Figure:
    """Compare core/bypass pressures and exit Mach numbers by category."""
    labels, inlet, critical, exit_pressure, ambient, exit_mach = (
        _nozzle_labels_and_values(result, language=language)
    )
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    pressure_series = (
        (
            inlet,
            tr("进口总压 Pt", "Inlet pressure, Pt", language=language),
            BLUE,
        ),
        (
            critical,
            tr("临界压力 p*", "Critical pressure, p*", language=language),
            ORANGE,
        ),
        (
            exit_pressure,
            tr("出口压力 pe", "Exit pressure, pe", language=language),
            TEAL,
        ),
        (
            ambient,
            tr("环境压力 p0", "Ambient pressure, p0", language=language),
            NEUTRAL,
        ),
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
            name=tr("出口马赫数 Me", "Exit Mach, Me", language=language),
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
        title_text=tr("压力 [kPa]", "Pressure [kPa]", language=language),
        type="log",
        secondary_y=False,
    )
    figure.update_yaxes(
        title_text=tr(
            "出口马赫数 Me [-]", "Exit Mach number, Me [-]", language=language
        ),
        secondary_y=True,
    )
    return _style_plotly(
        figure,
        tr(
            "分排气喷管工作状态",
            "Separate-flow nozzle operating points",
            language=language,
        ),
        height=550,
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


def plotly_spool_power(
    result: TurbofanResult, *, language: str = "en"
) -> go.Figure:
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
        tr("高压涡轮燃气功率", "HPT gas power", language=language),
        tr("传给高压压气机的功率", "Delivered to HPC", language=language),
        tr("高压轴机械损失", "HP mechanical loss", language=language),
        tr("低压涡轮燃气功率", "LPT gas power", language=language),
        tr("传给风扇的功率", "Delivered to fan", language=language),
        tr("低压轴机械损失", "LP mechanical loss", language=language),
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
                    "rgba(0,113,227,0.35)",
                    "rgba(134,134,139,0.30)",
                    "rgba(8,127,140,0.35)",
                    "rgba(134,134,139,0.30)",
                ),
                "hovertemplate": "%{value:.3f} MW<extra></extra>",
            },
        )
    )
    figure.update_layout(
        annotations=[
            {
                "text": tr(
                    "高压轴：高压涡轮 → 高压压气机",
                    "High spool: HPT to HPC",
                    language=language,
                ),
                "x": 0.20,
                "y": 1.05,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"color": INK, "size": 13},
            },
            {
                "text": tr(
                    "低压轴：低压涡轮 → 风扇",
                    "Low spool: LPT to fan",
                    language=language,
                ),
                "x": 0.80,
                "y": 1.05,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "font": {"color": INK, "size": 13},
            },
        ]
    )
    return _style_plotly(
        figure,
        tr("双轴功率平衡", "Two-spool power balance", language=language),
        height=500,
    )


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


def plotly_equilibrium_species(
    combustion: CombustionResult, *, language: str = "en"
) -> go.Figure:
    """Separate equilibrium mole fractions into major and trace panels."""
    major, trace = _split_species(combustion)
    figure = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.13,
        subplot_titles=(
            tr("主要组分", "Major species", language=language),
            tr("微量组分", "Trace species", language=language),
        ),
    )
    figure.add_trace(
        go.Bar(
            x=[name for name, _ in major],
            y=[value for _, value in major],
            name=tr("主要组分", "Major species", language=language),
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
            name=tr("微量组分", "Trace species", language=language),
            marker={"color": ORANGE},
            hovertemplate="%{x}<br>X = %{y:.3e}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    figure.update_yaxes(
        title_text=tr(
            "摩尔分数 X [-]", "Mole fraction, X [-]", language=language
        ),
        type="linear",
        row=1,
        col=1,
    )
    figure.update_yaxes(
        title_text=tr(
            "摩尔分数 X [-]", "Mole fraction, X [-]", language=language
        ),
        type="log",
        row=1,
        col=2,
    )
    return _style_plotly(
        figure,
        tr(
            f"平衡燃烧产物组分（{combustion.mechanism_key}）",
            f"Equilibrium product species ({combustion.mechanism_key})",
            language=language,
        ),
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


def plotly_finite_rate(
    finite_rate: FiniteRateResult, *, language: str = "en"
) -> go.Figure:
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
            tr(
                "主燃区与掺混后温度",
                "Primary-zone and diluted temperature",
                language=language,
            ),
            tr("干基排放", "Dry emissions", language=language),
        ),
    )
    for values, name, color, dash in (
        (
            primary_temperatures,
            tr("主燃区温度", "Primary-zone temperature", language=language),
            ORANGE,
            "solid",
        ),
        (
            diluted_temperatures,
            tr("掺混后温度", "Diluted temperature", language=language),
            BLUE,
            "dash",
        ),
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
            name=tr("CO（干基）", "CO (dry)", language=language),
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
                name=tr("NOx（干基）", "NOx (dry)", language=language),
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
            title_text=tr(
                "停留时间 tau [s]",
                "Residence time, tau [s]",
                language=language,
            ),
            type="log",
            row=1,
            col=column,
        )
    figure.update_yaxes(
        title_text=tr("温度 [K]", "Temperature [K]", language=language),
        row=1,
        col=1,
    )
    figure.update_yaxes(
        title_text=tr(
            "干基浓度 [ppm]", "Dry concentration [ppm]", language=language
        ),
        type="log",
        row=1,
        col=2,
    )
    return _style_plotly(
        figure,
        tr(
            f"有限速率燃烧室筛查（{finite_rate.mechanism_key}）",
            f"Finite-rate combustor screening ({finite_rate.mechanism_key})",
            language=language,
        ),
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


def _map_axis_label(name: str, *, language: str = "en") -> str:
    chinese = {
        "fan_pressure_ratio": "风扇压比 pi_f [-]",
        "bypass_ratio": "涵道比 BPR [-]",
        "overall_pressure_ratio": "总压比 OPR [-]",
        "turbine_inlet_temperature_k": "涡轮进口温度 TET [K]",
        "flight_mach": "飞行马赫数 M0 [-]",
        "altitude_m": "高度 h [m]",
    }
    english = _AXIS_LABELS.get(name, name.replace("_", " ").title())
    return tr(chinese.get(name, english), english, language=language)


def _map_metric_label(metric: str, *, language: str = "en") -> str:
    chinese = {
        "net_thrust_kn": "净推力",
        "specific_thrust_n_per_kg_s": "比推力（以总空气流量为基准）",
        "tsfc_kg_per_kn_h": "推力耗油率",
    }
    return tr(chinese[metric], _MAP_METRICS[metric][0], language=language)


def plotly_turbofan_map(
    map_data: TurbofanMapData,
    *,
    metric: str = "net_thrust_kn",
    language: str = "en",
) -> go.Figure:
    """Render a masked turbofan field with y-row/x-column orientation."""
    values = _map_values(map_data, metric)
    _, unit, colorscale = _MAP_METRICS[metric]
    title = _map_metric_label(metric, language=language)
    map_label = map_data.kind.replace("_", " / ").upper().replace("TIT", "TET")
    figure = go.Figure(
        go.Contour(
            x=np.asarray(map_data.x_values, dtype=float),
            y=np.asarray(map_data.y_values, dtype=float),
            z=values,
            colorscale=PLOTLY_SCALES[colorscale],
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
    figure.update_xaxes(
        title_text=_map_axis_label(map_data.x_name, language=language)
    )
    figure.update_yaxes(
        title_text=_map_axis_label(map_data.y_name, language=language)
    )
    return _style_plotly(
        figure,
        tr(
            f"{title}：{map_label} 性能地图",
            f"{title}: {map_label} map",
            language=language,
        ),
        height=570,
    )


def matplotlib_station_conditions(
    result: TurbofanResult, *, language: str = "en"
) -> Figure:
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
        label=tr("温度", "Temperature", language=language),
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
        label=tr("压力", "Pressure", language=language),
        zorder=4,
    )
    path_handles = []
    for path_name, path, linestyle in (
        (
            tr("核心流路", "Core flow path", language=language),
            _CORE_STATION_PATH,
            "-",
        ),
        (
            tr("外涵流路", "Bypass flow path", language=language),
            _BYPASS_STATION_PATH,
            "--",
        ),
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
    temperature_axis.set_xlabel(
        tr("标准流动截面", "Standard flow station", language=language)
    )
    temperature_axis.set_ylabel(
        tr(
            "截面温度 T 或 Tt [K]",
            "Station temperature, T or Tt [K]",
            language=language,
        ),
        color=BLUE,
    )
    pressure_axis.set_ylabel(
        tr(
            "截面压力 p 或 Pt [kPa]",
            "Station pressure, p or Pt [kPa]",
            language=language,
        ),
        color=ORANGE,
    )
    temperature_axis.tick_params(axis="y", colors=BLUE)
    pressure_axis.tick_params(axis="y", colors=ORANGE)
    pressure_axis.grid(False)
    temperature_axis.set_title(
        tr("涡扇截面参数", "Turbofan station conditions", language=language)
    )
    handles = [temperature_points, pressure_points, *path_handles]
    temperature_axis.legend(
        handles,
        [handle.get_label() for handle in handles],
        loc="best",
    )
    return apply_paper_fonts(figure)


def matplotlib_thrust_breakdown(
    result: TurbofanResult, *, language: str = "en"
) -> Figure:
    """Create a signed component chart that closes to net thrust."""
    _require_fields(result, "core_nozzle", "bypass_nozzle", "thrust")
    labels = (
        tr("核心流\n动量推力", "Core\nmomentum", language=language),
        tr("外涵流\n动量推力", "Bypass\nmomentum", language=language),
        tr("压力\n推力", "Pressure\nthrust", language=language),
        tr("冲压\n阻力", "Ram\ndrag", language=language),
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
        label=tr(
            f"净推力 = {net_thrust:.2f} kN",
            f"Net thrust = {net_thrust:.2f} kN",
            language=language,
        ),
    )
    axis.axhline(0.0, color=INK, linewidth=0.8)
    axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    axis.set_ylabel(
        tr("推力分量 [kN]", "Thrust contribution [kN]", language=language)
    )
    axis.set_title(
        tr("净推力分解", "Net-thrust accounting", language=language)
    )
    axis.legend(loc="best")
    return apply_paper_fonts(figure)


def matplotlib_spool_balance(
    result: TurbofanResult, *, language: str = "en"
) -> Figure:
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
        label=tr("涡轮燃气功率", "Turbine gas power", language=language),
    )
    axis.bar(
        positions,
        delivered,
        width,
        color=BLUE,
        label=tr("传递轴功率", "Delivered shaft power", language=language),
    )
    axis.bar(
        positions + width,
        loss,
        width,
        color=NEUTRAL,
        label=tr("机械损失", "Mechanical loss", language=language),
    )
    axis.set_xticks(
        positions,
        (
            tr(
                "高压轴：高压涡轮–高压压气机",
                "High spool: HPT-HPC",
                language=language,
            ),
            tr(
                "低压轴：低压涡轮–风扇",
                "Low spool: LPT-fan",
                language=language,
            ),
        ),
    )
    axis.set_ylabel(tr("轴功率 [MW]", "Shaft power [MW]", language=language))
    axis.set_title(
        tr("双轴功率平衡", "Two-spool power balance", language=language)
    )
    axis.legend(loc="best")
    return apply_paper_fonts(figure)


def matplotlib_equilibrium_species(
    combustion: CombustionResult, *, language: str = "en"
) -> Figure:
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
    axes[0].set_title(tr("主要组分", "Major species", language=language))
    axes[1].set_title(tr("微量组分", "Trace species", language=language))
    axes[0].set_ylabel(
        tr("摩尔分数 $X$ [-]", "Mole fraction, $X$ [-]", language=language)
    )
    axes[1].set_ylabel(
        tr("摩尔分数 $X$ [-]", "Mole fraction, $X$ [-]", language=language)
    )
    axes[1].set_yscale("log")
    for axis in axes:
        axis.tick_params(axis="x", labelrotation=35)
    figure.suptitle(
        tr(
            f"平衡燃烧产物组分（{combustion.mechanism_key}）",
            f"Equilibrium product species ({combustion.mechanism_key})",
            language=language,
        )
    )
    return apply_paper_fonts(figure)


def matplotlib_turbofan_map(
    map_data: TurbofanMapData,
    *,
    metric: str = "net_thrust_kn",
    language: str = "en",
) -> Figure:
    """Create a publication-ready masked turbofan parametric map."""
    values = np.ma.masked_invalid(_map_values(map_data, metric))
    _, unit, colorscale = _MAP_METRICS[metric]
    title = _map_metric_label(metric, language=language)
    map_label = map_data.kind.replace("_", " / ").upper().replace("TIT", "TET")
    color_map = PAPER_SCALES[colorscale]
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
    axis.set_xlabel(_map_axis_label(map_data.x_name, language=language))
    axis.set_ylabel(_map_axis_label(map_data.y_name, language=language))
    axis.set_title(
        tr(
            f"{title}：{map_label} 性能地图",
            f"{title}: {map_label} map",
            language=language,
        )
    )
    return apply_paper_fonts(figure)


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
