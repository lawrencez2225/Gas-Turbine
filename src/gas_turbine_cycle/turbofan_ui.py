"""Pure research-table builders for solved turbofan data.

This module deliberately only transforms immutable result objects.  UI and
solver orchestration belong to their respective boundary modules.
"""

from __future__ import annotations

import json
from dataclasses import fields
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .mechanisms import MechanismChoice, mechanism_metadata_payload
from .turbofan_models import (
    STATION_ORDER,
    CombustionResult,
    FiniteRateResult,
    TurbofanInputs,
    TurbofanMapData,
    TurbofanResult,
)

_NOX_FAMILY = frozenset({"NO", "NO2", "N2O", "NOX"})
_AXIS_UNITS = {
    "altitude_m": "m",
    "bypass_ratio": "-",
    "fan_pressure_ratio": "-",
    "flight_mach": "-",
    "overall_pressure_ratio": "-",
    "turbine_inlet_temperature_k": "K",
}

_DISPLAY_LABELS = {
    "station": ("站位", "Station"),
    "kind": ("参数类型", "State type"),
    "temperature_K": ("温度 / K", "Temperature / K"),
    "pressure_kPa": ("压力 / kPa", "Pressure / kPa"),
    "enthalpy_kJ_per_kg": ("比焓 / (kJ/kg)", "Specific enthalpy / (kJ/kg)"),
    "entropy_kJ_per_kg_K": (
        "比熵 / (kJ/(kg·K))",
        "Specific entropy / (kJ/(kg·K))",
    ),
    "density_kg_per_m3": ("密度 / (kg/m³)", "Density / (kg/m³)"),
    "speed_of_sound_m_per_s": ("声速 / (m/s)", "Speed of sound / (m/s)"),
    "cp_kJ_per_kg_K": ("cp / (kJ/(kg·K))", "cp / (kJ/(kg·K))"),
    "cv_kJ_per_kg_K": ("cv / (kJ/(kg·K))", "cv / (kJ/(kg·K))"),
    "gamma_dimensionless": ("比热比 γ", "Specific-heat ratio γ"),
    "spool": ("转子", "Spool"),
    "compressor_or_fan_demand_MW": (
        "压气机/风扇需功 / MW",
        "Compressor/fan demand / MW",
    ),
    "turbine_gas_power_MW": ("涡轮气体功率 / MW", "Turbine gas power / MW"),
    "delivered_shaft_power_MW": (
        "轴输出功率 / MW",
        "Delivered shaft power / MW",
    ),
    "mechanical_loss_MW": ("机械损失 / MW", "Mechanical loss / MW"),
    "residual_power_MW": ("功率残差 / MW", "Power residual / MW"),
    "relative_residual_dimensionless": ("相对残差", "Relative residual"),
    "nozzle": ("喷管", "Nozzle"),
    "mass_flow_kg_per_s": ("质量流量 / (kg/s)", "Mass flow rate / (kg/s)"),
    "efficiency_dimensionless": ("效率", "Efficiency"),
    "choked": ("堵塞状态", "Choked"),
    "inlet_pressure_kPa": (
        "进口总压 / kPa",
        "Inlet stagnation pressure / kPa",
    ),
    "critical_pressure_kPa": (
        "临界静压 / kPa",
        "Critical static pressure / kPa",
    ),
    "exit_pressure_kPa": ("出口静压 / kPa", "Exit static pressure / kPa"),
    "exit_velocity_m_per_s": ("出口速度 / (m/s)", "Exit velocity / (m/s)"),
    "exit_mach_number_dimensionless": ("出口 Mach 数", "Exit Mach number"),
    "exit_area_m2": ("出口面积 / m²", "Exit area / m²"),
    "gross_momentum_thrust_kN": (
        "总动量推力 / kN",
        "Gross momentum thrust / kN",
    ),
    "pressure_thrust_kN": ("压力推力 / kN", "Pressure thrust / kN"),
    "gross_thrust_kN": ("总推力 / kN", "Gross thrust / kN"),
    "issues": ("诊断代码", "Diagnostic codes"),
    "component": ("分项", "Component"),
    "role": ("项目类型", "Role"),
    "value_kN": ("推力 / kN", "Thrust / kN"),
    "metric": ("物理量", "Quantity"),
    "value": ("数值", "Value"),
    "unit": ("单位", "Unit"),
    "note": ("说明", "Note"),
    "species": ("组分", "Species"),
    "mole_fraction_mol_per_mol": ("摩尔分数", "Mole fraction"),
    "mass_fraction_kg_per_kg": ("质量分数", "Mass fraction"),
    "mole_percent": ("摩尔百分比 / %", "Mole percentage / %"),
    "mass_percent": ("质量百分比 / %", "Mass percentage / %"),
    "residence_time_s": ("平均停留时间 / s", "Mean residence time / s"),
    "primary_air_fraction_kg_per_kg": (
        "主燃区空气比例",
        "Primary-zone air fraction",
    ),
    "primary_temperature_K": (
        "主燃区温度 / K",
        "Primary-zone temperature / K",
    ),
    "diluted_temperature_K": ("掺混后温度 / K", "Diluted temperature / K"),
    "heat_release_rate_W_per_m3": (
        "体积放热率 / (W/m³)",
        "Volumetric heat release / (W/m³)",
    ),
    "reaction_heat_W_per_m3_json": (
        "各反应放热率 / (W/m³), JSON",
        "Reaction heat rates / (W/m³), JSON",
    ),
    "map_kind": ("参数图类型", "Map kind"),
    "x_name": ("横轴参数", "x quantity"),
    "x_unit": ("横轴单位", "x unit"),
    "x_value": ("横轴数值", "x value"),
    "y_name": ("纵轴参数", "y quantity"),
    "y_unit": ("纵轴单位", "y unit"),
    "y_value": ("纵轴数值", "y value"),
    "valid": ("有效", "Valid"),
    "issue_mask": ("无效点", "Invalid point"),
    "point_issues": ("工况诊断代码", "Point diagnostic codes"),
    "issue_counts_json": ("诊断计数 JSON", "Diagnostic counts (JSON)"),
    "net_thrust_kN": ("净推力 / kN", "Net thrust / kN"),
    "specific_thrust_N_per_kg_per_s": (
        "比推力（总进口空气）/ (N/(kg/s))",
        "Specific thrust (total inlet air) / (N/(kg/s))",
    ),
    "tsfc_kg_per_kN_h": ("推力耗油率 / (kg/(kN·h))", "TSFC / (kg/(kN·h))"),
}

_DISPLAY_VALUES = {
    "total": ("总参数", "Stagnation (total)"),
    "static": ("静参数", "Static"),
    "core": ("核心流", "Core"),
    "bypass": ("涵道流", "Bypass"),
    "high": ("高压转子", "High-pressure spool"),
    "low": ("低压转子", "Low-pressure spool"),
    "contribution": ("贡献项", "Contribution"),
    "core_momentum_thrust": ("核心流动量推力", "Core momentum thrust"),
    "bypass_momentum_thrust": ("涵道流动量推力", "Bypass momentum thrust"),
    "pressure_thrust": ("压力推力", "Pressure thrust"),
    "ram_drag": ("冲压阻力", "Ram drag"),
    "net_thrust": ("净推力", "Net thrust"),
    "fuel_air_ratio": ("燃油空气比", "Fuel-air ratio"),
    "fuel_mass_flow": ("燃油质量流量", "Fuel mass flow rate"),
    "specific_thrust": (
        "比推力（总进口空气基准）",
        "Specific thrust (total inlet airflow basis)",
    ),
    "tsfc": ("推力耗油率", "Thrust-specific fuel consumption"),
    "jet_power": ("喷流功率", "Jet power"),
    "fuel_chemical_power": ("燃油化学功率", "Fuel chemical power"),
    "propulsive_power": ("推进功率", "Propulsive power"),
    "thermal_efficiency": ("热效率", "Thermal efficiency"),
    "propulsive_efficiency": ("推进效率", "Propulsive efficiency"),
    "overall_efficiency": ("总效率", "Overall efficiency"),
    "high_spool_relative_residual": (
        "高压转子相对残差",
        "High-pressure spool relative residual",
    ),
    "low_spool_relative_residual": (
        "低压转子相对残差",
        "Low-pressure spool relative residual",
    ),
    "actual_overall_pressure_ratio": (
        "实际总压比",
        "Actual overall pressure ratio",
    ),
}


def localized_table(frame: pd.DataFrame, language: str) -> pd.DataFrame:
    """Localize a display copy; CSV schemas and numerical values stay fixed."""

    if language not in ("zh", "en"):
        raise ValueError("language must be 'zh' or 'en'")
    index = 0 if language == "zh" else 1
    display = frame.copy(deep=True)
    for column in ("kind", "spool", "nozzle", "component", "metric"):
        if column in display:
            display[column] = display[column].map(
                lambda value: _DISPLAY_VALUES.get(value, (value, value))[index]
            )
    if "role" in display:
        display["role"] = display["role"].replace(
            {
                "contribution": ("贡献项", "Contribution")[index],
                "total": ("合计", "Total")[index],
            }
        )
    return display.rename(
        columns={
            name: labels[index] for name, labels in _DISPLAY_LABELS.items()
        }
    )


def _require(result: TurbofanResult, *names: str) -> None:
    missing = [name for name in names if getattr(result, name) is None]
    if missing:
        raise ValueError(
            "complete turbofan result required; missing: " + ", ".join(missing)
        )


def _without_unsupported_nox(
    pairs: Iterable[tuple[str, float]], *, supports_nox: bool
) -> tuple[tuple[str, float], ...]:
    if supports_nox:
        return tuple(pairs)
    return tuple(
        (name, value)
        for name, value in pairs
        if name.upper() not in _NOX_FAMILY
    )


def _ordered_species(
    *compositions: Iterable[tuple[str, float]],
) -> tuple[str, ...]:
    names: list[str] = []
    for composition in compositions:
        for name, _ in composition:
            if name not in names:
                names.append(name)
    return tuple(names)


def input_assumptions_payload(
    inputs: TurbofanInputs,
    mechanism_choice: MechanismChoice = "hychem-a2-nox",
) -> dict[str, object]:
    """Return design inputs, mechanism provenance, and study assumptions."""

    if not isinstance(inputs, TurbofanInputs):
        raise TypeError("inputs must be a TurbofanInputs instance")
    payload: dict[str, object] = {
        "model": "two-spool separate-flow turbofan",
        "unit_system": "SI",
        "mechanism": mechanism_metadata_payload(mechanism_choice),
        "study_assumptions": {
            "fuel_temperature": {
                "value_k": inputs.fuel_temperature_k,
                "default_k": 300.0,
                "dashboard_control": False,
                "source": "TurbofanInputs fixed/default assumption",
            },
            "nominal_residence_time": {
                # Keep the legacy export key for existing case readers.
                "is_nominal": False,
                "reason": (
                    "Mean residence time is controlled as reactor mass / mass"
                    " flow rate, with flow updated as reactor mass changes."
                    " The homogeneous reactor does not resolve a"
                    " residence-time distribution."
                ),
            },
            "ui_enforced_research_domain_limits": {
                "note": (
                    "UI-enforced study limits; public solver code-level inputs"
                    " remain subject to their documented validation contracts."
                ),
                "altitude_m": [0.0, 15_000.0],
                "flight_mach": [0.0, 0.9],
                "core_air_mass_flow_kg_s": [5.0, 200.0],
                "bypass_ratio": [0.0, 20.0],
                "fan_pressure_ratio": [1.01, 2.2],
                "overall_pressure_ratio": [2.0, 60.0],
                "turbine_inlet_temperature_k": [1_000.0, 1_800.0],
                "local_equivalence_ratio": [0.5, 1.2],
                "nominal_residence_time_s": [1.0e-4, 5.0e-2],
                "map_resolution": [21, 31, 41, 61],
            },
        },
    }
    payload.update(
        {field.name: getattr(inputs, field.name) for field in fields(inputs)}
    )
    return payload


def station_table(result: TurbofanResult) -> pd.DataFrame:
    """Return station thermodynamic properties in published station order."""

    missing = [
        label for label in STATION_ORDER if label not in result.stations
    ]
    if missing:
        raise ValueError(
            "complete station set required; missing: " + ", ".join(missing)
        )
    rows = []
    for label in STATION_ORDER:
        station = result.station(label)
        rows.append(
            {
                "station": label,
                "kind": station.kind,
                "temperature_K": station.temperature_k,
                "pressure_kPa": station.pressure_pa / 1_000.0,
                "enthalpy_kJ_per_kg": station.enthalpy_j_per_kg / 1_000.0,
                "entropy_kJ_per_kg_K": station.entropy_j_per_kg_k / 1_000.0,
                "density_kg_per_m3": station.density_kg_per_m3,
                "speed_of_sound_m_per_s": station.speed_of_sound_m_s,
                "cp_kJ_per_kg_K": station.cp_j_per_kg_k / 1_000.0,
                "cv_kJ_per_kg_K": station.cv_j_per_kg_k / 1_000.0,
                "gamma_dimensionless": station.gamma,
            }
        )
    return pd.DataFrame(rows)


def spool_table(result: TurbofanResult) -> pd.DataFrame:
    """Return high- and low-spool energy ledgers with total powers in MW."""

    _require(result, "high_spool", "low_spool")
    scale_to_mw = result.inputs.core_air_mass_flow_kg_s / 1.0e6
    rows = []
    for balance in (result.high_spool, result.low_spool):
        assert balance is not None
        rows.append(
            {
                "spool": balance.name,
                "compressor_or_fan_demand_MW": (
                    balance.compressor_or_fan_demand_j_per_kg_core_air
                    * scale_to_mw
                ),
                "turbine_gas_power_MW": (
                    balance.turbine_gas_power_j_per_kg_core_air * scale_to_mw
                ),
                "delivered_shaft_power_MW": (
                    balance.delivered_shaft_power_j_per_kg_core_air
                    * scale_to_mw
                ),
                "mechanical_loss_MW": (
                    balance.mechanical_loss_j_per_kg_core_air * scale_to_mw
                ),
                "residual_power_MW": (
                    balance.residual_j_per_kg_core_air * scale_to_mw
                ),
                "relative_residual_dimensionless": balance.relative_residual,
            }
        )
    return pd.DataFrame(rows)


def nozzle_table(result: TurbofanResult) -> pd.DataFrame:
    """Return core and bypass nozzle operating points with SI-derived units."""

    _require(result, "core_nozzle", "bypass_nozzle")
    rows = []
    for nozzle in (result.core_nozzle, result.bypass_nozzle):
        assert nozzle is not None
        exit_pressure = (
            np.nan
            if nozzle.exit is None
            else nozzle.exit.pressure_pa / 1_000.0
        )
        critical_pressure = (
            np.nan
            if nozzle.critical_pressure_pa is None
            else nozzle.critical_pressure_pa / 1_000.0
        )
        rows.append(
            {
                "nozzle": nozzle.name,
                "mass_flow_kg_per_s": nozzle.mass_flow_kg_s,
                "efficiency_dimensionless": nozzle.efficiency,
                "choked": nozzle.choked,
                "inlet_pressure_kPa": nozzle.inlet.pressure_pa / 1_000.0,
                "critical_pressure_kPa": critical_pressure,
                "exit_pressure_kPa": exit_pressure,
                "exit_velocity_m_per_s": nozzle.exit_velocity_m_s,
                "exit_mach_number_dimensionless": nozzle.exit_mach_number,
                "exit_area_m2": nozzle.exit_area_m2,
                "gross_momentum_thrust_kN": (
                    nozzle.gross_momentum_thrust_n / 1_000.0
                ),
                "pressure_thrust_kN": nozzle.pressure_thrust_n / 1_000.0,
                "gross_thrust_kN": (
                    (nozzle.gross_momentum_thrust_n + nozzle.pressure_thrust_n)
                    / 1_000.0
                ),
                "issues": ";".join(nozzle.issues),
            }
        )
    return pd.DataFrame(rows)


def thrust_table(result: TurbofanResult) -> pd.DataFrame:
    """Return the additive net-thrust ledger in kN."""

    _require(result, "core_nozzle", "bypass_nozzle", "thrust")
    assert result.core_nozzle is not None
    assert result.bypass_nozzle is not None
    assert result.thrust is not None
    thrust = result.thrust
    rows = (
        (
            "core_momentum_thrust",
            "contribution",
            result.core_nozzle.gross_momentum_thrust_n,
        ),
        (
            "bypass_momentum_thrust",
            "contribution",
            result.bypass_nozzle.gross_momentum_thrust_n,
        ),
        ("pressure_thrust", "contribution", thrust.pressure_thrust_n),
        ("ram_drag", "contribution", -thrust.ram_drag_n),
        ("net_thrust", "total", thrust.net_thrust_n),
    )
    return pd.DataFrame(
        {"component": component, "role": role, "value_kN": value / 1_000.0}
        for component, role, value in rows
    )


def metrics_table(
    result: TurbofanResult, *, include_notes: bool = False
) -> pd.DataFrame:
    """Return named propulsion metrics as values paired with units."""

    _require(result, "metrics")
    assert result.metrics is not None
    metrics = result.metrics
    thrust_kn = (
        np.nan
        if result.thrust is None
        else result.thrust.net_thrust_n / 1_000.0
    )
    rows = (
        ("net_thrust", thrust_kn, "kN"),
        ("fuel_air_ratio", metrics.fuel_air_ratio, "kg/kg"),
        ("fuel_mass_flow", metrics.fuel_mass_flow_kg_s, "kg/s"),
        ("specific_thrust", metrics.specific_thrust_n_per_kg_s, "N/(kg/s)"),
        ("tsfc", metrics.tsfc_kg_per_kn_h, "kg/(kN h)"),
        ("jet_power", metrics.jet_power_w / 1.0e6, "MW"),
        ("fuel_chemical_power", metrics.fuel_chemical_power_w / 1.0e6, "MW"),
        ("propulsive_power", metrics.propulsive_power_w / 1.0e6, "MW"),
        (
            "thermal_efficiency",
            (
                None
                if metrics.thermal_efficiency is None
                else metrics.thermal_efficiency * 100.0
            ),
            "%",
        ),
        (
            "propulsive_efficiency",
            (
                None
                if metrics.propulsive_efficiency is None
                else metrics.propulsive_efficiency * 100.0
            ),
            "%",
        ),
        ("overall_efficiency", metrics.overall_efficiency * 100.0, "%"),
        (
            "high_spool_relative_residual",
            metrics.high_spool_relative_residual,
            "-",
        ),
        (
            "low_spool_relative_residual",
            metrics.low_spool_relative_residual,
            "-",
        ),
        (
            "actual_overall_pressure_ratio",
            metrics.actual_overall_pressure_ratio,
            "-",
        ),
    )
    frame = pd.DataFrame(rows, columns=("metric", "value", "unit"))
    if include_notes:
        frame["note"] = ""
        if metrics.efficiency_split_note is not None:
            split_rows = frame["metric"].isin(
                ("thermal_efficiency", "propulsive_efficiency")
            )
            frame.loc[split_rows, "note"] = metrics.efficiency_split_note
    return frame


def equilibrium_species_table(combustion: CombustionResult) -> pd.DataFrame:
    """Return equilibrium composition, omitting unsupported NOx species."""

    if not isinstance(combustion, CombustionResult):
        raise TypeError("combustion must be a CombustionResult")
    mole = _without_unsupported_nox(
        combustion.mole_fractions, supports_nox=combustion.supports_nox
    )
    mass = _without_unsupported_nox(
        combustion.mass_fractions, supports_nox=combustion.supports_nox
    )
    mole_by_species = dict(mole)
    mass_by_species = dict(mass)
    rows = []
    for species in _ordered_species(mole, mass):
        mole_fraction = mole_by_species.get(species, np.nan)
        mass_fraction = mass_by_species.get(species, np.nan)
        rows.append(
            {
                "species": species,
                "mole_fraction_mol_per_mol": mole_fraction,
                "mass_fraction_kg_per_kg": mass_fraction,
                "mole_percent": mole_fraction * 100.0,
                "mass_percent": mass_fraction * 100.0,
            }
        )
    return pd.DataFrame(rows)


def finite_rate_table(result: FiniteRateResult) -> pd.DataFrame:
    """Return finite-rate points with composition and reaction details."""

    if not isinstance(result, FiniteRateResult):
        raise TypeError("result must be a FiniteRateResult")
    filtered_points = tuple(
        (
            _without_unsupported_nox(
                point.wet_ppm, supports_nox=result.supports_nox
            ),
            _without_unsupported_nox(
                point.dry_ppm, supports_nox=result.supports_nox
            ),
            _without_unsupported_nox(
                point.emission_indices_g_per_kg_fuel,
                supports_nox=result.supports_nox,
            ),
        )
        for point in result.points
    )
    wet_species = _ordered_species(*(wet for wet, _, _ in filtered_points))
    dry_species = _ordered_species(*(_dry for _, _dry, _ in filtered_points))
    emissions_species = _ordered_species(
        *(emission for _, _, emission in filtered_points)
    )
    rows: list[dict[str, Any]] = []
    for point, (wet, dry, emission) in zip(
        result.points, filtered_points, strict=True
    ):
        row: dict[str, Any] = {
            "residence_time_s": point.residence_time_s,
            "primary_air_fraction_kg_per_kg": point.primary_air_fraction,
            "primary_temperature_K": point.primary_temperature_k,
            "diluted_temperature_K": point.diluted_temperature_k,
            "heat_release_rate_W_per_m3": point.heat_release_rate_w_per_m3,
            "reaction_heat_W_per_m3_json": json.dumps(
                dict(point.reaction_heat_contributions_w_per_m3),
                allow_nan=False,
                sort_keys=True,
            ),
            "issues": ";".join(point.issues),
        }
        wet_by_species = dict(wet)
        dry_by_species = dict(dry)
        emission_by_species = dict(emission)
        row.update(
            {
                f"wet_{species}_ppm": wet_by_species.get(species, np.nan)
                for species in wet_species
            }
        )
        row.update(
            {
                f"dry_{species}_ppm": dry_by_species.get(species, np.nan)
                for species in dry_species
            }
        )
        row.update(
            {
                f"emission_index_{species}_g_per_kg_fuel": (
                    emission_by_species.get(species, np.nan)
                )
                for species in emissions_species
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def map_table(data: TurbofanMapData) -> pd.DataFrame:
    """Flatten map data in row-major (y, x) order and mask invalid metrics."""

    if not isinstance(data, TurbofanMapData):
        raise TypeError("data must be a TurbofanMapData")
    x_values = np.asarray(data.x_values, dtype=float)
    y_values = np.asarray(data.y_values, dtype=float)
    shape = (y_values.size, x_values.size)
    metric_arrays = {
        "net_thrust_kN": np.asarray(data.net_thrust_kn, dtype=float),
        "specific_thrust_N_per_kg_per_s": np.asarray(
            data.specific_thrust_n_per_kg_s, dtype=float
        ),
        "tsfc_kg_per_kN_h": np.asarray(data.tsfc_kg_per_kn_h, dtype=float),
    }
    valid_mask = np.asarray(data.valid_mask, dtype=bool)
    if x_values.ndim != 1 or y_values.ndim != 1 or valid_mask.shape != shape:
        raise ValueError(
            "map axes and valid mask must define a rectangular grid"
        )
    if any(values.shape != shape for values in metric_arrays.values()):
        raise ValueError("map metric arrays must match the map grid shape")

    issue_counts = dict(data.issue_counts)
    if (
        data.point_issues
        and len(data.point_issues) != x_values.size * y_values.size
    ):
        raise ValueError("point issues must match the map grid")
    x_unit = _AXIS_UNITS.get(data.x_name, "-")
    y_unit = _AXIS_UNITS.get(data.y_name, "-")
    rows = []
    for row_index, y_value in enumerate(y_values):
        for column_index, x_value in enumerate(x_values):
            valid = bool(valid_mask[row_index, column_index])
            row = {
                "map_kind": data.kind,
                "x_name": data.x_name,
                "x_unit": x_unit,
                "x_value": float(x_value),
                "y_name": data.y_name,
                "y_unit": y_unit,
                "y_value": float(y_value),
                "valid": valid,
                "issue_mask": not valid,
                "point_issues": (
                    ";".join(
                        data.point_issues[
                            row_index * x_values.size + column_index
                        ]
                    )
                    if data.point_issues
                    else ""
                ),
                "issue_counts_json": json.dumps(
                    {} if valid else issue_counts,
                    allow_nan=False,
                    sort_keys=True,
                ),
            }
            for name, values in metric_arrays.items():
                row[name] = (
                    float(values[row_index, column_index]) if valid else np.nan
                )
            rows.append(row)
    return pd.DataFrame(rows)


__all__ = [
    "equilibrium_species_table",
    "finite_rate_table",
    "input_assumptions_payload",
    "map_table",
    "metrics_table",
    "nozzle_table",
    "spool_table",
    "station_table",
    "thrust_table",
]
