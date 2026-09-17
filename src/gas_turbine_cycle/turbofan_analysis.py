"""Two-dimensional parametric maps for the equilibrium turbofan solver."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from operator import index
from typing import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from .combustion import create_default_combustion_backend
from .turbofan import solve_turbofan
from .turbofan_models import (
    CombustionBackend,
    TurbofanInputs,
    TurbofanMapData,
    TurbofanResult,
)

FloatArray = NDArray[np.float64]
Solver = Callable[..., TurbofanResult]

ALLOWED_RESOLUTIONS = (21, 31, 41, 61)


def _validate_base_inputs(base_inputs: TurbofanInputs) -> None:
    if not isinstance(base_inputs, TurbofanInputs):
        raise TypeError("base_inputs must be a TurbofanInputs instance")


def _validate_resolution(resolution: int) -> int:
    try:
        checked_resolution = index(resolution)
    except TypeError:
        checked_resolution = -1
    if (
        isinstance(resolution, bool)
        or checked_resolution not in ALLOWED_RESOLUTIONS
    ):
        allowed = ", ".join(str(value) for value in ALLOWED_RESOLUTIONS)
        raise ValueError(f"resolution must be one of: {allowed}")
    return checked_resolution


def _axis(
    values: Sequence[float] | FloatArray | None,
    *,
    name: str,
    lower: float,
    upper: float,
    resolution: int,
) -> FloatArray:
    if values is None:
        return np.linspace(lower, upper, resolution, dtype=float)

    try:
        axis = np.array(values, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{name} must be a one-dimensional numeric axis"
        ) from error
    if axis.ndim != 1 or axis.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional axis")
    if not np.all(np.isfinite(axis)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(axis < lower) or np.any(axis > upper):
        raise ValueError(f"{name} must be within [{lower}, {upper}]")
    return axis


def _parametric_map(
    base_inputs: TurbofanInputs,
    *,
    kind: str,
    x_name: str,
    y_name: str,
    x_values: FloatArray,
    y_values: FloatArray,
    combustion: CombustionBackend | None,
    solver: Solver,
) -> TurbofanMapData:
    map_combustion = combustion
    if map_combustion is None and solver is solve_turbofan:
        map_combustion = create_default_combustion_backend()

    shape = (y_values.size, x_values.size)
    net_thrust_kn = np.full(shape, np.nan, dtype=float)
    specific_thrust = np.full(shape, np.nan, dtype=float)
    tsfc = np.full(shape, np.nan, dtype=float)
    valid_mask = np.zeros(shape, dtype=bool)
    issue_counts: Counter[str] = Counter()

    for row, y_value in enumerate(y_values):
        for column, x_value in enumerate(x_values):
            candidate = replace(
                base_inputs,
                **{x_name: float(x_value), y_name: float(y_value)},
            )
            result = solver(candidate, combustion=map_combustion)
            if result.valid:
                valid_mask[row, column] = True
                net_thrust_kn[row, column] = (
                    result.thrust.net_thrust_n / 1_000.0
                )
                specific_thrust[row, column] = (
                    result.metrics.specific_thrust_n_per_kg_s
                )
                tsfc[row, column] = result.metrics.tsfc_kg_per_kn_h
            else:
                issue_counts.update(result.issues)

    return TurbofanMapData(
        kind=kind,
        x_name=x_name,
        y_name=y_name,
        x_values=x_values,
        y_values=y_values,
        net_thrust_kn=net_thrust_kn,
        specific_thrust_n_per_kg_s=specific_thrust,
        tsfc_kg_per_kn_h=tsfc,
        valid_mask=valid_mask,
        issue_counts=tuple(sorted(issue_counts.items())),
    )


def bpr_fpr_map(
    base_inputs: TurbofanInputs,
    *,
    bypass_ratios: Sequence[float] | FloatArray | None = None,
    fan_pressure_ratios: Sequence[float] | FloatArray | None = None,
    resolution: int = 31,
    combustion: CombustionBackend | None = None,
    solver: Solver = solve_turbofan,
) -> TurbofanMapData:
    """Map bypass ratio (rows) against fan pressure ratio (columns)."""
    _validate_base_inputs(base_inputs)
    checked_resolution = _validate_resolution(resolution)
    x_values = _axis(
        fan_pressure_ratios,
        name="fan_pressure_ratios",
        lower=1.01,
        upper=2.2,
        resolution=checked_resolution,
    )
    y_values = _axis(
        bypass_ratios,
        name="bypass_ratios",
        lower=0.0,
        upper=20.0,
        resolution=checked_resolution,
    )
    return _parametric_map(
        base_inputs,
        kind="bpr_fpr",
        x_name="fan_pressure_ratio",
        y_name="bypass_ratio",
        x_values=x_values,
        y_values=y_values,
        combustion=combustion,
        solver=solver,
    )


def opr_tit_map(
    base_inputs: TurbofanInputs,
    *,
    overall_pressure_ratios: Sequence[float] | FloatArray | None = None,
    turbine_inlet_temperatures_k: Sequence[float] | FloatArray | None = None,
    resolution: int = 31,
    combustion: CombustionBackend | None = None,
    solver: Solver = solve_turbofan,
) -> TurbofanMapData:
    """Map turbine inlet temperature (rows) against overall pressure ratio."""
    _validate_base_inputs(base_inputs)
    checked_resolution = _validate_resolution(resolution)
    x_values = _axis(
        overall_pressure_ratios,
        name="overall_pressure_ratios",
        lower=2.0,
        upper=60.0,
        resolution=checked_resolution,
    )
    y_values = _axis(
        turbine_inlet_temperatures_k,
        name="turbine_inlet_temperatures_k",
        lower=1_000.0,
        upper=1_800.0,
        resolution=checked_resolution,
    )
    return _parametric_map(
        base_inputs,
        kind="opr_tit",
        x_name="overall_pressure_ratio",
        y_name="turbine_inlet_temperature_k",
        x_values=x_values,
        y_values=y_values,
        combustion=combustion,
        solver=solver,
    )


def altitude_mach_map(
    base_inputs: TurbofanInputs,
    *,
    altitudes_m: Sequence[float] | FloatArray | None = None,
    flight_mach_numbers: Sequence[float] | FloatArray | None = None,
    resolution: int = 31,
    combustion: CombustionBackend | None = None,
    solver: Solver = solve_turbofan,
) -> TurbofanMapData:
    """Map altitude against Mach with ISA, ignoring design ambient mode."""
    _validate_base_inputs(base_inputs)
    checked_resolution = _validate_resolution(resolution)
    x_values = _axis(
        flight_mach_numbers,
        name="flight_mach_numbers",
        lower=0.0,
        upper=0.9,
        resolution=checked_resolution,
    )
    y_values = _axis(
        altitudes_m,
        name="altitudes_m",
        lower=0.0,
        upper=15_000.0,
        resolution=checked_resolution,
    )
    return _parametric_map(
        replace(base_inputs, ambient_mode="isa"),
        kind="altitude_mach",
        x_name="flight_mach",
        y_name="altitude_m",
        x_values=x_values,
        y_values=y_values,
        combustion=combustion,
        solver=solver,
    )


__all__ = [
    "ALLOWED_RESOLUTIONS",
    "altitude_mach_map",
    "bpr_fpr_map",
    "opr_tit_map",
]
