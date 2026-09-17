"""Parametric analysis for the variable-property Brayton cycle."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from .cycle import (
    PRESSURE_RATIO_MAX,
    PRESSURE_RATIO_MIN,
    PropertyProvider,
    solve_cycle,
)
from .models import CycleInputs
from .thermodynamics import AirProperties

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class SweepData:
    """One-dimensional pressure-ratio sweep for actual and ideal cycles."""

    pressure_ratios: FloatArray
    thermal_efficiency: FloatArray
    net_work_kj_per_kg: FloatArray
    ideal_thermal_efficiency: FloatArray
    ideal_net_work_kj_per_kg: FloatArray
    valid_mask: BoolArray


@dataclass(frozen=True, slots=True)
class PerformanceMapData:
    """Two-dimensional actual-cycle response surface."""

    pressure_ratios: FloatArray
    turbine_inlet_temperatures_k: FloatArray
    thermal_efficiency: FloatArray
    net_work_kj_per_kg: FloatArray
    valid_mask: BoolArray


def pressure_ratio_sweep(
    base_inputs: CycleInputs,
    *,
    pressure_ratios: Sequence[float] | FloatArray | None = None,
    properties: PropertyProvider | None = None,
) -> SweepData:
    """Evaluate actual and ideal cycles from pressure ratio 2 through 60."""

    ratios = _axis(
        pressure_ratios,
        default=np.linspace(PRESSURE_RATIO_MIN, PRESSURE_RATIO_MAX, 117),
        lower=PRESSURE_RATIO_MIN,
        upper=PRESSURE_RATIO_MAX,
        name="pressure ratio",
    )
    air = properties if properties is not None else AirProperties()
    actual_efficiency = np.full(ratios.shape, np.nan, dtype=float)
    actual_net_work = np.full(ratios.shape, np.nan, dtype=float)
    ideal_efficiency = np.full(ratios.shape, np.nan, dtype=float)
    ideal_net_work = np.full(ratios.shape, np.nan, dtype=float)
    valid = np.zeros(ratios.shape, dtype=bool)

    for index, ratio in enumerate(ratios):
        inputs = replace(base_inputs, pressure_ratio=float(ratio))
        actual = solve_cycle(inputs, properties=air)
        ideal = solve_cycle(inputs, properties=air, ideal=True)
        if actual.valid:
            valid[index] = True
            actual_efficiency[index] = actual.thermal_efficiency
            actual_net_work[index] = actual.net_work_j_per_kg / 1000.0
        if ideal.valid:
            ideal_efficiency[index] = ideal.thermal_efficiency
            ideal_net_work[index] = ideal.net_work_j_per_kg / 1000.0

    return SweepData(
        pressure_ratios=ratios,
        thermal_efficiency=actual_efficiency,
        net_work_kj_per_kg=actual_net_work,
        ideal_thermal_efficiency=ideal_efficiency,
        ideal_net_work_kj_per_kg=ideal_net_work,
        valid_mask=valid,
    )


def performance_map(
    base_inputs: CycleInputs,
    *,
    pressure_ratios: Sequence[float] | FloatArray | None = None,
    turbine_inlet_temperatures_k: Sequence[float] | FloatArray | None = None,
    properties: PropertyProvider | None = None,
) -> PerformanceMapData:
    """Evaluate a 61 by 61 pressure-ratio/TIT performance response surface."""

    ratios = _axis(
        pressure_ratios,
        default=np.linspace(PRESSURE_RATIO_MIN, PRESSURE_RATIO_MAX, 61),
        lower=PRESSURE_RATIO_MIN,
        upper=PRESSURE_RATIO_MAX,
        name="pressure ratio",
    )
    temperatures = _axis(
        turbine_inlet_temperatures_k,
        default=np.linspace(1000.0, 1800.0, 61),
        lower=1000.0,
        upper=1800.0,
        name="turbine inlet temperature",
    )
    air = properties if properties is not None else AirProperties()
    shape = (temperatures.size, ratios.size)
    efficiency = np.full(shape, np.nan, dtype=float)
    net_work = np.full(shape, np.nan, dtype=float)
    valid = np.zeros(shape, dtype=bool)

    for row, temperature_k in enumerate(temperatures):
        for column, ratio in enumerate(ratios):
            result = solve_cycle(
                replace(
                    base_inputs,
                    pressure_ratio=float(ratio),
                    turbine_inlet_temperature_k=float(temperature_k),
                ),
                properties=air,
            )
            if result.valid:
                valid[row, column] = True
                efficiency[row, column] = result.thermal_efficiency
                net_work[row, column] = result.net_work_j_per_kg / 1000.0

    return PerformanceMapData(
        pressure_ratios=ratios,
        turbine_inlet_temperatures_k=temperatures,
        thermal_efficiency=efficiency,
        net_work_kj_per_kg=net_work,
        valid_mask=valid,
    )


def _axis(
    values: Sequence[float] | FloatArray | None,
    *,
    default: FloatArray,
    lower: float,
    upper: float,
    name: str,
) -> FloatArray:
    array = np.asarray(default if values is None else values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(
            f"{name} axis must be a non-empty one-dimensional sequence"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} axis contains a non-finite value")
    if np.any((array < lower) | (array > upper)):
        raise ValueError(f"{name} axis must remain in [{lower:g}, {upper:g}]")
    return array.copy()
