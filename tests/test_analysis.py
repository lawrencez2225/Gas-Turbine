"""Tests for pressure-ratio sweeps and two-dimensional performance maps."""

from dataclasses import replace

import numpy as np
import pytest

from gas_turbine_cycle.analysis import performance_map, pressure_ratio_sweep
from gas_turbine_cycle.cycle import solve_cycle
from gas_turbine_cycle.models import CycleInputs


def test_pressure_ratio_sweep_uses_requested_domain_and_matches_solver() -> (
    None
):
    inputs = CycleInputs()
    ratios = np.array([2.0, 10.0, 60.0])

    sweep = pressure_ratio_sweep(inputs, pressure_ratios=ratios)

    np.testing.assert_allclose(sweep.pressure_ratios, ratios)
    assert sweep.thermal_efficiency.shape == ratios.shape
    assert sweep.net_work_kj_per_kg.shape == ratios.shape
    assert sweep.ideal_thermal_efficiency.shape == ratios.shape
    reference = solve_cycle(replace(inputs, pressure_ratio=10.0))
    assert sweep.thermal_efficiency[1] == pytest.approx(
        reference.thermal_efficiency, rel=1e-10
    )
    assert sweep.net_work_kj_per_kg[1] == pytest.approx(
        reference.net_work_j_per_kg / 1000.0, rel=1e-10
    )


def test_performance_map_preserves_tit_by_pressure_ratio_orientation() -> None:
    inputs = CycleInputs()
    ratios = np.array([2.0, 10.0, 60.0])
    temperatures = np.array([1000.0, 1400.0])

    result = performance_map(
        inputs,
        pressure_ratios=ratios,
        turbine_inlet_temperatures_k=temperatures,
    )

    assert result.thermal_efficiency.shape == (2, 3)
    assert result.net_work_kj_per_kg.shape == (2, 3)
    np.testing.assert_allclose(result.pressure_ratios, ratios)
    np.testing.assert_allclose(
        result.turbine_inlet_temperatures_k, temperatures
    )
    assert result.valid_mask.dtype == np.bool_


def test_default_domains_use_scientific_project_limits() -> None:
    inputs = CycleInputs()

    sweep = pressure_ratio_sweep(inputs)
    result = performance_map(inputs)

    assert sweep.pressure_ratios[0] == 2.0
    assert sweep.pressure_ratios[-1] == 60.0
    assert result.pressure_ratios.size == 61
    assert result.turbine_inlet_temperatures_k.size == 61
    assert result.turbine_inlet_temperatures_k[0] == 1000.0
    assert result.turbine_inlet_temperatures_k[-1] == 1800.0
