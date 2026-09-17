from __future__ import annotations

from dataclasses import replace

import pytest

from gas_turbine_cycle.cycle import solve_cycle
from gas_turbine_cycle.models import CycleInputs


@pytest.fixture(scope="module")
def actual_cycle():
    return solve_cycle(CycleInputs())


def test_actual_cycle_solves_the_four_states(actual_cycle) -> None:
    assert actual_cycle.valid, actual_cycle.issues
    assert tuple(actual_cycle.states) == ("1", "2", "3", "4")
    assert actual_cycle.state("1").pressure_pa == pytest.approx(101_325.0)
    assert actual_cycle.state("2").pressure_pa == pytest.approx(1_013_250.0)
    assert actual_cycle.state("3").temperature_k == pytest.approx(1_400.0)
    assert actual_cycle.state("4").pressure_pa == pytest.approx(101_325.0)


def test_actual_cycle_obeys_component_efficiency_definitions(
    actual_cycle,
) -> None:
    state_1 = actual_cycle.state("1")
    state_2 = actual_cycle.state("2")
    state_3 = actual_cycle.state("3")
    state_4 = actual_cycle.state("4")

    compressor_efficiency = (
        actual_cycle.compressor_isentropic_outlet.enthalpy_j_per_kg
        - state_1.enthalpy_j_per_kg
    ) / (state_2.enthalpy_j_per_kg - state_1.enthalpy_j_per_kg)
    turbine_efficiency = (
        state_3.enthalpy_j_per_kg - state_4.enthalpy_j_per_kg
    ) / (
        state_3.enthalpy_j_per_kg
        - actual_cycle.turbine_isentropic_outlet.enthalpy_j_per_kg
    )

    assert compressor_efficiency == pytest.approx(0.85, rel=1e-10)
    assert turbine_efficiency == pytest.approx(0.90, rel=1e-10)


def test_cycle_metrics_are_positive_and_close_the_first_law(
    actual_cycle,
) -> None:
    assert actual_cycle.compressor_work_j_per_kg > 0.0
    assert actual_cycle.turbine_work_j_per_kg > 0.0
    assert actual_cycle.net_work_j_per_kg > 0.0
    assert actual_cycle.heat_input_j_per_kg > 0.0
    assert actual_cycle.heat_rejected_j_per_kg > 0.0
    assert 0.0 < actual_cycle.thermal_efficiency < 1.0
    assert 0.0 < actual_cycle.back_work_ratio < 1.0
    assert abs(actual_cycle.energy_residual_j_per_kg) < 1e-7
    assert actual_cycle.normalized_energy_residual <= 1e-8


def test_actual_adiabatic_components_do_not_destroy_entropy(
    actual_cycle,
) -> None:
    assert actual_cycle.compressor_entropy_generation_j_per_kg_k >= -1e-4
    assert actual_cycle.turbine_entropy_generation_j_per_kg_k >= -1e-4


def test_ideal_comparison_uses_unit_component_efficiencies() -> None:
    inputs = CycleInputs()
    actual = solve_cycle(inputs)
    ideal = solve_cycle(inputs, ideal=True)

    assert ideal.valid, ideal.issues
    assert ideal.mode == "ideal"
    assert ideal.state("2").enthalpy_j_per_kg == pytest.approx(
        ideal.compressor_isentropic_outlet.enthalpy_j_per_kg,
        rel=1e-11,
    )
    assert ideal.state("4").enthalpy_j_per_kg == pytest.approx(
        ideal.turbine_isentropic_outlet.enthalpy_j_per_kg,
        rel=1e-11,
    )
    assert ideal.compressor_entropy_generation_j_per_kg_k == pytest.approx(
        0.0, abs=1e-6
    )
    assert ideal.turbine_entropy_generation_j_per_kg_k == pytest.approx(
        0.0, abs=1e-6
    )
    assert ideal.thermal_efficiency > actual.thermal_efficiency
    assert ideal.net_work_j_per_kg > actual.net_work_j_per_kg


@pytest.mark.parametrize("pressure_ratio", [1.999, 60.001])
def test_pressure_ratio_outside_two_to_sixty_is_rejected(
    pressure_ratio,
) -> None:
    result = solve_cycle(replace(CycleInputs(), pressure_ratio=pressure_ratio))

    assert not result.valid
    assert "PRESSURE_RATIO_RANGE" in result.issues
    assert result.states == {}


@pytest.mark.parametrize("pressure_ratio", [2.0, 60.0])
def test_pressure_ratio_endpoints_are_accepted(pressure_ratio) -> None:
    result = solve_cycle(replace(CycleInputs(), pressure_ratio=pressure_ratio))

    assert "PRESSURE_RATIO_RANGE" not in result.issues
    assert result.state("2").pressure_pa == pytest.approx(
        pressure_ratio * result.state("1").pressure_pa
    )
