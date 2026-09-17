"""Two-stream conservation, limiting cases and explicit failure checks."""

from dataclasses import replace

import pytest

from gas_turbine_cycle.aet import PerfectAir, TurbojetInputs, solve_turbojet
from gas_turbine_cycle.aet_turbofan import TurbofanInputs, solve_turbofan


def test_default_turbofan_conservation_and_efficiencies():
    inputs = TurbofanInputs()
    result = solve_turbofan(inputs)
    states = {state.label: state for state in result.stations}
    cp = PerfectAir().cp
    core_flow = inputs.core_mass_flow_kg_s
    bypass_flow = core_flow * inputs.bypass_ratio
    assert abs(result.hp_shaft_residual_w) < 1e-7
    assert abs(result.lp_shaft_residual_w) < 1e-7
    assert result.fan_power_w == pytest.approx(
        cp
        * (
            core_flow
            * (states["021"].temperature_k - states["02"].temperature_k)
            + bypass_flow
            * (states["013"].temperature_k - states["02"].temperature_k)
        )
    )
    heat_power = (
        result.fuel_mass_flow_kg_s
        * inputs.fuel_lhv_j_kg
        * inputs.combustion_efficiency
    )
    mechanical_loss = (
        result.hp_turbine_power_w
        + result.lp_turbine_power_w
        - result.compressor_power_w
        - result.fan_power_w
    )
    net_enthalpy_flux = cp * (
        core_flow * (states["07"].temperature_k - states["02"].temperature_k)
        + bypass_flow
        * (states["018"].temperature_k - states["02"].temperature_k)
    )
    assert heat_power - mechanical_loss == pytest.approx(net_enthalpy_flux)
    assert result.net_thrust_n == pytest.approx(
        result.core_net_thrust_n + result.bypass_net_thrust_n
    )
    assert result.net_thrust_n == pytest.approx(
        result.gross_thrust_n - result.ram_drag_n
    )
    assert result.overall_efficiency == pytest.approx(
        result.propulsive_efficiency * result.thermal_efficiency
    )
    assert result.net_thrust_n == pytest.approx(19896.655620537582)
    assert result.tsfc_kg_n_s * 3.6e6 == pytest.approx(59.11309332283153)


def test_zero_bypass_and_unloaded_fan_recover_original_turbojet():
    fan_inputs = TurbofanInputs(
        ambient_temperature_k=288.15,
        ambient_pressure_pa=101325.0,
        overall_pressure_ratio=12,
        bypass_ratio=0,
        fan_pressure_ratio=1,
        core_fan_pressure_ratio=1,
    )
    fan, jet = solve_turbofan(fan_inputs), solve_turbojet(TurbojetInputs())
    assert fan.bypass_nozzle is None
    assert fan.bypass_net_thrust_n == 0
    assert fan.fan_power_w == 0
    for field in (
        "net_thrust_n",
        "fuel_mass_flow_kg_s",
        "tsfc_kg_n_s",
        "propulsive_efficiency",
        "thermal_efficiency",
        "overall_efficiency",
    ):
        assert getattr(fan, field) == pytest.approx(getattr(jet, field))
    for field in (
        "temperature_k",
        "pressure_pa",
        "velocity_m_s",
        "mach",
        "area_m2",
        "mass_flux_kg_s_m2",
        "pressure_thrust_n",
    ):
        assert getattr(fan.core_nozzle, field) == pytest.approx(
            getattr(jet.nozzle, field), rel=1e-12, abs=1e-12
        )


def test_flow_scaling_preserves_intensive_metrics():
    first = solve_turbofan(TurbofanInputs())
    doubled = solve_turbofan(TurbofanInputs(core_mass_flow_kg_s=40))
    for field in ("net_thrust_n", "fan_power_w", "fuel_mass_flow_kg_s"):
        assert getattr(doubled, field) == pytest.approx(
            2 * getattr(first, field)
        )
    assert doubled.core_nozzle.area_m2 == pytest.approx(
        2 * first.core_nozzle.area_m2
    )
    assert doubled.bypass_nozzle.area_m2 == pytest.approx(
        2 * first.bypass_nozzle.area_m2
    )
    assert doubled.tsfc_kg_n_s == pytest.approx(first.tsfc_kg_n_s)


def test_static_thrust_and_underexpanded_pressure_thrust():
    static = solve_turbofan(TurbofanInputs(flight_mach=0))
    assert static.net_thrust_n > 0
    assert static.overall_efficiency == 0
    assert static.propulsive_efficiency == 0
    choked = solve_turbofan(TurbofanInputs(nozzle_mode="convergent"))
    assert choked.pressure_thrust_n > 0
    assert choked.net_thrust_n == pytest.approx(
        choked.momentum_thrust_n + choked.pressure_thrust_n
    )
    assert choked.propulsive_efficiency is None
    assert choked.thermal_efficiency is None
    assert choked.overall_efficiency > 0


def test_different_inner_and_outer_fan_pressure_ratios():
    inputs = TurbofanInputs(core_fan_pressure_ratio=2.0)
    result = solve_turbofan(inputs)
    states = {state.label: state for state in result.stations}
    for label, ratio in (("021", 2.0), ("013", 1.5), ("03", 30.0)):
        assert states[label].pressure_pa / states["02"].pressure_pa == (
            pytest.approx(ratio, rel=1e-12)
        )
    assert abs(result.lp_shaft_residual_w) < 1e-7


@pytest.mark.parametrize(
    "changes",
    [
        {"bypass_ratio": -1},
        {"bypass_ratio": float("nan")},
        {"overall_pressure_ratio": 61},
        {"core_fan_pressure_ratio": 0.5},
        {"core_fan_pressure_ratio": 31},
        {"fan_efficiency": 0},
        {"ambient_pressure_pa": float("inf")},
        {"flight_mach": -0.1},
        {"core_mass_flow_kg_s": 0},
        {"nozzle_mode": "invalid"},
        {"bypass_ratio": 20, "fan_pressure_ratio": 3},
        {"turbine_inlet_temperature_k": 600},
    ],
)
def test_invalid_and_infeasible_designs_raise(changes):
    with pytest.raises(ValueError):
        solve_turbofan(replace(TurbofanInputs(), **changes))
