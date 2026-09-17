"""Independent textbook limits and conservation tests for teaching models."""

from dataclasses import replace
from math import sqrt

import numpy as np
import pytest

from gas_turbine_cycle.aet import (
    PerfectAir,
    TurbojetInputs,
    nondimensional_flow,
    solve_nozzle,
    solve_turbojet,
    total_from_static,
)
from gas_turbine_cycle.cycle import solve_cycle
from gas_turbine_cycle.models import CycleInputs


@pytest.mark.parametrize("rp", [2, 10, 40, 60])
def test_constant_cp_ideal_matches_closed_form(rp):
    result = solve_cycle(
        CycleInputs(pressure_ratio=rp), PerfectAir(), ideal=True
    )
    assert result.valid
    assert result.thermal_efficiency == pytest.approx(
        1 - rp ** (-2 / 7), abs=1e-12
    )
    assert result.state("2").temperature_k == pytest.approx(
        288.15 * rp ** (2 / 7)
    )


@pytest.mark.parametrize("eta,expected", [(0.9, 0.47), (0.85, 0.37)])
def test_lecture_4_slide_37_rounded_efficiencies(eta, expected):
    r = solve_cycle(
        CycleInputs(
            pressure_ratio=40,
            turbine_inlet_temperature_k=288.15 * 5.5,
            compressor_efficiency=eta,
            turbine_efficiency=eta,
        ),
        PerfectAir(),
    )
    assert r.valid
    assert r.thermal_efficiency == pytest.approx(expected, abs=0.006)


def test_total_static_energy_and_pressure():
    gas = PerfectAir()
    t0, p0, v = total_from_static(250, 25000, 0.8, gas)
    assert t0 == pytest.approx(282)
    assert p0 / 25000 == pytest.approx(1.128**3.5)
    assert gas.cp * (t0 - 250) == pytest.approx(v * v / 2)
    assert total_from_static(250, 25000, 0) == (250, 25000, 0)


def test_property_inverse_consistency():
    gas = PerfectAir()
    s = gas.state_tp("x", temperature_k=1300, pressure_pa=1234567)
    assert gas.state_ps(
        "x", pressure_pa=s.pressure_pa, entropy_j_per_kg_k=s.entropy_j_per_kg_k
    ).temperature_k == pytest.approx(1300)
    assert gas.state_ph(
        "x", pressure_pa=s.pressure_pa, enthalpy_j_per_kg=s.enthalpy_j_per_kg
    ).temperature_k == pytest.approx(1300)


def test_textbook_flow_peak():
    assert nondimensional_flow(1) == pytest.approx(1.2810152559)
    assert all(
        nondimensional_flow(float(m)) <= nondimensional_flow(1) + 1e-12
        for m in np.linspace(0, 3, 301)
    )


def test_choking_mass_flux_and_energy():
    gas = PerfectAir()
    n = solve_nozzle(900, 300000, 101325, 20)
    expected_flux = 300000 / sqrt(900) * sqrt(1.4 / 287) * (2 / 2.4) ** 3
    assert n.choked
    assert n.mach == pytest.approx(1)
    assert n.critical_pressure_pa / 300000 == pytest.approx(0.5282817877)
    assert n.mass_flux_kg_s_m2 == pytest.approx(expected_flux)
    assert n.area_m2 * n.mass_flux_kg_s_m2 == pytest.approx(20)
    assert gas.cp * n.temperature_k + n.velocity_m_s**2 / 2 == pytest.approx(
        gas.cp * 900
    )
    assert solve_nozzle(
        900, 300000, 50000, 20
    ).mass_flux_kg_s_m2 == pytest.approx(n.mass_flux_kg_s_m2)


def test_nozzle_transition_is_continuous():
    critical = 300000 * (2 / 2.4) ** 3.5
    left = solve_nozzle(900, 300000, critical * (1 - 1e-8), 20)
    right = solve_nozzle(900, 300000, critical * (1 + 1e-8), 20)
    assert left.choked and not right.choked
    assert left.mass_flux_kg_s_m2 == pytest.approx(right.mass_flux_kg_s_m2)
    assert left.pressure_thrust_n == pytest.approx(0, abs=1e-3)


def test_unchoked_and_fully_expanded_models():
    n = solve_nozzle(900, 150000, 101325, 20)
    assert not n.choked and n.mach < 1 and n.pressure_thrust_n == 0
    ideal = solve_nozzle(900, 300000, 101325, 20, "fully_expanded")
    assert ideal.choked and ideal.mach > 1 and ideal.pressure_thrust_n == 0
    assert ideal.area_m2 > solve_nozzle(900, 300000, 101325, 20).area_m2


@pytest.mark.parametrize("fuel_mass", [False, True])
def test_turbojet_balances_and_thrust(fuel_mass):
    i = TurbojetInputs(include_fuel_mass=fuel_mass)
    r = solve_turbojet(i)
    gas = PerfectAir()
    t02, t03, t04, t05, t07 = [s.temperature_k for s in r.stations]
    ma, me, mf = (
        i.air_mass_flow_kg_s,
        r.exhaust_mass_flow_kg_s,
        r.fuel_mass_flow_kg_s,
    )
    assert (
        ma * gas.cp * t03 + i.combustion_efficiency * mf * i.fuel_lhv_j_kg
        == pytest.approx(me * gas.cp * t04)
    )
    assert i.mechanical_efficiency * me * gas.cp * (
        t04 - t05
    ) == pytest.approx(ma * gas.cp * (t03 - t02))
    assert abs(r.shaft_residual_w) < 1e-6
    assert r.net_thrust_n == pytest.approx(
        r.momentum_thrust_n + r.pressure_thrust_n
    )
    assert r.net_thrust_n == pytest.approx(r.gross_thrust_n - r.ram_drag_n)
    assert r.net_thrust_n > 0
    assert r.nozzle.pressure_thrust_n == 0
    assert r.propulsive_efficiency * r.thermal_efficiency == pytest.approx(
        r.overall_efficiency
    )
    if not fuel_mass:
        assert r.propulsive_efficiency == pytest.approx(
            2
            * r.flight_velocity_m_s
            / (r.flight_velocity_m_s + r.nozzle.velocity_m_s)
        )
    for value in (
        r.propulsive_efficiency,
        r.thermal_efficiency,
        r.overall_efficiency,
    ):
        assert 0 < value < 1


def test_underexpanded_does_not_misuse_froude_efficiency():
    r = solve_turbojet(TurbojetInputs(nozzle_mode="convergent"))
    assert r.nozzle.choked and r.nozzle.mach == pytest.approx(1)
    assert r.pressure_thrust_n > 0
    assert r.propulsive_efficiency is None and r.thermal_efficiency is None
    assert r.overall_efficiency > 0


def test_static_thrust_does_not_mean_propulsive_power():
    r = solve_turbojet(TurbojetInputs(flight_mach=0))
    assert r.net_thrust_n > 0
    assert r.overall_efficiency == r.propulsive_efficiency == 0
    assert r.thermal_efficiency > 0


def test_flow_scaling_changes_thrust_not_efficiency_or_tsfc():
    a = solve_turbojet(TurbojetInputs())
    b = solve_turbojet(TurbojetInputs(air_mass_flow_kg_s=40))
    assert b.net_thrust_n == pytest.approx(2 * a.net_thrust_n)
    assert b.nozzle.area_m2 == pytest.approx(2 * a.nozzle.area_m2)
    assert b.tsfc_kg_n_s == pytest.approx(a.tsfc_kg_n_s)
    assert b.overall_efficiency == pytest.approx(a.overall_efficiency)


@pytest.mark.parametrize(
    "field,value",
    [
        ("flight_mach", -1),
        ("pressure_ratio", 61),
        ("compressor_efficiency", 0),
        ("turbine_efficiency", 1.1),
        ("ambient_pressure_pa", float("nan")),
        ("air_mass_flow_kg_s", 0),
        ("nozzle_mode", "invalid"),
    ],
)
def test_invalid_jet_inputs_rejected(field, value):
    with pytest.raises(ValueError):
        solve_turbojet(replace(TurbojetInputs(), **{field: value}))


def test_infeasible_high_pressure_ratio_rejected():
    with pytest.raises(ValueError):
        solve_turbojet(
            TurbojetInputs(
                pressure_ratio=60,
                turbine_inlet_temperature_k=1000,
                compressor_efficiency=0.7,
                turbine_efficiency=0.7,
            )
        )


def test_nozzle_cannot_expand_against_higher_ambient():
    with pytest.raises(ValueError):
        solve_nozzle(900, 100000, 101325, 20)


def test_finite_fuel_mass_efficiency_split_is_not_clipped_to_one():
    r = solve_turbojet(
        TurbojetInputs(
            include_fuel_mass=True,
            flight_mach=1.2,
            pressure_ratio=14,
            turbine_inlet_temperature_k=1000,
        )
    )
    assert r.net_thrust_n > 0 and r.pressure_thrust_n == 0
    assert r.propulsive_efficiency is None
    assert r.thermal_efficiency is None
    assert 0 < r.overall_efficiency < 1


def test_existing_default_design_points_remain_unchanged():
    """Pin the pre-turbofan outputs, not rounded UI display values."""
    jet = solve_turbojet(TurbojetInputs())
    assert jet.net_thrust_n == pytest.approx(12012.512897893066, rel=1e-12)
    assert jet.fuel_mass_flow_kg_s == pytest.approx(
        0.34431794595535165, rel=1e-12
    )
    assert jet.overall_efficiency == pytest.approx(
        0.2208564146947769, rel=1e-12
    )
    assert jet.tsfc_kg_n_s == pytest.approx(2.8663273778107098e-05, rel=1e-12)
    cycle = solve_cycle(CycleInputs())
    assert cycle.valid
    assert cycle.thermal_efficiency == pytest.approx(
        0.35123413348873983, rel=1e-10
    )
    assert cycle.net_work_j_per_kg == pytest.approx(
        320125.5353529775, rel=1e-10
    )
