"""Focused acceptance tests for nozzle propulsion and turbofan ledgers."""

from __future__ import annotations

from dataclasses import replace

import pytest
from turbofan_fakes import ConstantIdealGasBackend

from gas_turbine_cycle.propulsion import (
    PropulsionError,
    compute_thrust_breakdown,
    compute_turbofan_metrics,
    solve_converging_nozzle,
)
from gas_turbine_cycle.turbofan_models import (
    FlowStation,
    NozzleResult,
    SpoolBalance,
)


class SpyBackend:
    def __init__(self, backend: ConstantIdealGasBackend | None = None) -> None:
        self.backend = backend or ConstantIdealGasBackend()
        self.calls: list[tuple[str, dict[str, object]]] = []

    def state_sp(self, label: str, **kwargs: object) -> FlowStation:
        self.calls.append(("state_sp", kwargs))
        return self.backend.state_sp(label, **kwargs)  # type: ignore[arg-type]

    def state_hp(self, label: str, **kwargs: object) -> FlowStation:
        self.calls.append(("state_hp", kwargs))
        return self.backend.state_hp(label, **kwargs)  # type: ignore[arg-type]


class UnbracketableBackend(SpyBackend):
    def state_hp(self, label: str, **kwargs: object) -> FlowStation:
        state = super().state_hp(label, **kwargs)
        return replace(state, speed_of_sound_m_s=1e-300)


class InvalidExitBackend(SpyBackend):
    def state_hp(self, label: str, **kwargs: object) -> FlowStation:
        state = super().state_hp(label, **kwargs)
        return replace(state, density_kg_per_m3=0.0)


class WrongPressureBackend(SpyBackend):
    def state_hp(self, label: str, **kwargs: object) -> FlowStation:
        state = super().state_hp(label, **kwargs)
        return replace(state, pressure_pa=0.9 * state.pressure_pa)


class WrongCompositionBackend(SpyBackend):
    def state_hp(self, label: str, **kwargs: object) -> FlowStation:
        state = super().state_hp(label, **kwargs)
        return replace(state, mass_fractions=(("AR", 1.0),))


@pytest.fixture
def gas() -> ConstantIdealGasBackend:
    return ConstantIdealGasBackend()


def total(
    gas: ConstantIdealGasBackend, pressure_pa: float = 300_000.0
) -> FlowStation:
    return gas.state_tp(
        "5",
        temperature_k=900.0,
        pressure_pa=pressure_pa,
        mass_fractions=(("N2", 0.77), ("O2", 0.23)),
        kind="total",
    )


def nozzle(
    *,
    velocity: float,
    pressure: float,
    area: float,
    momentum: float,
    pressure_thrust: float,
    mass_flow: float = 10.0,
) -> NozzleResult:
    exit_state = FlowStation(
        "8",
        "static",
        500.0,
        pressure,
        500_000.0,
        1.0,
        0.7,
        400.0,
        1_000.0,
        714.0,
    )
    return NozzleResult(
        "n",
        exit_state,
        exit_state,
        mass_flow,
        0.98,
        pressure_thrust != 0,
        pressure if pressure_thrust else None,
        velocity,
        velocity / 400.0,
        area,
        momentum,
        pressure_thrust,
    )


def spool(name: str, residual: float) -> SpoolBalance:
    return SpoolBalance(name, 1.0, 1.0, 1.0, 0.0, residual, residual / 10.0)


def solve(gas: ConstantIdealGasBackend, **kwargs: object) -> NozzleResult:
    return solve_converging_nozzle(
        kwargs.pop("inlet", total(gas)),
        ambient_pressure_pa=kwargs.pop("ambient_pressure_pa", 100_000.0),
        mass_flow_kg_s=kwargs.pop("mass_flow_kg_s", 10.0),
        isentropic_efficiency=kwargs.pop("isentropic_efficiency", 1.0),
        properties=kwargs.pop("properties", gas),
        nozzle_name="core",
        outlet_label="8",
        **kwargs,
    )


def test_choked_nozzle_matches_analytic_critical_pressure_and_mach(
    gas,
):
    inlet = total(gas, 500_000.0)
    result = solve(gas, inlet=inlet, ambient_pressure_pa=100_000.0)
    expected_pressure = inlet.pressure_pa * (2 / (inlet.gamma + 1)) ** (
        inlet.gamma / (inlet.gamma - 1)
    )
    assert result.choked
    assert result.critical_pressure_pa == pytest.approx(
        expected_pressure, rel=1e-9
    )
    assert result.exit_mach_number == pytest.approx(1.0, rel=1e-9)
    assert result.exit is not None and result.exit.pressure_pa >= 100_000.0


def test_unchoked_nozzle_matches_ambient_and_efficiency_affects_velocity(
    gas,
):
    inlet = total(gas, 120_000.0)
    ideal = solve(
        gas,
        inlet=inlet,
        ambient_pressure_pa=100_000.0,
        isentropic_efficiency=1.0,
    )
    lossy = solve(
        gas,
        inlet=inlet,
        ambient_pressure_pa=100_000.0,
        isentropic_efficiency=0.8,
    )
    assert not ideal.choked and ideal.exit is not None
    assert ideal.exit.pressure_pa == 100_000.0
    assert ideal.pressure_thrust_n == 0.0
    assert lossy.exit_velocity_m_s < ideal.exit_velocity_m_s


def test_nozzle_static_exit_preserves_metadata_and_exact_flow_identities(gas):
    result = solve(gas, mass_flow_kg_s=12.5)
    assert result.exit is not None
    assert result.exit.kind == "static"
    assert result.exit.label == "8"
    assert result.exit.mass_fractions == total(gas).mass_fractions
    assert result.exit_area_m2 == pytest.approx(
        12.5 / (result.exit.density_kg_per_m3 * result.exit_velocity_m_s)
    )
    assert result.gross_momentum_thrust_n == pytest.approx(
        12.5 * result.exit_velocity_m_s
    )
    assert result.pressure_thrust_n == pytest.approx(
        (result.exit.pressure_pa - 100_000.0) * result.exit_area_m2
    )


def test_zero_flow_skips_backend_without_available_pressure_ratio(
    gas,
):
    backend = SpyBackend(gas)
    result = solve(
        gas,
        inlet=total(gas, 100_000.0),
        mass_flow_kg_s=0.0,
        properties=backend,
    )
    assert (
        result.exit is None
        and not result.choked
        and result.critical_pressure_pa is None
    )
    assert (
        result.exit_velocity_m_s,
        result.exit_mach_number,
        result.exit_area_m2,
        result.gross_momentum_thrust_n,
        result.pressure_thrust_n,
    ) == (0.0,) * 5
    assert backend.calls == []


def test_nozzle_invalid_inputs_fail_before_backend(
    gas,
):
    backend = SpyBackend(gas)
    with pytest.raises(PropulsionError) as error:
        solve(gas, inlet=total(gas, 100_000.0), properties=backend)
    assert error.value.code == "NO_AVAILABLE_NOZZLE_PRESSURE_RATIO"
    assert backend.calls == []
    for kwargs in (
        {"ambient_pressure_pa": float("nan")},
        {"ambient_pressure_pa": float("inf")},
        {"ambient_pressure_pa": 0.0},
        {"mass_flow_kg_s": float("nan")},
        {"mass_flow_kg_s": float("inf")},
        {"mass_flow_kg_s": -1.0},
        {"isentropic_efficiency": 0.0},
        {"isentropic_efficiency": float("inf")},
        {"inlet": replace(total(gas), kind="static")},
        {"inlet": replace(total(gas), density_kg_per_m3=0.0)},
        {"inlet": replace(total(gas), speed_of_sound_m_s=float("nan"))},
    ):
        backend.calls.clear()
        with pytest.raises((PropulsionError, ValueError)):
            solve(gas, properties=backend, **kwargs)
        assert backend.calls == []


def test_unbracketable_choked_root_has_stable_error_code(gas):
    with pytest.raises(PropulsionError) as error:
        solve(gas, properties=UnbracketableBackend(gas))
    assert error.value.code == "NOZZLE_CRITICAL_PRESSURE_NOT_BRACKETED"


def test_thrust_breakdown_obeys_all_six_ledger_identities():
    core = nozzle(
        velocity=500.0,
        pressure=120_000.0,
        area=0.1,
        momentum=5_000.0,
        pressure_thrust=2_000.0,
    )
    bypass = nozzle(
        velocity=300.0,
        pressure=100_000.0,
        area=0.2,
        momentum=6_000.0,
        pressure_thrust=0.0,
        mass_flow=20.0,
    )
    result = compute_thrust_breakdown(
        core, bypass, inlet_air_mass_flow_kg_s=30.0, flight_velocity_m_s=200.0
    )
    assert (
        result.gross_momentum_thrust_n
        == core.gross_momentum_thrust_n + bypass.gross_momentum_thrust_n
    )
    assert (
        result.pressure_thrust_n
        == core.pressure_thrust_n + bypass.pressure_thrust_n
    )
    assert (
        result.gross_thrust_n
        == result.gross_momentum_thrust_n + result.pressure_thrust_n
    )
    assert result.ram_drag_n == 6_000.0
    assert (
        result.net_momentum_thrust_n
        == result.gross_momentum_thrust_n - result.ram_drag_n
    )
    assert result.net_thrust_n == result.gross_thrust_n - result.ram_drag_n
    assert (
        compute_thrust_breakdown(
            core,
            bypass,
            inlet_air_mass_flow_kg_s=30.0,
            flight_velocity_m_s=0.0,
        ).ram_drag_n
        == 0.0
    )


def test_metrics_kinetic_and_pressure_power_and_efficiency_identities():
    core = nozzle(
        velocity=500.0,
        pressure=120_000.0,
        area=0.1,
        momentum=5_100.0,
        pressure_thrust=2_000.0,
        mass_flow=10.2,
    )
    bypass = nozzle(
        velocity=300.0,
        pressure=100_000.0,
        area=0.2,
        momentum=6_000.0,
        pressure_thrust=0.0,
        mass_flow=20.0,
    )
    thrust = compute_thrust_breakdown(
        core, bypass, inlet_air_mass_flow_kg_s=30.0, flight_velocity_m_s=200.0
    )
    result = compute_turbofan_metrics(
        fuel_air_ratio=0.02,
        core_air_mass_flow_kg_s=10.0,
        inlet_air_mass_flow_kg_s=30.0,
        flight_velocity_m_s=200.0,
        fuel_lower_heating_value_j_per_kg=43e6,
        core_nozzle=core,
        bypass_nozzle=bypass,
        thrust=thrust,
        high_spool=spool("high", 0.1),
        low_spool=spool("low", -0.2),
        actual_overall_pressure_ratio=28.0,
    )
    expected_jet = (
        0.5 * (10.2 * 500**2 + 20 * 300**2 - 30 * 200**2) + 2_000 * 500
    )
    assert result.fuel_mass_flow_kg_s == 0.2
    assert result.specific_thrust_n_per_kg_s == thrust.net_thrust_n / 30
    assert result.tsfc_kg_per_n_s == 0.2 / thrust.net_thrust_n
    assert result.tsfc_kg_per_kn_h == result.tsfc_kg_per_n_s * 3.6e6
    assert result.jet_power_w == expected_jet
    assert result.fuel_chemical_power_w == 0.2 * 43e6
    assert result.propulsive_power_w == thrust.net_thrust_n * 200
    assert (
        result.thermal_efficiency
        == result.jet_power_w / result.fuel_chemical_power_w
    )
    assert (
        result.propulsive_efficiency
        == result.propulsive_power_w / result.jet_power_w
    )
    assert (
        result.overall_efficiency
        == result.thermal_efficiency * result.propulsive_efficiency
    )
    assert (
        result.high_spool_relative_residual,
        result.low_spool_relative_residual,
        result.actual_overall_pressure_ratio,
    ) == (0.01, -0.02, 28.0)


def test_finite_fuel_mass_split_does_not_discard_positive_thrust():
    from gas_turbine_cycle.turbofan import solve_turbofan
    from gas_turbine_cycle.turbofan_models import TurbofanInputs
    from gas_turbine_cycle.verification import CaloricBurner, PerfectGas

    result = solve_turbofan(
        TurbofanInputs(
            flight_mach=0.9,
            bypass_ratio=0.0,
            overall_pressure_ratio=25.0,
            turbine_inlet_temperature_k=1000.0,
        ),
        air_properties=PerfectGas(),
        combustion=CaloricBurner(),
    )
    assert result.valid and not result.issues
    assert result.thrust.net_thrust_n == pytest.approx(431.24588865461556)
    metrics = result.metrics
    assert metrics.thermal_efficiency is None
    assert metrics.propulsive_efficiency is None
    assert "carried-fuel kinetic-energy" in metrics.efficiency_split_note
    assert metrics.propulsive_power_w / metrics.jet_power_w > 1
    assert metrics.tsfc_kg_per_n_s == pytest.approx(
        metrics.fuel_mass_flow_kg_s / result.thrust.net_thrust_n
    )
    assert metrics.overall_efficiency == pytest.approx(
        metrics.propulsive_power_w / metrics.fuel_chemical_power_w
    )


def test_flow_scaling_preserves_intensive_results_and_doubles_forces():
    core = nozzle(
        velocity=500.0,
        pressure=120_000.0,
        area=0.1,
        momentum=5_100.0,
        pressure_thrust=2_000.0,
        mass_flow=10.2,
    )
    bypass = nozzle(
        velocity=300.0,
        pressure=100_000.0,
        area=0.2,
        momentum=6_000.0,
        pressure_thrust=0.0,
        mass_flow=20.0,
    )

    def metrics(scale: float):
        scaled_core = replace(
            core,
            mass_flow_kg_s=core.mass_flow_kg_s * scale,
            gross_momentum_thrust_n=core.gross_momentum_thrust_n * scale,
            pressure_thrust_n=core.pressure_thrust_n * scale,
        )
        scaled_bypass = replace(
            bypass,
            mass_flow_kg_s=bypass.mass_flow_kg_s * scale,
            gross_momentum_thrust_n=bypass.gross_momentum_thrust_n * scale,
            pressure_thrust_n=bypass.pressure_thrust_n * scale,
        )
        scaled_thrust = compute_thrust_breakdown(
            scaled_core,
            scaled_bypass,
            inlet_air_mass_flow_kg_s=30 * scale,
            flight_velocity_m_s=200,
        )
        return scaled_thrust, compute_turbofan_metrics(
            fuel_air_ratio=0.02,
            core_air_mass_flow_kg_s=10 * scale,
            inlet_air_mass_flow_kg_s=30 * scale,
            flight_velocity_m_s=200,
            fuel_lower_heating_value_j_per_kg=43e6,
            core_nozzle=scaled_core,
            bypass_nozzle=scaled_bypass,
            thrust=scaled_thrust,
            high_spool=spool("h", 0),
            low_spool=spool("l", 0),
            actual_overall_pressure_ratio=28,
        )

    first_thrust, first = metrics(1)
    second_thrust, second = metrics(2)
    for field in (
        "specific_thrust_n_per_kg_s",
        "tsfc_kg_per_n_s",
        "thermal_efficiency",
        "propulsive_efficiency",
        "overall_efficiency",
    ):
        assert getattr(second, field) == pytest.approx(getattr(first, field))
    assert second_thrust.net_thrust_n == 2 * first_thrust.net_thrust_n
    assert second.jet_power_w == 2 * first.jet_power_w
    assert second.fuel_chemical_power_w == 2 * first.fuel_chemical_power_w


def test_metric_and_thrust_invalid_inputs_have_stable_failures():
    core = nozzle(
        velocity=100.0,
        pressure=100_000.0,
        area=0.1,
        momentum=1_000.0,
        pressure_thrust=0.0,
    )
    bypass = nozzle(
        velocity=100.0,
        pressure=100_000.0,
        area=0.1,
        momentum=1_000.0,
        pressure_thrust=0.0,
    )
    with pytest.raises(ValueError):
        compute_thrust_breakdown(
            core,
            bypass,
            inlet_air_mass_flow_kg_s=-1.0,
            flight_velocity_m_s=0.0,
        )
    with pytest.raises(ValueError):
        compute_thrust_breakdown(
            core,
            bypass,
            inlet_air_mass_flow_kg_s=1.0,
            flight_velocity_m_s=float("nan"),
        )
    zero_net = compute_thrust_breakdown(
        core, bypass, inlet_air_mass_flow_kg_s=20.0, flight_velocity_m_s=100.0
    )
    with pytest.raises(PropulsionError) as error:
        compute_turbofan_metrics(
            fuel_air_ratio=0.02,
            core_air_mass_flow_kg_s=10.0,
            inlet_air_mass_flow_kg_s=20.0,
            flight_velocity_m_s=100.0,
            fuel_lower_heating_value_j_per_kg=43e6,
            core_nozzle=core,
            bypass_nozzle=bypass,
            thrust=zero_net,
            high_spool=spool("h", 0),
            low_spool=spool("l", 0),
            actual_overall_pressure_ratio=28,
        )
    assert error.value.code == "NON_POSITIVE_NET_THRUST"
    positive = compute_thrust_breakdown(
        core, bypass, inlet_air_mass_flow_kg_s=1.0, flight_velocity_m_s=0.0
    )
    with pytest.raises((PropulsionError, ValueError)):
        compute_turbofan_metrics(
            fuel_air_ratio=float("nan"),
            core_air_mass_flow_kg_s=10.0,
            inlet_air_mass_flow_kg_s=1.0,
            flight_velocity_m_s=0.0,
            fuel_lower_heating_value_j_per_kg=43e6,
            core_nozzle=core,
            bypass_nozzle=bypass,
            thrust=positive,
            high_spool=spool("h", 0),
            low_spool=spool("l", 0),
            actual_overall_pressure_ratio=28,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("temperature_k", 0.0),
        ("pressure_pa", 0.0),
        ("enthalpy_j_per_kg", float("nan")),
        ("entropy_j_per_kg_k", float("inf")),
        ("density_kg_per_m3", 0.0),
        ("speed_of_sound_m_s", -1.0),
        ("cp_j_per_kg_k", 0.0),
        ("cv_j_per_kg_k", float("nan")),
    ],
)
def test_invalid_inlet_station_is_rejected_before_backend(
    gas: ConstantIdealGasBackend,
    field: str,
    value: float,
) -> None:
    backend = SpyBackend(gas)
    with pytest.raises(ValueError):
        solve(
            gas,
            inlet=replace(total(gas), **{field: value}),
            properties=backend,
        )
    assert backend.calls == []


@pytest.mark.parametrize(
    "composition",
    [
        (("N2", 0.8), ("O2", -0.1)),
        (("N2", float("nan")),),
        (("N2", 0.0), ("O2", 0.0)),
    ],
)
def test_invalid_inlet_composition_is_rejected_before_backend(
    gas: ConstantIdealGasBackend,
    composition: tuple[tuple[str, float], ...],
) -> None:
    backend = SpyBackend(gas)
    with pytest.raises(ValueError):
        solve(
            gas,
            inlet=replace(total(gas), mass_fractions=composition),
            properties=backend,
        )
    assert backend.calls == []


def test_invalid_backend_exit_has_stable_error_code(
    gas: ConstantIdealGasBackend,
) -> None:
    with pytest.raises(PropulsionError) as error:
        solve(gas, properties=InvalidExitBackend(gas))
    assert error.value.code == "NOZZLE_INVALID_EXIT_STATE"


def test_malformed_nozzle_is_rejected_by_thrust_ledger() -> None:
    core = nozzle(
        velocity=500.0,
        pressure=120_000.0,
        area=0.1,
        momentum=5_000.0,
        pressure_thrust=2_000.0,
    )
    bypass = nozzle(
        velocity=300.0,
        pressure=100_000.0,
        area=0.2,
        momentum=6_000.0,
        pressure_thrust=0.0,
    )
    with pytest.raises(ValueError):
        compute_thrust_breakdown(
            replace(core, gross_momentum_thrust_n=float("nan")),
            bypass,
            inlet_air_mass_flow_kg_s=30.0,
            flight_velocity_m_s=200.0,
        )


def test_static_metrics_have_zero_propulsive_and_overall_efficiency() -> None:
    core = nozzle(
        velocity=500.0,
        pressure=120_000.0,
        area=0.1,
        momentum=5_100.0,
        pressure_thrust=2_000.0,
        mass_flow=10.2,
    )
    bypass = nozzle(
        velocity=300.0,
        pressure=100_000.0,
        area=0.2,
        momentum=6_000.0,
        pressure_thrust=0.0,
        mass_flow=20.0,
    )
    thrust = compute_thrust_breakdown(
        core,
        bypass,
        inlet_air_mass_flow_kg_s=30.0,
        flight_velocity_m_s=0.0,
    )
    result = compute_turbofan_metrics(
        fuel_air_ratio=0.02,
        core_air_mass_flow_kg_s=10.0,
        inlet_air_mass_flow_kg_s=30.0,
        flight_velocity_m_s=0.0,
        fuel_lower_heating_value_j_per_kg=43e6,
        core_nozzle=core,
        bypass_nozzle=bypass,
        thrust=thrust,
        high_spool=spool("high", 0.0),
        low_spool=spool("low", 0.0),
        actual_overall_pressure_ratio=28.0,
    )
    assert result.propulsive_power_w == 0.0
    assert result.propulsive_efficiency == 0.0
    assert result.overall_efficiency == 0.0


@pytest.mark.parametrize(
    "fuel_lhv,net_thrust,expected_code",
    [
        (1.0e6, None, "EFFICIENCY_DOMAIN"),
        (43.0e6, 1.0e9, "THRUST_LEDGER_MISMATCH"),
    ],
)
def test_unphysical_efficiency_domain_has_stable_error(
    fuel_lhv: float,
    net_thrust: float | None,
    expected_code: str,
) -> None:
    core = nozzle(
        velocity=500.0,
        pressure=120_000.0,
        area=0.1,
        momentum=5_100.0,
        pressure_thrust=2_000.0,
        mass_flow=10.2,
    )
    bypass = nozzle(
        velocity=300.0,
        pressure=100_000.0,
        area=0.2,
        momentum=6_000.0,
        pressure_thrust=0.0,
        mass_flow=20.0,
    )
    thrust = compute_thrust_breakdown(
        core,
        bypass,
        inlet_air_mass_flow_kg_s=30.0,
        flight_velocity_m_s=200.0,
    )
    if net_thrust is not None:
        thrust = replace(thrust, net_thrust_n=net_thrust)
    with pytest.raises(PropulsionError) as error:
        compute_turbofan_metrics(
            fuel_air_ratio=0.02,
            core_air_mass_flow_kg_s=10.0,
            inlet_air_mass_flow_kg_s=30.0,
            flight_velocity_m_s=200.0,
            fuel_lower_heating_value_j_per_kg=fuel_lhv,
            core_nozzle=core,
            bypass_nozzle=bypass,
            thrust=thrust,
            high_spool=spool("high", 0.0),
            low_spool=spool("low", 0.0),
            actual_overall_pressure_ratio=28.0,
        )
    assert error.value.code == expected_code


def test_metrics_reject_invalid_opr_and_spool_residuals() -> None:
    core = nozzle(
        velocity=500.0,
        pressure=120_000.0,
        area=0.1,
        momentum=5_100.0,
        pressure_thrust=2_000.0,
        mass_flow=10.2,
    )
    bypass = nozzle(
        velocity=300.0,
        pressure=100_000.0,
        area=0.2,
        momentum=6_000.0,
        pressure_thrust=0.0,
        mass_flow=20.0,
    )
    thrust = compute_thrust_breakdown(
        core,
        bypass,
        inlet_air_mass_flow_kg_s=30.0,
        flight_velocity_m_s=200.0,
    )
    common = dict(
        fuel_air_ratio=0.02,
        core_air_mass_flow_kg_s=10.0,
        inlet_air_mass_flow_kg_s=30.0,
        flight_velocity_m_s=200.0,
        fuel_lower_heating_value_j_per_kg=43e6,
        core_nozzle=core,
        bypass_nozzle=bypass,
        thrust=thrust,
        high_spool=spool("high", 0.0),
        low_spool=spool("low", 0.0),
        actual_overall_pressure_ratio=28.0,
    )
    with pytest.raises(ValueError):
        compute_turbofan_metrics(
            **(common | {"actual_overall_pressure_ratio": 0.9})
        )
    with pytest.raises(ValueError):
        compute_turbofan_metrics(
            **(common | {"high_spool": spool("high", float("nan"))})
        )


@pytest.mark.parametrize(
    "backend_type",
    [WrongPressureBackend, WrongCompositionBackend],
)
def test_backend_must_preserve_requested_exit_pressure_and_composition(
    gas: ConstantIdealGasBackend,
    backend_type: type[SpyBackend],
) -> None:
    with pytest.raises(PropulsionError) as error:
        solve(gas, properties=backend_type(gas))
    assert error.value.code == "NOZZLE_INVALID_EXIT_STATE"


@pytest.mark.parametrize("mismatched_stream", ["core", "bypass"])
def test_metrics_reject_mass_flow_ledger_mismatch(
    mismatched_stream: str,
) -> None:
    core_mass = 10.0 if mismatched_stream == "core" else 10.2
    bypass_mass = 19.0 if mismatched_stream == "bypass" else 20.0
    core = nozzle(
        velocity=500.0,
        pressure=120_000.0,
        area=0.1,
        momentum=core_mass * 500.0,
        pressure_thrust=2_000.0,
        mass_flow=core_mass,
    )
    bypass = nozzle(
        velocity=300.0,
        pressure=100_000.0,
        area=0.2,
        momentum=bypass_mass * 300.0,
        pressure_thrust=0.0,
        mass_flow=bypass_mass,
    )
    thrust = compute_thrust_breakdown(
        core,
        bypass,
        inlet_air_mass_flow_kg_s=30.0,
        flight_velocity_m_s=200.0,
    )
    with pytest.raises(PropulsionError) as error:
        compute_turbofan_metrics(
            fuel_air_ratio=0.02,
            core_air_mass_flow_kg_s=10.0,
            inlet_air_mass_flow_kg_s=30.0,
            flight_velocity_m_s=200.0,
            fuel_lower_heating_value_j_per_kg=43e6,
            core_nozzle=core,
            bypass_nozzle=bypass,
            thrust=thrust,
            high_spool=spool("high", 0.0),
            low_spool=spool("low", 0.0),
            actual_overall_pressure_ratio=28.0,
        )
    assert error.value.code == "MASS_FLOW_LEDGER_MISMATCH"
