"""Contracts and integration tests for the complete turbofan solver."""

from dataclasses import FrozenInstanceError, replace

import pytest

import gas_turbine_cycle.turbofan as turbofan_module
from gas_turbine_cycle.turbofan import solve_turbofan
from gas_turbine_cycle.turbofan_models import (
    STATION_ORDER,
    CombustionResult,
    TurbofanInputs,
)
from tests.turbofan_fakes import ConstantIdealGasBackend, StubCombustionBackend


def solve_with_fakes(inputs: TurbofanInputs):
    """Solve with deterministic cold- and hot-stream ideal-gas backends."""
    return solve_turbofan(
        inputs,
        air_properties=ConstantIdealGasBackend(),
        combustion=StubCombustionBackend(
            fuel_air_ratio=0.025,
            gas=ConstantIdealGasBackend(cp_j_per_kg_k=1150.0, gamma=1.33),
        ),
    )


class ResidualCombustionBackend:
    """Return a complete deterministic result with one injected residual."""

    def __init__(self, residual_name: str, residual_value: float) -> None:
        self._delegate = StubCombustionBackend(
            fuel_air_ratio=0.025,
            gas=ConstantIdealGasBackend(cp_j_per_kg_k=1150.0, gamma=1.33),
        )
        self.gas = self._delegate.gas
        self._residual_name = residual_name
        self._residual_value = residual_value

    def solve_equilibrium(self, *args, **kwargs) -> CombustionResult:
        result = self._delegate.solve_equilibrium(*args, **kwargs)
        return replace(
            result,
            **{self._residual_name: self._residual_value},
        )


def test_turbofan_defaults_match_approved_design_point() -> None:
    """Public input defaults represent the approved sea-level design point."""
    inputs = TurbofanInputs()

    assert inputs.core_air_mass_flow_kg_s == 50.0
    assert inputs.bypass_ratio == 8.0
    assert inputs.fan_pressure_ratio == 1.5
    assert inputs.overall_pressure_ratio == 30.0
    assert inputs.turbine_inlet_temperature_k == 1700.0


def test_flow_station_is_immutable() -> None:
    """Flow stations are value objects and cannot be changed in place."""
    station = ConstantIdealGasBackend().state_tp(
        "0", temperature_k=288.15, pressure_pa=101_325.0, kind="static"
    )

    with pytest.raises(FrozenInstanceError):
        station.temperature_k = 300.0


def test_turbofan_closes_spools_and_thrust_accounts() -> None:
    result = solve_with_fakes(TurbofanInputs())

    assert result.valid, result.issues
    assert tuple(result.stations) == STATION_ORDER
    assert (
        tuple(station.label for station in result.stations.values())
        == STATION_ORDER
    )
    assert result.station("13").pressure_pa / result.station(
        "2"
    ).pressure_pa == pytest.approx(result.inputs.fan_pressure_ratio)
    assert result.station("25").pressure_pa == pytest.approx(
        result.station("13").pressure_pa
    )
    assert result.station("3").pressure_pa / result.station(
        "2"
    ).pressure_pa == pytest.approx(result.inputs.overall_pressure_ratio)
    assert abs(result.high_spool.relative_residual) < 1.0e-9
    assert abs(result.low_spool.relative_residual) < 1.0e-9
    assert result.thrust.net_thrust_n > 0.0
    assert result.metrics.tsfc_kg_per_kn_h > 0.0


def test_real_default_turbofan_closes_both_spool_ledgers_below_one_ppb() -> (
    None
):
    result = solve_turbofan(TurbofanInputs())

    assert result.valid, result.issues
    assert result.high_spool is not None
    assert result.low_spool is not None
    assert abs(result.high_spool.relative_residual) < 1.0e-9
    assert abs(result.low_spool.relative_residual) < 1.0e-9


@pytest.mark.parametrize(
    ("residual_name", "residual_value", "expected_issue"),
    (
        ("normalized_mass_residual", 1.0e-12, "MASS_BALANCE_RESIDUAL"),
        ("normalized_mass_residual", float("nan"), "MASS_BALANCE_RESIDUAL"),
        ("normalized_element_residual", 1.0e-8, "ELEMENT_BALANCE_RESIDUAL"),
        (
            "normalized_element_residual",
            float("inf"),
            "ELEMENT_BALANCE_RESIDUAL",
        ),
        ("normalized_energy_residual", 1.0e-7, "ENERGY_BALANCE_RESIDUAL"),
        (
            "normalized_energy_residual",
            float("-inf"),
            "ENERGY_BALANCE_RESIDUAL",
        ),
    ),
)
def test_combustion_balance_residuals_are_rejected(
    residual_name: str,
    residual_value: float,
    expected_issue: str,
) -> None:
    result = solve_turbofan(
        TurbofanInputs(),
        air_properties=ConstantIdealGasBackend(),
        combustion=ResidualCombustionBackend(
            residual_name,
            residual_value,
        ),
    )

    assert not result.valid
    assert result.issues == (expected_issue,)
    assert tuple(result.stations) == ("0", "2", "13", "25", "3")
    assert result.combustion is not None
    assert result.high_spool is None
    assert result.metrics is None


@pytest.mark.parametrize(
    ("spool_name", "relative_residual"),
    (
        ("high", 1.0e-9),
        ("low", -1.0e-9),
        ("high", float("nan")),
        ("low", float("inf")),
    ),
)
def test_spool_balance_residuals_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
    spool_name: str,
    relative_residual: float,
) -> None:
    real_expand_turbine_for_load = turbofan_module.expand_turbine_for_load

    def expand_with_bad_balance(*args, **kwargs):
        outlet, balance = real_expand_turbine_for_load(*args, **kwargs)
        if kwargs["shaft_name"] == spool_name:
            balance = replace(balance, relative_residual=relative_residual)
        return outlet, balance

    monkeypatch.setattr(
        turbofan_module,
        "expand_turbine_for_load",
        expand_with_bad_balance,
    )

    result = solve_with_fakes(TurbofanInputs())

    assert not result.valid
    assert result.issues == ("SPOOL_POWER_RESIDUAL",)
    balance = result.high_spool if spool_name == "high" else result.low_spool
    assert balance is not None
    assert result.metrics is None


def test_spool_power_pressure_loss_and_property_ledgers() -> None:
    result = solve_with_fakes(TurbofanInputs())

    assert result.valid, result.issues
    far = result.combustion.fuel_air_ratio
    expected_hpc_work = (
        result.station("3").enthalpy_j_per_kg
        - result.station("25").enthalpy_j_per_kg
    )
    expected_fan_work = (1.0 + result.inputs.bypass_ratio) * (
        result.station("13").enthalpy_j_per_kg
        - result.station("2").enthalpy_j_per_kg
    )
    expected_hpt_gas_power = (1.0 + far) * (
        result.station("4").enthalpy_j_per_kg
        - result.station("45").enthalpy_j_per_kg
    )
    expected_lpt_gas_power = (1.0 + far) * (
        result.station("45").enthalpy_j_per_kg
        - result.station("5").enthalpy_j_per_kg
    )

    assert (
        result.high_spool.compressor_or_fan_demand_j_per_kg_core_air
        == pytest.approx(expected_hpc_work)
    )
    assert (
        result.low_spool.compressor_or_fan_demand_j_per_kg_core_air
        == pytest.approx(expected_fan_work)
    )
    assert (
        result.high_spool.turbine_gas_power_j_per_kg_core_air
        == pytest.approx(expected_hpt_gas_power)
    )
    assert (
        result.low_spool.turbine_gas_power_j_per_kg_core_air
        == pytest.approx(expected_lpt_gas_power)
    )
    assert result.station("4").pressure_pa == pytest.approx(
        result.station("3").pressure_pa
        * result.inputs.combustor_pressure_recovery
    )
    assert result.station("7").pressure_pa == pytest.approx(
        result.station("5").pressure_pa
        * result.inputs.core_duct_pressure_recovery
    )
    assert result.station("17").pressure_pa == pytest.approx(
        result.station("13").pressure_pa
        * result.inputs.bypass_duct_pressure_recovery
    )
    assert result.station("7").cp_j_per_kg_k == pytest.approx(1150.0)
    assert result.station("8").cp_j_per_kg_k == pytest.approx(1150.0)
    assert result.station("17").cp_j_per_kg_k == pytest.approx(1004.5)
    assert result.station("18").cp_j_per_kg_k == pytest.approx(1004.5)


def test_mass_flow_scales_force_area_and_fuel_not_specific_metrics() -> None:
    base = solve_with_fakes(TurbofanInputs(core_air_mass_flow_kg_s=50.0))
    double = solve_with_fakes(TurbofanInputs(core_air_mass_flow_kg_s=100.0))

    assert base.valid and double.valid
    assert double.thrust.net_thrust_n == pytest.approx(
        2.0 * base.thrust.net_thrust_n
    )
    assert double.metrics.fuel_mass_flow_kg_s == pytest.approx(
        2.0 * base.metrics.fuel_mass_flow_kg_s
    )
    assert double.core_nozzle.exit_area_m2 == pytest.approx(
        2.0 * base.core_nozzle.exit_area_m2
    )
    assert double.bypass_nozzle.exit_area_m2 == pytest.approx(
        2.0 * base.bypass_nozzle.exit_area_m2
    )
    assert double.metrics.tsfc_kg_per_kn_h == pytest.approx(
        base.metrics.tsfc_kg_per_kn_h
    )
    assert double.metrics.specific_thrust_n_per_kg_s == pytest.approx(
        base.metrics.specific_thrust_n_per_kg_s
    )


def test_static_case_has_exactly_zero_ram_drag() -> None:
    result = solve_with_fakes(TurbofanInputs(flight_mach=0.0))

    assert result.valid, result.issues
    assert result.flight_velocity_m_s == 0.0
    assert result.thrust.ram_drag_n == 0.0


def test_zero_bypass_and_unity_fan_pressure_ratio_reduce_to_core_engine() -> (
    None
):
    result = solve_with_fakes(
        TurbofanInputs(bypass_ratio=0.0, fan_pressure_ratio=1.0)
    )

    assert result.valid, result.issues
    assert tuple(result.stations) == STATION_ORDER
    assert (
        result.station("13").enthalpy_j_per_kg
        == result.station("2").enthalpy_j_per_kg
    )
    assert result.low_spool.compressor_or_fan_demand_j_per_kg_core_air == 0.0
    assert result.bypass_nozzle.mass_flow_kg_s == 0.0
    assert result.bypass_nozzle.exit_area_m2 == 0.0
    assert result.bypass_nozzle.gross_momentum_thrust_n == 0.0
    assert result.bypass_nozzle.pressure_thrust_n == 0.0


@pytest.mark.parametrize(
    "inputs",
    (
        TurbofanInputs(fan_pressure_ratio=0.99),
        TurbofanInputs(overall_pressure_ratio=1.5, fan_pressure_ratio=1.5),
        TurbofanInputs(overall_pressure_ratio=1.4, fan_pressure_ratio=1.5),
        TurbofanInputs(bypass_ratio=8.0, fan_pressure_ratio=1.0),
    ),
)
def test_invalid_pressure_ratio_combinations_have_stable_issue(inputs) -> None:
    result = solve_with_fakes(inputs)

    assert not result.valid
    assert result.issues == ("INVALID_OPR_OR_FPR",)
    assert result.metrics is None
    assert not result.stations


def test_invalid_pressure_ratios_do_not_construct_default_backends(
    monkeypatch,
) -> None:
    def fail():
        pytest.fail("invalid inputs must return before constructing a backend")

    monkeypatch.setattr(
        "gas_turbine_cycle.turbofan.CoolPropAirFlowProperties", fail
    )
    monkeypatch.setattr(
        "gas_turbine_cycle.turbofan.create_default_combustion_backend", fail
    )

    result = solve_turbofan(
        TurbofanInputs(overall_pressure_ratio=1.5, fan_pressure_ratio=1.5)
    )

    assert result.issues == ("INVALID_OPR_OR_FPR",)


def test_non_positive_net_thrust_preserves_completed_thrust_ledger() -> None:
    result = solve_with_fakes(
        TurbofanInputs(
            flight_mach=0.9,
            bypass_ratio=0.0,
            fan_pressure_ratio=1.0,
            overall_pressure_ratio=2.0,
            turbine_inlet_temperature_k=700.0,
            core_nozzle_efficiency=0.01,
        )
    )

    assert not result.valid
    assert result.issues == ("NON_POSITIVE_NET_THRUST",)
    assert result.thrust is not None
    assert result.thrust.net_thrust_n <= 0.0
    assert result.metrics is None


class FailedCombustionBackend:
    """Return a stable combustion failure without constructing station 4."""

    gas = ConstantIdealGasBackend(cp_j_per_kg_k=1150.0, gamma=1.33)

    def solve_equilibrium(self, _inlet, *, fuel_lhv_j_per_kg, **_kwargs):
        return CombustionResult(
            outlet=None,
            fuel_air_ratio=0.0,
            equivalence_ratio=0.0,
            fuel_lower_heating_value_j_per_kg=fuel_lhv_j_per_kg,
            heat_loss_j_per_kg_core_air=0.0,
            normalized_mass_residual=0.0,
            normalized_element_residual=0.0,
            normalized_energy_residual=0.0,
            mole_fractions=(),
            mass_fractions=(),
            mechanism_key="failed-stub",
            supports_nox=False,
            issues=("COMBUSTION_FAR_NOT_BRACKETED",),
        )


def test_combustion_failure_returns_ordered_partial_result() -> None:
    result = solve_turbofan(
        TurbofanInputs(),
        air_properties=ConstantIdealGasBackend(),
        combustion=FailedCombustionBackend(),
    )

    assert not result.valid
    assert result.issues == ("COMBUSTION_FAR_NOT_BRACKETED",)
    assert tuple(result.stations) == ("0", "2", "13", "25", "3")
    assert result.combustion is not None
    assert result.metrics is None
