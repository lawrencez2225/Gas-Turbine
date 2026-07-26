"""Analytic and real-property tests for turbofan flow machinery."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

import pytest

from gas_turbine_cycle.turbomachinery import (
    CoolPropAirFlowProperties,
    TurbomachineryError,
    apply_adiabatic_pressure_recovery,
    compress_flow,
    expand_turbine_for_load,
    solve_inlet,
)

from turbofan_fakes import ConstantIdealGasBackend


def test_compressor_matches_constant_gamma_solution() -> None:
    gas = ConstantIdealGasBackend()
    inlet = gas.state_tp(
        "2",
        temperature_k=300.0,
        pressure_pa=100_000.0,
    )

    outlet = compress_flow(
        inlet,
        outlet_pressure_pa=1_000_000.0,
        isentropic_efficiency=0.85,
        properties=gas,
        outlet_label="3",
    )

    temperature_isentropic = 300.0 * 10.0 ** (
        (gas.gamma - 1.0) / gas.gamma
    )
    assert outlet.temperature_k == pytest.approx(
        300.0 + (temperature_isentropic - 300.0) / 0.85,
        rel=1.0e-11,
    )


def test_inlet_matches_constant_gamma_total_state() -> None:
    gas = ConstantIdealGasBackend()
    ambient = gas.state_tp(
        "0",
        temperature_k=288.15,
        pressure_pa=101_325.0,
        kind="static",
    )

    velocity, outlet = solve_inlet(
        ambient,
        mach_number=0.8,
        pressure_recovery=0.98,
        properties=gas,
    )

    expected_velocity = 0.8 * ambient.speed_of_sound_m_s
    total_temperature = 288.15 * (
        1.0 + 0.5 * (gas.gamma - 1.0) * 0.8**2
    )
    total_pressure = ambient.pressure_pa * (
        total_temperature / ambient.temperature_k
    ) ** (gas.gamma / (gas.gamma - 1.0))
    assert velocity == pytest.approx(expected_velocity)
    assert outlet.enthalpy_j_per_kg == pytest.approx(
        ambient.enthalpy_j_per_kg + 0.5 * expected_velocity**2
    )
    assert outlet.pressure_pa == pytest.approx(
        0.98 * total_pressure,
        rel=1.0e-9,
    )
    assert outlet.kind == "total"


def test_zero_mach_inlet_is_stable() -> None:
    gas = ConstantIdealGasBackend()
    ambient = gas.state_tp(
        "0",
        temperature_k=288.15,
        pressure_pa=101_325.0,
        kind="static",
    )

    velocity, outlet = solve_inlet(
        ambient,
        mach_number=0.0,
        pressure_recovery=1.0,
        properties=gas,
    )

    assert velocity == 0.0
    assert outlet.enthalpy_j_per_kg == pytest.approx(
        ambient.enthalpy_j_per_kg
    )
    assert outlet.pressure_pa == pytest.approx(ambient.pressure_pa)


def test_adiabatic_pressure_recovery_preserves_enthalpy_and_composition() -> None:
    gas = ConstantIdealGasBackend()
    inlet = gas.state_tp(
        "4",
        temperature_k=1_200.0,
        pressure_pa=900_000.0,
        mass_fractions=(("N2", 0.8), ("O2", 0.2)),
    )

    outlet = apply_adiabatic_pressure_recovery(
        inlet,
        pressure_recovery=0.97,
        properties=gas,
        outlet_label="7",
    )

    assert outlet.pressure_pa == pytest.approx(0.97 * inlet.pressure_pa)
    assert outlet.enthalpy_j_per_kg == pytest.approx(
        inlet.enthalpy_j_per_kg
    )
    assert outlet.mass_fractions == inlet.mass_fractions
    assert outlet.kind == inlet.kind


def test_turbine_delivers_requested_shaft_work() -> None:
    gas = ConstantIdealGasBackend(cp_j_per_kg_k=1150.0, gamma=1.33)
    inlet = gas.state_tp(
        "4",
        temperature_k=1700.0,
        pressure_pa=2.8e6,
    )

    outlet, balance = expand_turbine_for_load(
        inlet,
        shaft_name="high",
        required_shaft_work_j_per_kg_core_air=500_000.0,
        gas_to_core_mass_ratio=1.025,
        isentropic_efficiency=0.90,
        mechanical_efficiency=0.99,
        properties=gas,
        outlet_label="45",
    )

    expected_h = (
        inlet.enthalpy_j_per_kg - 500_000.0 / (1.025 * 0.99)
    )
    assert outlet.enthalpy_j_per_kg == pytest.approx(expected_h)
    assert balance.compressor_or_fan_demand_j_per_kg_core_air == 500_000.0
    assert balance.delivered_shaft_power_j_per_kg_core_air == pytest.approx(
        500_000.0
    )
    assert balance.mechanical_loss_j_per_kg_core_air > 0.0
    assert balance.relative_residual == pytest.approx(0.0, abs=1.0e-12)


@dataclass(frozen=True)
class DomainLimitedIdealGasBackend(ConstantIdealGasBackend):
    """Analytic gas whose SP model rejects pressures below its valid domain."""

    minimum_pressure_pa: float = 100_000.0

    def state_sp(self, label, *, pressure_pa, **kwargs):
        if pressure_pa < self.minimum_pressure_pa:
            raise RuntimeError("SP state is outside the property model domain")
        return super().state_sp(label, pressure_pa=pressure_pa, **kwargs)


def test_turbine_brackets_root_before_property_domain_limit() -> None:
    gas = DomainLimitedIdealGasBackend(cp_j_per_kg_k=1150.0, gamma=1.33)
    inlet = gas.state_tp(
        "4",
        temperature_k=1700.0,
        pressure_pa=2.8e6,
    )

    outlet, balance = expand_turbine_for_load(
        inlet,
        shaft_name="high",
        required_shaft_work_j_per_kg_core_air=500_000.0,
        gas_to_core_mass_ratio=1.025,
        isentropic_efficiency=0.90,
        mechanical_efficiency=0.99,
        properties=gas,
        outlet_label="45",
    )

    assert outlet.pressure_pa > gas.minimum_pressure_pa
    assert balance.delivered_shaft_power_j_per_kg_core_air == pytest.approx(
        500_000.0
    )


def test_zero_turbine_load_returns_same_state_and_zero_ledger() -> None:
    gas = ConstantIdealGasBackend(cp_j_per_kg_k=1150.0, gamma=1.33)
    inlet = gas.state_tp(
        "4",
        temperature_k=1700.0,
        pressure_pa=2.8e6,
    )

    outlet, balance = expand_turbine_for_load(
        inlet,
        shaft_name="low",
        required_shaft_work_j_per_kg_core_air=0.0,
        gas_to_core_mass_ratio=1.025,
        isentropic_efficiency=0.90,
        mechanical_efficiency=0.99,
        properties=gas,
        outlet_label="5",
    )

    assert outlet.pressure_pa == pytest.approx(inlet.pressure_pa)
    assert outlet.enthalpy_j_per_kg == pytest.approx(
        inlet.enthalpy_j_per_kg
    )
    assert balance.turbine_gas_power_j_per_kg_core_air == 0.0
    assert balance.delivered_shaft_power_j_per_kg_core_air == 0.0
    assert balance.mechanical_loss_j_per_kg_core_air == 0.0
    assert balance.relative_residual == 0.0


@pytest.mark.parametrize(
    ("shaft_name", "expected_code"),
    [
        ("high", "HPT_INSUFFICIENT_ENTHALPY"),
        ("low", "LPT_INSUFFICIENT_ENTHALPY"),
    ],
)
def test_turbine_reports_shaft_specific_insufficient_enthalpy(
    shaft_name: str,
    expected_code: str,
) -> None:
    gas = ConstantIdealGasBackend(cp_j_per_kg_k=1150.0, gamma=1.33)
    inlet = gas.state_tp(
        "4",
        temperature_k=800.0,
        pressure_pa=500_000.0,
    )

    with pytest.raises(TurbomachineryError) as caught:
        expand_turbine_for_load(
            inlet,
            shaft_name=shaft_name,
            required_shaft_work_j_per_kg_core_air=5.0e6,
            gas_to_core_mass_ratio=1.0,
            isentropic_efficiency=0.9,
            mechanical_efficiency=0.99,
            properties=gas,
            outlet_label="out",
        )

    assert caught.value.code == expected_code


class UnbracketedBackend(ConstantIdealGasBackend):
    def state_sp(
        self,
        label,
        *,
        entropy_j_per_kg_k,
        pressure_pa,
        mass_fractions=(),
        kind="total",
    ):
        del entropy_j_per_kg_k
        return self.state_tp(
            label,
            temperature_k=1.0,
            pressure_pa=pressure_pa,
            mass_fractions=mass_fractions,
            kind=kind,
        )


def test_turbine_reports_unbracketed_pressure_root() -> None:
    gas = UnbracketedBackend(cp_j_per_kg_k=1150.0, gamma=1.33)
    inlet = gas.state_tp(
        "4",
        temperature_k=1700.0,
        pressure_pa=2.8e6,
    )

    with pytest.raises(TurbomachineryError) as caught:
        expand_turbine_for_load(
            inlet,
            shaft_name="high",
            required_shaft_work_j_per_kg_core_air=100_000.0,
            gas_to_core_mass_ratio=1.0,
            isentropic_efficiency=0.9,
            mechanical_efficiency=0.99,
            properties=gas,
            outlet_label="45",
        )

    assert caught.value.code == "TURBINE_PRESSURE_NOT_BRACKETED"


@dataclass(frozen=True)
class OffsetIdealGasBackend(ConstantIdealGasBackend):
    enthalpy_offset_j_per_kg: float = -3.0e6

    def state_tp(self, label, **kwargs):
        station = super().state_tp(label, **kwargs)
        return replace(
            station,
            enthalpy_j_per_kg=(
                station.enthalpy_j_per_kg + self.enthalpy_offset_j_per_kg
            ),
        )

    def state_hp(
        self,
        label,
        *,
        enthalpy_j_per_kg,
        pressure_pa,
        mass_fractions=(),
        kind="total",
    ):
        return self.state_tp(
            label,
            temperature_k=(
                enthalpy_j_per_kg - self.enthalpy_offset_j_per_kg
            )
            / self.cp_j_per_kg_k,
            pressure_pa=pressure_pa,
            mass_fractions=mass_fractions,
            kind=kind,
        )



def test_turbine_accepts_negative_absolute_enthalpy_reference() -> None:
    gas = OffsetIdealGasBackend(cp_j_per_kg_k=1150.0, gamma=1.33)
    inlet = gas.state_tp(
        "4",
        temperature_k=1700.0,
        pressure_pa=2.8e6,
    )
    assert inlet.enthalpy_j_per_kg < 0.0

    outlet, balance = expand_turbine_for_load(
        inlet,
        shaft_name="high",
        required_shaft_work_j_per_kg_core_air=100_000.0,
        gas_to_core_mass_ratio=1.025,
        isentropic_efficiency=0.90,
        mechanical_efficiency=0.99,
        properties=gas,
        outlet_label="45",
    )

    assert outlet.enthalpy_j_per_kg < inlet.enthalpy_j_per_kg
    assert balance.delivered_shaft_power_j_per_kg_core_air == pytest.approx(
        100_000.0
    )


class LimitedExpansionBackend(ConstantIdealGasBackend):
    def state_sp(
        self,
        label,
        *,
        entropy_j_per_kg_k,
        pressure_pa,
        mass_fractions=(),
        kind="total",
    ):
        del entropy_j_per_kg_k
        return self.state_hp(
            label,
            enthalpy_j_per_kg=1.8e6,
            pressure_pa=pressure_pa,
            mass_fractions=mass_fractions,
            kind=kind,
        )


def test_low_pressure_limit_maps_to_shaft_specific_enthalpy_issue() -> None:
    gas = LimitedExpansionBackend(
        cp_j_per_kg_k=1150.0,
        gamma=1.33,
    )
    inlet = gas.state_tp(
        "4",
        temperature_k=1700.0,
        pressure_pa=2.8e6,
    )

    with pytest.raises(TurbomachineryError) as caught:
        expand_turbine_for_load(
            inlet,
            shaft_name="high",
            required_shaft_work_j_per_kg_core_air=200_000.0,
            gas_to_core_mass_ratio=1.0,
            isentropic_efficiency=0.9,
            mechanical_efficiency=0.99,
            properties=gas,
            outlet_label="45",
        )

    assert caught.value.code == "HPT_INSUFFICIENT_ENTHALPY"


def test_inlet_expands_total_pressure_bracket_when_needed() -> None:
    gas = ConstantIdealGasBackend(gamma=10.0)
    ambient = gas.state_tp(
        "0",
        temperature_k=288.15,
        pressure_pa=101_325.0,
        kind="static",
    )

    _, outlet = solve_inlet(
        ambient,
        mach_number=0.9,
        pressure_recovery=1.0,
        properties=gas,
    )

    total_temperature_ratio = (
        1.0 + 0.5 * (gas.gamma - 1.0) * 0.9**2
    )
    expected_pressure = ambient.pressure_pa * total_temperature_ratio ** (
        gas.gamma / (gas.gamma - 1.0)
    )
    assert expected_pressure > 4.0 * ambient.pressure_pa
    assert outlet.pressure_pa == pytest.approx(
        expected_pressure,
        rel=1.0e-9,
    )


def test_coolprop_backend_rejects_non_finite_property(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "gas_turbine_cycle.turbomachinery.PropsSI",
        lambda *_args: float("nan"),
    )

    with pytest.raises(TurbomachineryError) as caught:
        CoolPropAirFlowProperties().state_tp(
            "bad",
            temperature_k=300.0,
            pressure_pa=101_325.0,
        )

    assert caught.value.code == "COOLPROP_STATE_FAILED"


class BackendThatMustNotRun:
    def state_tp(self, *_args, **_kwargs):
        raise AssertionError("property backend must not run")

    def state_hp(self, *_args, **_kwargs):
        raise AssertionError("property backend must not run")

    def state_sp(self, *_args, **_kwargs):
        raise AssertionError("property backend must not run")


def test_non_positive_sound_speed_is_rejected_before_backend_call() -> None:
    gas = ConstantIdealGasBackend()
    inlet = replace(
        gas.state_tp(
            "2",
            temperature_k=300.0,
            pressure_pa=100_000.0,
        ),
        speed_of_sound_m_s=0.0,
    )

    with pytest.raises(ValueError, match="speed of sound"):
        compress_flow(
            inlet,
            outlet_pressure_pa=200_000.0,
            isentropic_efficiency=0.9,
            properties=BackendThatMustNotRun(),
            outlet_label="3",
        )


@pytest.mark.parametrize("mach_number", [-0.01, 0.91, float("nan")])
def test_inlet_rejects_invalid_mach(mach_number: float) -> None:
    gas = ConstantIdealGasBackend()
    ambient = gas.state_tp(
        "0",
        temperature_k=288.15,
        pressure_pa=101_325.0,
        kind="static",
    )
    with pytest.raises(ValueError, match="Mach"):
        solve_inlet(
            ambient,
            mach_number=mach_number,
            pressure_recovery=0.99,
            properties=gas,
        )


@pytest.mark.parametrize("efficiency", [0.0, 1.01, float("inf")])
def test_compressor_rejects_invalid_efficiency(efficiency: float) -> None:
    gas = ConstantIdealGasBackend()
    inlet = gas.state_tp(
        "2",
        temperature_k=300.0,
        pressure_pa=100_000.0,
    )
    with pytest.raises(ValueError, match="efficiency"):
        compress_flow(
            inlet,
            outlet_pressure_pa=200_000.0,
            isentropic_efficiency=efficiency,
            properties=gas,
            outlet_label="3",
        )



@pytest.mark.parametrize(
    "pressure_recovery",
    [0.0, 1.01, float("nan")],
)
def test_duct_rejects_invalid_pressure_recovery(
    pressure_recovery: float,
) -> None:
    gas = ConstantIdealGasBackend()
    inlet = gas.state_tp(
        "4",
        temperature_k=1_200.0,
        pressure_pa=900_000.0,
    )
    with pytest.raises(ValueError, match="pressure recovery"):
        apply_adiabatic_pressure_recovery(
            inlet,
            pressure_recovery=pressure_recovery,
            properties=BackendThatMustNotRun(),
            outlet_label="7",
        )


@pytest.mark.parametrize("outlet_pressure_pa", [100_000.0, 90_000.0])
def test_compressor_rejects_non_increasing_pressure(
    outlet_pressure_pa: float,
) -> None:
    gas = ConstantIdealGasBackend()
    inlet = gas.state_tp(
        "2",
        temperature_k=300.0,
        pressure_pa=100_000.0,
    )
    with pytest.raises(ValueError, match="must exceed"):
        compress_flow(
            inlet,
            outlet_pressure_pa=outlet_pressure_pa,
            isentropic_efficiency=0.9,
            properties=BackendThatMustNotRun(),
            outlet_label="3",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gas_to_core_mass_ratio", 0.0),
        ("gas_to_core_mass_ratio", float("nan")),
        ("isentropic_efficiency", 0.0),
        ("isentropic_efficiency", 1.01),
        ("mechanical_efficiency", 0.0),
        ("mechanical_efficiency", float("inf")),
    ],
)
def test_turbine_rejects_invalid_parameters_before_backend_call(
    field: str,
    value: float,
) -> None:
    gas = ConstantIdealGasBackend(cp_j_per_kg_k=1150.0, gamma=1.33)
    inlet = gas.state_tp(
        "4",
        temperature_k=1700.0,
        pressure_pa=2.8e6,
    )
    arguments = {
        "gas_to_core_mass_ratio": 1.025,
        "isentropic_efficiency": 0.9,
        "mechanical_efficiency": 0.99,
    }
    arguments[field] = value

    with pytest.raises(ValueError):
        expand_turbine_for_load(
            inlet,
            shaft_name="high",
            required_shaft_work_j_per_kg_core_air=100_000.0,
            properties=BackendThatMustNotRun(),
            outlet_label="45",
            **arguments,
        )


def test_coolprop_air_round_trips_and_has_variable_cp() -> None:
    properties = CoolPropAirFlowProperties()
    low = properties.state_tp(
        "low",
        temperature_k=300.0,
        pressure_pa=101_325.0,
    )
    high = properties.state_tp(
        "high",
        temperature_k=1_200.0,
        pressure_pa=101_325.0,
    )
    from_hp = properties.state_hp(
        "hp",
        enthalpy_j_per_kg=low.enthalpy_j_per_kg,
        pressure_pa=low.pressure_pa,
    )
    from_sp = properties.state_sp(
        "sp",
        entropy_j_per_kg_k=low.entropy_j_per_kg_k,
        pressure_pa=low.pressure_pa,
    )

    assert from_hp.temperature_k == pytest.approx(low.temperature_k)
    assert from_sp.temperature_k == pytest.approx(low.temperature_k)
    assert abs(high.cp_j_per_kg_k - low.cp_j_per_kg_k) > 1.0
    assert all(
        isfinite(value) and value > 0.0
        for value in (
            low.enthalpy_j_per_kg,
            low.entropy_j_per_kg_k,
            low.density_kg_per_m3,
            low.speed_of_sound_m_s,
            low.cp_j_per_kg_k,
            low.cv_j_per_kg_k,
        )
    )
