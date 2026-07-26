"""Analytic test doubles for isolated turbofan component tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, log, sqrt

from gas_turbine_cycle.turbofan_models import (
    CombustionResult,
    Composition,
    FlowPropertyBackend,
    FlowStation,
    StationKind,
)


@dataclass(frozen=True)
class ConstantIdealGasBackend:
    """Constant-property ideal gas with analytic TP, HP, and SP states."""

    cp_j_per_kg_k: float = 1_004.5
    gamma: float = 1.4
    reference_temperature_k: float = 288.15
    reference_pressure_pa: float = 101_325.0

    @property
    def gas_constant_j_per_kg_k(self) -> float:
        return self.cp_j_per_kg_k * (1.0 - 1.0 / self.gamma)

    def state_tp(
        self,
        label: str,
        *,
        temperature_k: float,
        pressure_pa: float,
        mass_fractions: Composition = (),
        kind: StationKind = "total",
    ) -> FlowStation:
        r = self.gas_constant_j_per_kg_k
        enthalpy = self.cp_j_per_kg_k * temperature_k
        entropy = (
            self.cp_j_per_kg_k * log(temperature_k / self.reference_temperature_k)
            - r * log(pressure_pa / self.reference_pressure_pa)
        )
        return FlowStation(
            label,
            kind,
            temperature_k,
            pressure_pa,
            enthalpy,
            entropy,
            pressure_pa / (r * temperature_k),
            sqrt(self.gamma * r * temperature_k),
            self.cp_j_per_kg_k,
            self.cp_j_per_kg_k / self.gamma,
            tuple(mass_fractions),
        )

    def state_hp(
        self,
        label: str,
        *,
        enthalpy_j_per_kg: float,
        pressure_pa: float,
        mass_fractions: Composition = (),
        kind: StationKind = "total",
    ) -> FlowStation:
        return self.state_tp(
            label,
            temperature_k=enthalpy_j_per_kg / self.cp_j_per_kg_k,
            pressure_pa=pressure_pa,
            mass_fractions=mass_fractions,
            kind=kind,
        )

    def state_sp(
        self,
        label: str,
        *,
        entropy_j_per_kg_k: float,
        pressure_pa: float,
        mass_fractions: Composition = (),
        kind: StationKind = "total",
    ) -> FlowStation:
        r = self.gas_constant_j_per_kg_k
        temperature_k = self.reference_temperature_k * exp(
            (
                entropy_j_per_kg_k
                + r * log(pressure_pa / self.reference_pressure_pa)
            )
            / self.cp_j_per_kg_k
        )
        return self.state_tp(
            label,
            temperature_k=temperature_k,
            pressure_pa=pressure_pa,
            mass_fractions=mass_fractions,
            kind=kind,
        )


@dataclass(frozen=True)
class StubCombustionBackend:
    """Deterministic equilibrium substitute for whole-engine analytic tests."""

    fuel_air_ratio: float = 0.025
    gas: FlowPropertyBackend = field(default_factory=ConstantIdealGasBackend)
    stoichiometric_fuel_air_ratio: float = 0.068

    def solve_equilibrium(
        self,
        inlet: FlowStation,
        *,
        outlet_pressure_pa: float,
        target_temperature_k: float,
        fuel_temperature_k: float,
        combustion_efficiency: float,
        fuel_lhv_j_per_kg: float,
    ) -> CombustionResult:
        del fuel_temperature_k
        outlet = self.gas.state_tp(
            "4",
            temperature_k=target_temperature_k,
            pressure_pa=outlet_pressure_pa,
            mass_fractions=inlet.mass_fractions,
        )
        return CombustionResult(
            outlet=outlet,
            fuel_air_ratio=self.fuel_air_ratio,
            equivalence_ratio=(
                self.fuel_air_ratio / self.stoichiometric_fuel_air_ratio
            ),
            fuel_lower_heating_value_j_per_kg=fuel_lhv_j_per_kg,
            heat_loss_j_per_kg_core_air=(
                (1.0 - combustion_efficiency)
                * self.fuel_air_ratio
                * fuel_lhv_j_per_kg
            ),
            normalized_mass_residual=0.0,
            normalized_element_residual=0.0,
            normalized_energy_residual=0.0,
            mole_fractions=(),
            mass_fractions=outlet.mass_fractions,
            mechanism_key="stub",
            supports_nox=False,
        )
