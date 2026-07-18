"""Cantera equilibrium combustion and frozen-composition flow properties."""

from __future__ import annotations

from math import isfinite
from pathlib import Path
from typing import Literal, Sequence

import cantera as ct

from .mechanisms import MechanismMissingError, MechanismSpec, resolve_mechanism
from .turbofan_models import (
    CombustionResult,
    Composition,
    FlowStation,
    StationKind,
)


FAR_MIN = 1e-6
FAR_MAX = 0.12
FAR_TEMPERATURE_TOLERANCE_K = 0.05
FAR_MAX_ITERATIONS = 80


def composition_tuple(
    names: Sequence[str],
    fractions: Sequence[float],
    cutoff: float = 1e-14,
) -> Composition:
    """Return an immutable, deterministic representation of a composition."""
    return tuple(
        (name, float(value))
        for name, value in zip(names, fractions, strict=True)
        if value >= cutoff
    )


class CanteraCombustionBackend:
    """Equilibrium combustor whose mutable Cantera state is instance-local."""

    def __init__(self, mechanism: MechanismSpec) -> None:
        self.mechanism = mechanism
        if mechanism.phase_name is None:
            self._gas = ct.Solution(mechanism.input_file)
        else:
            self._gas = ct.Solution(mechanism.input_file, mechanism.phase_name)

    @property
    def _air_mole_fractions(self) -> dict[str, float]:
        return {
            self.mechanism.oxygen_species: 1.0,
            self.mechanism.nitrogen_species: 3.76,
        }

    @property
    def _fuel_mass_fractions(self) -> dict[str, float]:
        return {self.mechanism.fuel_species: 1.0}

    def _set_frozen_mass_fractions(self, mass_fractions: Composition) -> None:
        if mass_fractions:
            self._gas.Y = dict(mass_fractions)
        else:
            self._gas.X = self._air_mole_fractions

    def _station(
        self,
        label: str,
        kind: StationKind,
        mass_fractions: Composition,
    ) -> FlowStation:
        frozen = mass_fractions or composition_tuple(
            self._gas.species_names, self._gas.Y
        )
        return FlowStation(
            label=label,
            kind=kind,
            temperature_k=float(self._gas.T),
            pressure_pa=float(self._gas.P),
            enthalpy_j_per_kg=float(self._gas.enthalpy_mass),
            entropy_j_per_kg_k=float(self._gas.entropy_mass),
            density_kg_per_m3=float(self._gas.density),
            speed_of_sound_m_s=float(self._gas.sound_speed),
            cp_j_per_kg_k=float(self._gas.cp_mass),
            cv_j_per_kg_k=float(self._gas.cv_mass),
            mass_fractions=frozen,
        )

    def state_tp(
        self,
        label: str,
        *,
        temperature_k: float,
        pressure_pa: float,
        mass_fractions: Composition = (),
        kind: StationKind = "total",
    ) -> FlowStation:
        """Construct a TP state without changing its chemical composition."""
        self._set_frozen_mass_fractions(mass_fractions)
        self._gas.TP = temperature_k, pressure_pa
        return self._station(label, kind, mass_fractions)

    def state_hp(
        self,
        label: str,
        *,
        enthalpy_j_per_kg: float,
        pressure_pa: float,
        mass_fractions: Composition = (),
        kind: StationKind = "total",
    ) -> FlowStation:
        """Construct an HP state without changing its chemical composition."""
        self._set_frozen_mass_fractions(mass_fractions)
        self._gas.HP = enthalpy_j_per_kg, pressure_pa
        return self._station(label, kind, mass_fractions)

    def state_sp(
        self,
        label: str,
        *,
        entropy_j_per_kg_k: float,
        pressure_pa: float,
        mass_fractions: Composition = (),
        kind: StationKind = "total",
    ) -> FlowStation:
        """Construct an SP state without changing its chemical composition."""
        self._set_frozen_mass_fractions(mass_fractions)
        self._gas.SP = entropy_j_per_kg_k, pressure_pa
        return self._station(label, kind, mass_fractions)

    def _failed_result(
        self,
        issue: str,
        fuel_lhv_j_per_kg: float,
    ) -> CombustionResult:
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
            mechanism_key=self.mechanism.key,
            supports_nox=self.mechanism.supports_nox,
            issues=(issue,),
        )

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
        """Solve the fuel-air ratio that reaches a target equilibrium TIT."""
        scalar_inputs = (
            inlet.temperature_k,
            inlet.pressure_pa,
            outlet_pressure_pa,
            target_temperature_k,
            fuel_temperature_k,
            combustion_efficiency,
            fuel_lhv_j_per_kg,
        )
        if not all(isfinite(value) for value in scalar_inputs):
            return self._failed_result(
                "COMBUSTION_EQUILIBRIUM_FAILED", fuel_lhv_j_per_kg
            )

        try:
            self._gas.TPX = (
                inlet.temperature_k,
                inlet.pressure_pa,
                self._air_mole_fractions,
            )
            h_air = float(self._gas.enthalpy_mass)
            y_air = self._gas.Y.copy()

            self._gas.TPY = (
                fuel_temperature_k,
                inlet.pressure_pa,
                self._fuel_mass_fractions,
            )
            h_fuel = float(self._gas.enthalpy_mass)
            y_fuel = self._gas.Y.copy()

            def evaluate(far: float) -> tuple[float, float, object]:
                heat_loss = (
                    (1.0 - combustion_efficiency)
                    * far
                    * fuel_lhv_j_per_kg
                )
                h_mixture = (
                    h_air + far * h_fuel - heat_loss
                ) / (1.0 + far)
                y_mixture = (y_air + far * y_fuel) / (1.0 + far)
                self._gas.HPY = h_mixture, outlet_pressure_pa, y_mixture
                element_input = tuple(
                    self._gas.elemental_mass_fraction(index)
                    for index in range(self._gas.n_elements)
                )
                equivalence_ratio = float(
                    self._gas.equivalence_ratio(
                        fuel=self.mechanism.fuel_species,
                        oxidizer=self._air_mole_fractions,
                    )
                )
                self._gas.equilibrate("HP")
                residual = float(self._gas.T - target_temperature_k)
                if not isfinite(residual):
                    raise ValueError("non-finite equilibrium temperature residual")
                return (
                    residual,
                    equivalence_ratio,
                    (h_mixture, y_mixture, element_input),
                )

            low_residual, _, _ = evaluate(FAR_MIN)
            high_residual, _, _ = evaluate(FAR_MAX)
            if low_residual * high_residual > 0.0:
                return self._failed_result(
                    "COMBUSTION_FAR_NOT_BRACKETED", fuel_lhv_j_per_kg
                )

            low = FAR_MIN
            high = FAR_MAX
            far = low
            final_data = None
            equivalence_ratio = 0.0
            for _ in range(FAR_MAX_ITERATIONS):
                far = 0.5 * (low + high)
                residual, equivalence_ratio, final_data = evaluate(far)
                if abs(residual) <= FAR_TEMPERATURE_TOLERANCE_K:
                    break
                if low_residual * residual <= 0.0:
                    high = far
                else:
                    low = far
                    low_residual = residual

            assert final_data is not None
            h_mixture, y_mixture, element_input = final_data
            mass_fractions = composition_tuple(
                self._gas.species_names, self._gas.Y
            )
            mole_fractions = composition_tuple(
                self._gas.species_names, self._gas.X
            )
            outlet = self._station("4", "total", mass_fractions)
            element_output = tuple(
                self._gas.elemental_mass_fraction(index)
                for index in range(self._gas.n_elements)
            )
            element_scale = max(max(element_input), 1.0e-300)
            element_residual = max(
                abs(before - after)
                for before, after in zip(
                    element_input, element_output, strict=True
                )
            ) / element_scale
            mass_residual = abs(sum(y_mixture) - sum(self._gas.Y))
            energy_residual = abs(
                float(self._gas.enthalpy_mass) - h_mixture
            ) / max(abs(h_mixture), 1.0)
            heat_loss = (
                (1.0 - combustion_efficiency)
                * far
                * fuel_lhv_j_per_kg
            )
            return CombustionResult(
                outlet=outlet,
                fuel_air_ratio=far,
                equivalence_ratio=equivalence_ratio,
                fuel_lower_heating_value_j_per_kg=fuel_lhv_j_per_kg,
                heat_loss_j_per_kg_core_air=heat_loss,
                normalized_mass_residual=mass_residual,
                normalized_element_residual=element_residual,
                normalized_energy_residual=energy_residual,
                mole_fractions=mole_fractions,
                mass_fractions=mass_fractions,
                mechanism_key=self.mechanism.key,
                supports_nox=self.mechanism.supports_nox,
            )
        except (ct.CanteraError, ValueError):
            return self._failed_result(
                "COMBUSTION_EQUILIBRIUM_FAILED", fuel_lhv_j_per_kg
            )


def create_default_combustion_backend(
    choice: Literal["hychem-a2-nox", "ndodecane-reitz"] = "hychem-a2-nox",
    *,
    project_root: Path | None = None,
) -> CanteraCombustionBackend:
    """Create the selected backend, falling back offline when HyChem is absent."""
    try:
        mechanism = resolve_mechanism(choice, project_root=project_root)
    except MechanismMissingError:
        mechanism = resolve_mechanism("ndodecane-reitz")
    return CanteraCombustionBackend(mechanism)
