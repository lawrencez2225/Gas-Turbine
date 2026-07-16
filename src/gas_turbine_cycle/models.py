"""Immutable data models shared by thermodynamic calculations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CycleInputs:
    """Inputs for a simple Brayton-cycle calculation in SI units."""

    inlet_temperature_k: float = 288.15
    inlet_pressure_pa: float = 101_325.0
    pressure_ratio: float = 10.0
    turbine_inlet_temperature_k: float = 1_400.0
    compressor_efficiency: float = 0.85
    turbine_efficiency: float = 0.90


@dataclass(frozen=True, slots=True)
class StatePoint:
    """Thermodynamic state of dry air, expressed in SI mass-specific units."""

    label: str
    temperature_k: float
    pressure_pa: float
    enthalpy_j_per_kg: float
    entropy_j_per_kg_k: float
    cp_j_per_kg_k: float
    cv_j_per_kg_k: float

    @property
    def gamma(self) -> float:
        """Specific-heat ratio at this state."""

        return self.cp_j_per_kg_k / self.cv_j_per_kg_k
