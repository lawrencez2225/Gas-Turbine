"""Variable-property simple Brayton-cycle solver.

All calculations use SI units.  Work and heat are positive magnitudes per unit
mass of circulating air; the compressor work is therefore an input magnitude.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal, Protocol

from .models import CycleInputs, StatePoint
from .thermodynamics import AirProperties, PropertyLookupError

PRESSURE_RATIO_MIN = 2.0
PRESSURE_RATIO_MAX = 60.0
_NORMALIZED_ENERGY_TOLERANCE = 1e-8
_ENTROPY_GENERATION_TOLERANCE_J_PER_KG_K = -1e-4


class PropertyProvider(Protocol):
    """Minimum property interface needed by the cycle solver."""

    def state_tp(
        self,
        label: str,
        *,
        temperature_k: float,
        pressure_pa: float,
    ) -> StatePoint: ...

    def state_ps(
        self,
        label: str,
        *,
        pressure_pa: float,
        entropy_j_per_kg_k: float,
    ) -> StatePoint: ...

    def state_ph(
        self,
        label: str,
        *,
        pressure_pa: float,
        enthalpy_j_per_kg: float,
    ) -> StatePoint: ...


@dataclass(frozen=True, slots=True)
class CycleMetrics:
    """Performance and consistency metrics for one resolved cycle."""

    compressor_work_j_per_kg: float
    turbine_work_j_per_kg: float
    net_work_j_per_kg: float
    heat_input_j_per_kg: float
    heat_rejected_j_per_kg: float
    thermal_efficiency: float
    back_work_ratio: float
    energy_residual_j_per_kg: float
    normalized_energy_residual: float
    compressor_entropy_generation_j_per_kg_k: float
    turbine_entropy_generation_j_per_kg_k: float


@dataclass(frozen=True, slots=True)
class CycleResult:
    """Solved states, metrics, and validation status for one cycle."""

    inputs: CycleInputs
    mode: Literal["actual", "ideal"]
    states: dict[str, StatePoint]
    metrics: CycleMetrics | None
    issues: tuple[str, ...] = ()
    compressor_isentropic_outlet: StatePoint | None = None
    turbine_isentropic_outlet: StatePoint | None = None

    @property
    def valid(self) -> bool:
        return not self.issues and self.metrics is not None

    def state(self, label: str) -> StatePoint:
        """Return a numbered state; unknown labels raise ``KeyError``."""

        return self.states[label]

    def _metric(self, name: str) -> float:
        if self.metrics is None:
            return float("nan")
        return getattr(self.metrics, name)

    @property
    def compressor_work_j_per_kg(self) -> float:
        return self._metric("compressor_work_j_per_kg")

    @property
    def turbine_work_j_per_kg(self) -> float:
        return self._metric("turbine_work_j_per_kg")

    @property
    def net_work_j_per_kg(self) -> float:
        return self._metric("net_work_j_per_kg")

    @property
    def heat_input_j_per_kg(self) -> float:
        return self._metric("heat_input_j_per_kg")

    @property
    def heat_rejected_j_per_kg(self) -> float:
        return self._metric("heat_rejected_j_per_kg")

    @property
    def thermal_efficiency(self) -> float:
        return self._metric("thermal_efficiency")

    @property
    def back_work_ratio(self) -> float:
        return self._metric("back_work_ratio")

    @property
    def energy_residual_j_per_kg(self) -> float:
        return self._metric("energy_residual_j_per_kg")

    @property
    def normalized_energy_residual(self) -> float:
        return self._metric("normalized_energy_residual")

    @property
    def compressor_entropy_generation_j_per_kg_k(self) -> float:
        return self._metric("compressor_entropy_generation_j_per_kg_k")

    @property
    def turbine_entropy_generation_j_per_kg_k(self) -> float:
        return self._metric("turbine_entropy_generation_j_per_kg_k")


def solve_cycle(
    inputs: CycleInputs,
    properties: PropertyProvider | None = None,
    ideal: bool = False,
) -> CycleResult:
    """Solve a simple Brayton cycle with variable dry-air properties.

    Setting ``ideal`` to true changes only the two adiabatic component
    efficiencies to unity; the same variable-property backend is retained.
    Invalid inputs and physically invalid resolved points are returned as an
    invalid ``CycleResult`` so parameter sweeps can mask them without raising.
    """

    mode: Literal["actual", "ideal"] = "ideal" if ideal else "actual"
    input_issues = _validate_inputs(inputs)
    if input_issues:
        return CycleResult(inputs, mode, {}, None, input_issues)

    air = properties if properties is not None else AirProperties()
    compressor_efficiency = 1.0 if ideal else inputs.compressor_efficiency
    turbine_efficiency = 1.0 if ideal else inputs.turbine_efficiency
    pressure_2_pa = inputs.inlet_pressure_pa * inputs.pressure_ratio

    try:
        state_1 = air.state_tp(
            "1",
            temperature_k=inputs.inlet_temperature_k,
            pressure_pa=inputs.inlet_pressure_pa,
        )
        state_2s = air.state_ps(
            "2s",
            pressure_pa=pressure_2_pa,
            entropy_j_per_kg_k=state_1.entropy_j_per_kg_k,
        )
        enthalpy_2 = (
            state_1.enthalpy_j_per_kg
            + (state_2s.enthalpy_j_per_kg - state_1.enthalpy_j_per_kg)
            / compressor_efficiency
        )
        state_2 = air.state_ph(
            "2",
            pressure_pa=pressure_2_pa,
            enthalpy_j_per_kg=enthalpy_2,
        )
        state_3 = air.state_tp(
            "3",
            temperature_k=inputs.turbine_inlet_temperature_k,
            pressure_pa=pressure_2_pa,
        )
        state_4s = air.state_ps(
            "4s",
            pressure_pa=inputs.inlet_pressure_pa,
            entropy_j_per_kg_k=state_3.entropy_j_per_kg_k,
        )
        enthalpy_4 = state_3.enthalpy_j_per_kg - turbine_efficiency * (
            state_3.enthalpy_j_per_kg - state_4s.enthalpy_j_per_kg
        )
        state_4 = air.state_ph(
            "4",
            pressure_pa=inputs.inlet_pressure_pa,
            enthalpy_j_per_kg=enthalpy_4,
        )
    except PropertyLookupError:
        return CycleResult(inputs, mode, {}, None, ("PROPERTY_LOOKUP",))

    states = {"1": state_1, "2": state_2, "3": state_3, "4": state_4}
    metrics = _calculate_metrics(state_1, state_2, state_3, state_4)
    issues = _validate_resolved_cycle(states, metrics)
    return CycleResult(
        inputs=inputs,
        mode=mode,
        states=states,
        metrics=metrics,
        issues=issues,
        compressor_isentropic_outlet=state_2s,
        turbine_isentropic_outlet=state_4s,
    )


def _calculate_metrics(
    state_1: StatePoint,
    state_2: StatePoint,
    state_3: StatePoint,
    state_4: StatePoint,
) -> CycleMetrics:
    compressor_work = state_2.enthalpy_j_per_kg - state_1.enthalpy_j_per_kg
    turbine_work = state_3.enthalpy_j_per_kg - state_4.enthalpy_j_per_kg
    net_work = turbine_work - compressor_work
    heat_input = state_3.enthalpy_j_per_kg - state_2.enthalpy_j_per_kg
    heat_rejected = state_4.enthalpy_j_per_kg - state_1.enthalpy_j_per_kg
    energy_residual = heat_input - heat_rejected - net_work
    normalizer = max(abs(heat_input), 1_000.0)

    return CycleMetrics(
        compressor_work_j_per_kg=compressor_work,
        turbine_work_j_per_kg=turbine_work,
        net_work_j_per_kg=net_work,
        heat_input_j_per_kg=heat_input,
        heat_rejected_j_per_kg=heat_rejected,
        thermal_efficiency=_safe_ratio(net_work, heat_input),
        back_work_ratio=_safe_ratio(compressor_work, turbine_work),
        energy_residual_j_per_kg=energy_residual,
        normalized_energy_residual=abs(energy_residual) / normalizer,
        compressor_entropy_generation_j_per_kg_k=(
            state_2.entropy_j_per_kg_k - state_1.entropy_j_per_kg_k
        ),
        turbine_entropy_generation_j_per_kg_k=(
            state_4.entropy_j_per_kg_k - state_3.entropy_j_per_kg_k
        ),
    )


def _validate_inputs(inputs: CycleInputs) -> tuple[str, ...]:
    rules = (
        (
            inputs.inlet_temperature_k,
            250.0,
            330.0,
            "INLET_TEMPERATURE_RANGE",
        ),
        (
            inputs.inlet_pressure_pa,
            50_000.0,
            150_000.0,
            "INLET_PRESSURE_RANGE",
        ),
        (
            inputs.pressure_ratio,
            PRESSURE_RATIO_MIN,
            PRESSURE_RATIO_MAX,
            "PRESSURE_RATIO_RANGE",
        ),
        (
            inputs.turbine_inlet_temperature_k,
            1_000.0,
            1_800.0,
            "TURBINE_INLET_TEMPERATURE_RANGE",
        ),
        (
            inputs.compressor_efficiency,
            0.70,
            1.00,
            "COMPRESSOR_EFFICIENCY_RANGE",
        ),
        (
            inputs.turbine_efficiency,
            0.70,
            1.00,
            "TURBINE_EFFICIENCY_RANGE",
        ),
    )
    return tuple(
        code
        for value, lower, upper, code in rules
        if not _is_within(value, lower, upper)
    )


def _validate_resolved_cycle(
    states: dict[str, StatePoint], metrics: CycleMetrics
) -> tuple[str, ...]:
    issues: list[str] = []
    if states["3"].temperature_k <= states["2"].temperature_k:
        issues.append("NO_HEAT_ADDITION")
    if any(
        value <= 0.0
        for value in (
            metrics.heat_input_j_per_kg,
            metrics.heat_rejected_j_per_kg,
            metrics.turbine_work_j_per_kg,
            metrics.net_work_j_per_kg,
        )
    ):
        issues.append("NON_POSITIVE_FLOW")
    if not 0.0 < metrics.thermal_efficiency < 1.0:
        issues.append("EFFICIENCY_DOMAIN")
    if metrics.normalized_energy_residual > _NORMALIZED_ENERGY_TOLERANCE:
        issues.append("ENERGY_RESIDUAL")
    if (
        metrics.compressor_entropy_generation_j_per_kg_k
        < _ENTROPY_GENERATION_TOLERANCE_J_PER_KG_K
        or metrics.turbine_entropy_generation_j_per_kg_k
        < _ENTROPY_GENERATION_TOLERANCE_J_PER_KG_K
    ):
        issues.append("NEGATIVE_ENTROPY_GENERATION")
    return tuple(issues)


def _is_within(value: float, lower: float, upper: float) -> bool:
    try:
        return isfinite(value) and lower <= value <= upper
    except TypeError:
        return False


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator != 0.0 else float("nan")
