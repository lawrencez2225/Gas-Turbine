"""Variable-property inlet, compressor, duct, and turbine calculations."""

from __future__ import annotations

from dataclasses import replace
from math import exp, isfinite, log

from CoolProp.CoolProp import PropsSI

from .turbofan_models import (
    Composition,
    FlowPropertyBackend,
    FlowStation,
    SpoolBalance,
    StationKind,
)


_AIR_FLUID = "HEOS::Air"
_MIN_PRESSURE_PA = 1.0
_ROOT_ITERATIONS = 100


class TurbomachineryError(RuntimeError):
    """A component failure with a stable machine-readable error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _positive(name: str, value: float) -> float:
    value = _finite(name, value)
    if value <= 0.0:
        raise ValueError(f"{name} must be positive")
    return value


def _unit_interval(name: str, value: float) -> float:
    value = _finite(name, value)
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{name} must be within (0, 1]")
    return value


def _composition(values: Composition) -> Composition:
    composition = tuple(values)
    for species, fraction in composition:
        if not species:
            raise ValueError("composition species names must be non-empty")
        if not isfinite(fraction) or fraction < 0.0:
            raise ValueError(
                "composition mass fractions must be finite and non-negative"
            )
    return composition


def _station_inputs(station: FlowStation) -> None:
    _positive("station temperature", station.temperature_k)
    _positive("station pressure", station.pressure_pa)
    _finite("station enthalpy", station.enthalpy_j_per_kg)
    _finite("station entropy", station.entropy_j_per_kg_k)
    _positive("station density", station.density_kg_per_m3)
    _positive("station heat capacity cp", station.cp_j_per_kg_k)
    _positive("station heat capacity cv", station.cv_j_per_kg_k)
    _positive("station speed of sound", station.speed_of_sound_m_s)
    _composition(station.mass_fractions)


def _coolprop_value(
    output: str,
    *inputs: object,
    positive: bool = False,
) -> float:
    try:
        value = float(PropsSI(output, *inputs))
    except (TypeError, ValueError, OverflowError, RuntimeError) as exc:
        raise TurbomachineryError(
            "COOLPROP_STATE_FAILED",
            f"CoolProp could not evaluate {output}",
        ) from exc
    if not isfinite(value) or (positive and value <= 0.0):
        raise TurbomachineryError(
            "COOLPROP_STATE_FAILED",
            f"CoolProp returned an invalid {output}",
        )
    return value


class CoolPropAirFlowProperties:
    """Frozen-composition dry-air properties supplied by CoolProp HEOS."""

    fluid = _AIR_FLUID

    def state_tp(
        self,
        label: str,
        *,
        temperature_k: float,
        pressure_pa: float,
        mass_fractions: Composition = (),
        kind: StationKind = "total",
    ) -> FlowStation:
        """Return a HEOS dry-air state specified by temperature and pressure."""

        temperature_k = _positive("temperature", temperature_k)
        pressure_pa = _positive("pressure", pressure_pa)
        composition = _composition(mass_fractions)
        inputs = ("T", temperature_k, "P", pressure_pa, self.fluid)
        return FlowStation(
            label=label,
            kind=kind,
            temperature_k=temperature_k,
            pressure_pa=pressure_pa,
            enthalpy_j_per_kg=_coolprop_value("Hmass", *inputs),
            entropy_j_per_kg_k=_coolprop_value("Smass", *inputs),
            density_kg_per_m3=_coolprop_value(
                "Dmass", *inputs, positive=True
            ),
            speed_of_sound_m_s=_coolprop_value(
                "A", *inputs, positive=True
            ),
            cp_j_per_kg_k=_coolprop_value(
                "Cpmass", *inputs, positive=True
            ),
            cv_j_per_kg_k=_coolprop_value(
                "Cvmass", *inputs, positive=True
            ),
            mass_fractions=composition,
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
        """Return a HEOS dry-air state specified by enthalpy and pressure."""

        enthalpy_j_per_kg = _finite("enthalpy", enthalpy_j_per_kg)
        pressure_pa = _positive("pressure", pressure_pa)
        composition = _composition(mass_fractions)
        temperature_k = _coolprop_value(
            "T",
            "Hmass",
            enthalpy_j_per_kg,
            "P",
            pressure_pa,
            self.fluid,
            positive=True,
        )
        return self.state_tp(
            label,
            temperature_k=temperature_k,
            pressure_pa=pressure_pa,
            mass_fractions=composition,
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
        """Return a HEOS dry-air state specified by entropy and pressure."""

        entropy_j_per_kg_k = _finite("entropy", entropy_j_per_kg_k)
        pressure_pa = _positive("pressure", pressure_pa)
        composition = _composition(mass_fractions)
        temperature_k = _coolprop_value(
            "T",
            "Smass",
            entropy_j_per_kg_k,
            "P",
            pressure_pa,
            self.fluid,
            positive=True,
        )
        return self.state_tp(
            label,
            temperature_k=temperature_k,
            pressure_pa=pressure_pa,
            mass_fractions=composition,
            kind=kind,
        )


def _isentropic_pressure_for_enthalpy(
    inlet: FlowStation,
    *,
    target_enthalpy_j_per_kg: float,
    properties: FlowPropertyBackend,
) -> float:
    """Solve an isentropic pressure rise for a target total enthalpy."""

    if target_enthalpy_j_per_kg == inlet.enthalpy_j_per_kg:
        return inlet.pressure_pa

    low_log = log(inlet.pressure_pa)

    def residual(log_pressure: float) -> float:
        state = properties.state_sp(
            "2s",
            entropy_j_per_kg_k=inlet.entropy_j_per_kg_k,
            pressure_pa=exp(log_pressure),
            mass_fractions=inlet.mass_fractions,
            kind="total",
        )
        value = state.enthalpy_j_per_kg - target_enthalpy_j_per_kg
        if not isfinite(value):
            raise TurbomachineryError(
                "INLET_TOTAL_PRESSURE_NOT_BRACKETED",
                "inlet pressure residual is non-finite",
            )
        return value

    low_value = residual(low_log)
    if low_value > 0.0:
        raise TurbomachineryError(
            "INLET_TOTAL_PRESSURE_NOT_BRACKETED",
            "isentropic inlet total pressure could not be bracketed",
        )

    high_value = float("-inf")
    high_pressure = 2.0 * inlet.pressure_pa
    for _ in range(64):
        high_log = log(high_pressure)
        high_value = residual(high_log)
        if high_value >= 0.0:
            break
        high_pressure *= 2.0
        if not isfinite(high_pressure):
            break
    if high_value < 0.0:
        raise TurbomachineryError(
            "INLET_TOTAL_PRESSURE_NOT_BRACKETED",
            "isentropic inlet total pressure could not be bracketed",
        )

    for _ in range(_ROOT_ITERATIONS):
        middle_log = 0.5 * (low_log + high_log)
        if residual(middle_log) < 0.0:
            low_log = middle_log
        else:
            high_log = middle_log

    return exp(0.5 * (low_log + high_log))


def solve_inlet(
    ambient_static: FlowStation,
    *,
    mach_number: float,
    pressure_recovery: float,
    properties: FlowPropertyBackend,
    outlet_label: str = "2",
) -> tuple[float, FlowStation]:
    """Convert an ambient static state to the recovered inlet total state."""

    mach_number = _finite("Mach number", mach_number)
    if not 0.0 <= mach_number <= 0.9:
        raise ValueError("Mach number must be within [0, 0.9]")
    pressure_recovery = _unit_interval(
        "pressure recovery", pressure_recovery
    )
    _station_inputs(ambient_static)

    velocity_m_s = mach_number * ambient_static.speed_of_sound_m_s
    total_enthalpy = (
        ambient_static.enthalpy_j_per_kg + 0.5 * velocity_m_s**2
    )
    ideal_total_pressure = _isentropic_pressure_for_enthalpy(
        ambient_static,
        target_enthalpy_j_per_kg=total_enthalpy,
        properties=properties,
    )
    ideal_total = properties.state_hp(
        f"{outlet_label}s",
        enthalpy_j_per_kg=total_enthalpy,
        pressure_pa=ideal_total_pressure,
        mass_fractions=ambient_static.mass_fractions,
        kind="total",
    )
    recovered = apply_adiabatic_pressure_recovery(
        ideal_total,
        pressure_recovery=pressure_recovery,
        properties=properties,
        outlet_label=outlet_label,
    )
    return velocity_m_s, recovered


def compress_flow(
    inlet: FlowStation,
    *,
    outlet_pressure_pa: float,
    isentropic_efficiency: float,
    properties: FlowPropertyBackend,
    outlet_label: str,
) -> FlowStation:
    """Compress a frozen-composition flow to a prescribed total pressure."""

    outlet_pressure_pa = _positive(
        "outlet pressure", outlet_pressure_pa
    )
    isentropic_efficiency = _unit_interval(
        "isentropic efficiency", isentropic_efficiency
    )
    _station_inputs(inlet)
    if outlet_pressure_pa <= inlet.pressure_pa:
        raise ValueError(
            "compressor outlet pressure must exceed inlet pressure"
        )

    ideal = properties.state_sp(
        f"{outlet_label}s",
        entropy_j_per_kg_k=inlet.entropy_j_per_kg_k,
        pressure_pa=outlet_pressure_pa,
        mass_fractions=inlet.mass_fractions,
        kind=inlet.kind,
    )
    outlet_enthalpy = inlet.enthalpy_j_per_kg + (
        ideal.enthalpy_j_per_kg - inlet.enthalpy_j_per_kg
    ) / isentropic_efficiency
    return properties.state_hp(
        outlet_label,
        enthalpy_j_per_kg=outlet_enthalpy,
        pressure_pa=outlet_pressure_pa,
        mass_fractions=inlet.mass_fractions,
        kind=inlet.kind,
    )


def apply_adiabatic_pressure_recovery(
    inlet: FlowStation,
    *,
    pressure_recovery: float,
    properties: FlowPropertyBackend,
    outlet_label: str,
) -> FlowStation:
    """Apply a total-pressure loss while preserving flow enthalpy."""

    pressure_recovery = _unit_interval(
        "pressure recovery", pressure_recovery
    )
    _station_inputs(inlet)
    return properties.state_hp(
        outlet_label,
        enthalpy_j_per_kg=inlet.enthalpy_j_per_kg,
        pressure_pa=pressure_recovery * inlet.pressure_pa,
        mass_fractions=inlet.mass_fractions,
        kind=inlet.kind,
    )


def expand_turbine_for_load(
    inlet: FlowStation,
    *,
    shaft_name: str,
    required_shaft_work_j_per_kg_core_air: float,
    gas_to_core_mass_ratio: float,
    isentropic_efficiency: float,
    mechanical_efficiency: float,
    properties: FlowPropertyBackend,
    outlet_label: str,
) -> tuple[FlowStation, SpoolBalance]:
    """Expand a turbine until it delivers the requested shaft work."""

    if shaft_name not in {"high", "low"}:
        raise ValueError("shaft name must be 'high' or 'low'")
    required_work = _finite(
        "required shaft work", required_shaft_work_j_per_kg_core_air
    )
    if required_work < 0.0:
        raise ValueError("required shaft work must be non-negative")
    gas_to_core_mass_ratio = _positive(
        "gas-to-core mass ratio", gas_to_core_mass_ratio
    )
    isentropic_efficiency = _unit_interval(
        "isentropic efficiency", isentropic_efficiency
    )
    mechanical_efficiency = _unit_interval(
        "mechanical efficiency", mechanical_efficiency
    )
    _station_inputs(inlet)

    if required_work == 0.0:
        outlet = replace(inlet, label=outlet_label)
        return outlet, SpoolBalance(
            name=shaft_name,
            compressor_or_fan_demand_j_per_kg_core_air=0.0,
            turbine_gas_power_j_per_kg_core_air=0.0,
            delivered_shaft_power_j_per_kg_core_air=0.0,
            mechanical_loss_j_per_kg_core_air=0.0,
            residual_j_per_kg_core_air=0.0,
            relative_residual=0.0,
        )

    gas_drop = required_work / (
        gas_to_core_mass_ratio * mechanical_efficiency
    )
    outlet_enthalpy = inlet.enthalpy_j_per_kg - gas_drop
    ideal_outlet_enthalpy = inlet.enthalpy_j_per_kg - (
        inlet.enthalpy_j_per_kg - outlet_enthalpy
    ) / isentropic_efficiency
    prefix = "HPT" if shaft_name == "high" else "LPT"

    minimum_pressure = max(
        _MIN_PRESSURE_PA, inlet.pressure_pa * 1.0e-6
    )
    high_pressure = inlet.pressure_pa * (1.0 - 1.0e-12)

    def residual(pressure_pa: float) -> float:
        ideal = properties.state_sp(
            f"{outlet_label}s",
            entropy_j_per_kg_k=inlet.entropy_j_per_kg_k,
            pressure_pa=pressure_pa,
            mass_fractions=inlet.mass_fractions,
            kind=inlet.kind,
        )
        value = ideal.enthalpy_j_per_kg - ideal_outlet_enthalpy
        if not isfinite(value):
            raise TurbomachineryError(
                "TURBINE_PRESSURE_NOT_BRACKETED",
                "turbine pressure residual is non-finite",
            )
        return value

    high_value = residual(high_pressure)
    tolerance = 1.0e-10 * max(
        abs(inlet.enthalpy_j_per_kg),
        abs(ideal_outlet_enthalpy),
        1.0,
    )
    if high_value < -tolerance:
        raise TurbomachineryError(
            "TURBINE_PRESSURE_NOT_BRACKETED",
            "turbine outlet pressure could not be bracketed",
        )

    high_log_limit = log(high_pressure)
    minimum_log = log(minimum_pressure)
    last_valid_pressure = high_pressure
    domain_error: Exception | None = None
    low_pressure: float | None = None
    for step in range(1, _ROOT_ITERATIONS + 1):
        candidate_log = high_log_limit + (
            minimum_log - high_log_limit
        ) * step / _ROOT_ITERATIONS
        candidate_pressure = exp(candidate_log)
        try:
            candidate_value = residual(candidate_pressure)
        except TurbomachineryError:
            raise
        except (TypeError, ValueError, OverflowError, RuntimeError) as exc:
            domain_error = exc
            invalid_log = candidate_log
            valid_log = log(last_valid_pressure)
            for _ in range(_ROOT_ITERATIONS):
                middle_log = 0.5 * (invalid_log + valid_log)
                middle_pressure = exp(middle_log)
                try:
                    middle_value = residual(middle_pressure)
                except TurbomachineryError:
                    raise
                except (TypeError, ValueError, OverflowError, RuntimeError):
                    invalid_log = middle_log
                    continue
                if middle_value <= 0.0:
                    low_pressure = middle_pressure
                    high_pressure = last_valid_pressure
                    break
                valid_log = middle_log
                last_valid_pressure = middle_pressure
            break
        if candidate_value <= 0.0:
            low_pressure = candidate_pressure
            high_pressure = last_valid_pressure
            break
        last_valid_pressure = candidate_pressure

    if low_pressure is None:
        error = TurbomachineryError(
            f"{prefix}_INSUFFICIENT_ENTHALPY",
            f"{shaft_name}-pressure turbine has insufficient inlet enthalpy",
        )
        if domain_error is not None:
            raise error from domain_error
        raise error

    low_log = log(low_pressure)
    high_log = log(high_pressure)
    for _ in range(_ROOT_ITERATIONS):
        middle_log = 0.5 * (low_log + high_log)
        middle_pressure = exp(middle_log)
        if residual(middle_pressure) < 0.0:
            low_log = middle_log
        else:
            high_log = middle_log

    outlet_pressure = exp(0.5 * (low_log + high_log))
    outlet = properties.state_hp(
        outlet_label,
        enthalpy_j_per_kg=outlet_enthalpy,
        pressure_pa=outlet_pressure,
        mass_fractions=inlet.mass_fractions,
        kind=inlet.kind,
    )

    turbine_gas_power = gas_to_core_mass_ratio * (
        inlet.enthalpy_j_per_kg - outlet.enthalpy_j_per_kg
    )
    delivered_shaft_power = (
        mechanical_efficiency * turbine_gas_power
    )
    mechanical_loss = turbine_gas_power - delivered_shaft_power
    balance_residual = delivered_shaft_power - required_work
    balance = SpoolBalance(
        name=shaft_name,
        compressor_or_fan_demand_j_per_kg_core_air=required_work,
        turbine_gas_power_j_per_kg_core_air=turbine_gas_power,
        delivered_shaft_power_j_per_kg_core_air=delivered_shaft_power,
        mechanical_loss_j_per_kg_core_air=mechanical_loss,
        residual_j_per_kg_core_air=balance_residual,
        relative_residual=balance_residual / required_work,
    )
    return outlet, balance
