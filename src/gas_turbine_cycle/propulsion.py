"""Nozzle expansion, thrust accounting, and turbofan performance metrics."""

from __future__ import annotations

from math import exp, isfinite, log, sqrt

from .turbofan_models import (
    FlowPropertyBackend,
    FlowStation,
    NozzleResult,
    SpoolBalance,
    ThrustBreakdown,
    TurbofanMetrics,
)

_ROOT_ITERATIONS = 128
_MACH_TOLERANCE = 1.0e-12
_EFFICIENCY_TOLERANCE = 1.0e-12


class PropulsionError(RuntimeError):
    """A propulsion calculation failure with a stable error code."""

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


def _nonnegative(name: str, value: float) -> float:
    value = _finite(name, value)
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _unit_interval(name: str, value: float) -> float:
    value = _finite(name, value)
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{name} must be within (0, 1]")
    return value


def _composition(values: tuple[tuple[str, float], ...]) -> None:
    if not values:
        return
    total = 0.0
    species_seen: set[str] = set()
    for species, fraction in values:
        if not isinstance(species, str) or not species.strip():
            raise ValueError("composition species names must be non-empty")
        if species in species_seen:
            raise ValueError("composition species names must be unique")
        species_seen.add(species)
        total += _nonnegative(f"mass fraction for {species}", fraction)
    if total <= 0.0:
        raise ValueError(
            "composition must have a positive total mass fraction"
        )


def _close(left: float, right: float, *, relative: float = 1.0e-10) -> bool:
    return abs(left - right) <= relative * max(1.0, abs(left), abs(right))


def _same_composition(
    left: tuple[tuple[str, float], ...],
    right: tuple[tuple[str, float], ...],
) -> bool:
    if len(left) != len(right):
        return False
    left_by_species = dict(left)
    right_by_species = dict(right)
    return left_by_species.keys() == right_by_species.keys() and all(
        _close(left_by_species[name], right_by_species[name])
        for name in left_by_species
    )


def _total_state_inputs(inlet: FlowStation) -> None:
    if inlet.kind != "total":
        raise ValueError("nozzle inlet must be a total state")
    _positive("inlet temperature", inlet.temperature_k)
    _positive("inlet pressure", inlet.pressure_pa)
    _finite("inlet enthalpy", inlet.enthalpy_j_per_kg)
    _finite("inlet entropy", inlet.entropy_j_per_kg_k)
    _positive("inlet density", inlet.density_kg_per_m3)
    _positive("inlet speed of sound", inlet.speed_of_sound_m_s)
    _positive("inlet cp", inlet.cp_j_per_kg_k)
    _positive("inlet cv", inlet.cv_j_per_kg_k)
    _composition(inlet.mass_fractions)


def _valid_exit(
    state: FlowStation,
    velocity: float,
    *,
    expected_label: str,
    expected_pressure_pa: float,
    expected_composition: tuple[tuple[str, float], ...],
) -> None:
    try:
        if state.kind != "static":
            raise ValueError("nozzle exit must be a static state")
        if state.label != expected_label:
            raise ValueError("nozzle exit label does not match the request")
        _positive("exit temperature", state.temperature_k)
        _positive("exit pressure", state.pressure_pa)
        if not _close(state.pressure_pa, expected_pressure_pa):
            raise ValueError("nozzle exit pressure does not match the request")
        _finite("exit enthalpy", state.enthalpy_j_per_kg)
        _finite("exit entropy", state.entropy_j_per_kg_k)
        _positive("exit density", state.density_kg_per_m3)
        _positive("exit speed of sound", state.speed_of_sound_m_s)
        _positive("exit cp", state.cp_j_per_kg_k)
        _positive("exit cv", state.cv_j_per_kg_k)
        _composition(state.mass_fractions)
        if not _same_composition(state.mass_fractions, expected_composition):
            raise ValueError(
                "nozzle exit composition does not match the inlet"
            )
        _positive("exit velocity", velocity)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PropulsionError(
            "NOZZLE_INVALID_EXIT_STATE",
            f"property backend returned an invalid nozzle exit: {exc}",
        ) from exc


def _nozzle_ledger_inputs(name: str, nozzle: NozzleResult) -> None:
    mass_flow = _nonnegative(f"{name} nozzle mass flow", nozzle.mass_flow_kg_s)
    _unit_interval(f"{name} nozzle efficiency", nozzle.efficiency)
    velocity = _nonnegative(
        f"{name} nozzle exit velocity", nozzle.exit_velocity_m_s
    )
    _nonnegative(f"{name} nozzle exit Mach number", nozzle.exit_mach_number)
    area = _nonnegative(f"{name} nozzle exit area", nozzle.exit_area_m2)
    momentum = _nonnegative(
        f"{name} nozzle momentum thrust", nozzle.gross_momentum_thrust_n
    )
    _nonnegative(f"{name} nozzle pressure thrust", nozzle.pressure_thrust_n)
    if mass_flow > 0.0:
        if nozzle.exit is None:
            raise ValueError(
                f"{name} positive-flow nozzle must have an exit state"
            )
        _positive(f"{name} nozzle exit velocity", velocity)
        _positive(f"{name} nozzle exit area", area)
    tolerance = 1.0e-10 * max(1.0, abs(momentum), abs(mass_flow * velocity))
    if abs(momentum - mass_flow * velocity) > tolerance:
        raise ValueError(f"{name} nozzle momentum ledger does not close")


def _bounded_efficiency(name: str, value: float) -> float:
    value = _finite(name, value)
    if value < -_EFFICIENCY_TOLERANCE or value > 1.0 + _EFFICIENCY_TOLERANCE:
        raise PropulsionError(
            "EFFICIENCY_DOMAIN",
            f"{name} must be within the physical [0, 1] domain",
        )
    return min(1.0, max(0.0, value))


def solve_converging_nozzle(
    inlet: FlowStation,
    *,
    ambient_pressure_pa: float,
    mass_flow_kg_s: float,
    isentropic_efficiency: float,
    properties: FlowPropertyBackend,
    nozzle_name: str,
    outlet_label: str,
) -> NozzleResult:
    """Expand a total state through an idealized converging nozzle."""
    _total_state_inputs(inlet)
    ambient_pressure_pa = _positive("ambient pressure", ambient_pressure_pa)
    mass_flow_kg_s = _nonnegative("mass flow", mass_flow_kg_s)
    isentropic_efficiency = _unit_interval(
        "nozzle efficiency", isentropic_efficiency
    )
    if mass_flow_kg_s == 0.0:
        return NozzleResult(
            nozzle_name,
            inlet,
            None,
            0.0,
            isentropic_efficiency,
            False,
            None,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )
    if inlet.pressure_pa <= ambient_pressure_pa:
        raise PropulsionError(
            "NO_AVAILABLE_NOZZLE_PRESSURE_RATIO",
            "nozzle total pressure must exceed ambient pressure",
        )

    def candidate(pressure_pa: float) -> tuple[FlowStation, float, float]:
        try:
            ideal = properties.state_sp(
                f"{outlet_label}s",
                entropy_j_per_kg_k=inlet.entropy_j_per_kg_k,
                pressure_pa=pressure_pa,
                mass_fractions=inlet.mass_fractions,
                kind="static",
            )
            ideal_enthalpy = _finite(
                "isentropic exit enthalpy", ideal.enthalpy_j_per_kg
            )
            ideal_drop = inlet.enthalpy_j_per_kg - ideal_enthalpy
            enthalpy_tolerance = 1.0e-12 * max(
                1.0, abs(inlet.enthalpy_j_per_kg), abs(ideal_enthalpy)
            )
            if ideal_drop < -enthalpy_tolerance:
                raise ValueError("isentropic expansion increases enthalpy")
            energy_drop = isentropic_efficiency * max(0.0, ideal_drop)
            enthalpy = inlet.enthalpy_j_per_kg - energy_drop
            exit_state = properties.state_hp(
                outlet_label,
                enthalpy_j_per_kg=enthalpy,
                pressure_pa=pressure_pa,
                mass_fractions=inlet.mass_fractions,
                kind="static",
            )
            velocity = sqrt(2.0 * energy_drop)
            _valid_exit(
                exit_state,
                velocity,
                expected_label=outlet_label,
                expected_pressure_pa=pressure_pa,
                expected_composition=inlet.mass_fractions,
            )
            mach = velocity / exit_state.speed_of_sound_m_s
            if not isfinite(mach):
                raise ValueError("exit Mach number is non-finite")
            return exit_state, velocity, mach
        except PropulsionError:
            raise
        except (TypeError, ValueError, OverflowError, RuntimeError) as exc:
            raise PropulsionError(
                "NOZZLE_INVALID_EXIT_STATE",
                f"nozzle exit state could not be constructed: {exc}",
            ) from exc

    exit_state, velocity, mach = candidate(ambient_pressure_pa)
    if mach < 1.0 - _MACH_TOLERANCE:
        choked = False
        critical_pressure_pa = None
        exit_pressure_pa = ambient_pressure_pa
    elif abs(mach - 1.0) <= _MACH_TOLERANCE:
        choked = True
        critical_pressure_pa = ambient_pressure_pa
        exit_pressure_pa = ambient_pressure_pa
    else:
        low_log = log(ambient_pressure_pa)
        high_log = log(inlet.pressure_pa * (1.0 - 1.0e-12))
        low_value = mach - 1.0
        _, _, high_mach = candidate(exp(high_log))
        high_value = high_mach - 1.0
        if low_value < -_MACH_TOLERANCE or high_value > _MACH_TOLERANCE:
            raise PropulsionError(
                "NOZZLE_CRITICAL_PRESSURE_NOT_BRACKETED",
                "sonic nozzle pressure could not be bracketed",
            )
        for _ in range(_ROOT_ITERATIONS):
            middle_log = 0.5 * (low_log + high_log)
            middle_pressure = exp(middle_log)
            _, _, middle_mach = candidate(middle_pressure)
            if middle_mach >= 1.0:
                low_log = middle_log
            else:
                high_log = middle_log
        exit_pressure_pa = exp(0.5 * (low_log + high_log))
        exit_state, velocity, mach = candidate(exit_pressure_pa)
        choked = True
        critical_pressure_pa = exit_pressure_pa

    _valid_exit(
        exit_state,
        velocity,
        expected_label=outlet_label,
        expected_pressure_pa=exit_pressure_pa,
        expected_composition=inlet.mass_fractions,
    )
    area = mass_flow_kg_s / (exit_state.density_kg_per_m3 * velocity)
    momentum = mass_flow_kg_s * velocity
    pressure_thrust = (exit_pressure_pa - ambient_pressure_pa) * area
    values = (area, momentum, pressure_thrust, velocity, mach)
    if not all(isfinite(value) for value in values):
        raise PropulsionError(
            "NOZZLE_INVALID_EXIT_STATE", "nozzle result is non-finite"
        )
    return NozzleResult(
        nozzle_name,
        inlet,
        exit_state,
        mass_flow_kg_s,
        isentropic_efficiency,
        choked,
        critical_pressure_pa,
        velocity,
        mach,
        area,
        momentum,
        pressure_thrust,
    )


def compute_thrust_breakdown(
    core_nozzle: NozzleResult,
    bypass_nozzle: NozzleResult,
    *,
    inlet_air_mass_flow_kg_s: float,
    flight_velocity_m_s: float,
) -> ThrustBreakdown:
    """Build the gross, ram, and net thrust ledger."""
    _nozzle_ledger_inputs("core", core_nozzle)
    _nozzle_ledger_inputs("bypass", bypass_nozzle)
    inlet_air_mass_flow_kg_s = _nonnegative(
        "inlet air mass flow", inlet_air_mass_flow_kg_s
    )
    flight_velocity_m_s = _nonnegative("flight velocity", flight_velocity_m_s)
    gross_momentum = (
        core_nozzle.gross_momentum_thrust_n
        + bypass_nozzle.gross_momentum_thrust_n
    )
    pressure = core_nozzle.pressure_thrust_n + bypass_nozzle.pressure_thrust_n
    gross = gross_momentum + pressure
    ram = inlet_air_mass_flow_kg_s * flight_velocity_m_s
    return ThrustBreakdown(
        gross_momentum, pressure, gross, ram, gross_momentum - ram, gross - ram
    )


def compute_turbofan_metrics(
    *,
    fuel_air_ratio: float,
    core_air_mass_flow_kg_s: float,
    inlet_air_mass_flow_kg_s: float,
    flight_velocity_m_s: float,
    fuel_lower_heating_value_j_per_kg: float,
    core_nozzle: NozzleResult,
    bypass_nozzle: NozzleResult,
    thrust: ThrustBreakdown,
    high_spool: SpoolBalance,
    low_spool: SpoolBalance,
    actual_overall_pressure_ratio: float,
) -> TurbofanMetrics:
    """Compute performance quantities from the completed thrust ledger."""
    fuel_air_ratio = _nonnegative("fuel-air ratio", fuel_air_ratio)
    core_air_mass_flow_kg_s = _positive(
        "core air mass flow", core_air_mass_flow_kg_s
    )
    inlet_air_mass_flow_kg_s = _positive(
        "inlet air mass flow", inlet_air_mass_flow_kg_s
    )
    flight_velocity_m_s = _nonnegative("flight velocity", flight_velocity_m_s)
    fuel_lower_heating_value_j_per_kg = _positive(
        "fuel lower heating value", fuel_lower_heating_value_j_per_kg
    )
    actual_overall_pressure_ratio = _positive(
        "actual overall pressure ratio", actual_overall_pressure_ratio
    )
    if actual_overall_pressure_ratio < 1.0:
        raise ValueError("actual overall pressure ratio must be at least one")
    if inlet_air_mass_flow_kg_s < core_air_mass_flow_kg_s:
        raise ValueError(
            "inlet air mass flow cannot be below core air mass flow"
        )
    _finite("high-spool relative residual", high_spool.relative_residual)
    _finite("low-spool relative residual", low_spool.relative_residual)
    _nozzle_ledger_inputs("core", core_nozzle)
    _nozzle_ledger_inputs("bypass", bypass_nozzle)
    for name, value in (
        ("gross momentum thrust", thrust.gross_momentum_thrust_n),
        ("pressure thrust", thrust.pressure_thrust_n),
        ("gross thrust", thrust.gross_thrust_n),
        ("ram drag", thrust.ram_drag_n),
        ("net momentum thrust", thrust.net_momentum_thrust_n),
        ("net thrust", thrust.net_thrust_n),
    ):
        _finite(name, value)
    if thrust.net_thrust_n <= 0.0:
        raise PropulsionError(
            "NON_POSITIVE_NET_THRUST", "net thrust must be positive"
        )
    expected_thrust = compute_thrust_breakdown(
        core_nozzle,
        bypass_nozzle,
        inlet_air_mass_flow_kg_s=inlet_air_mass_flow_kg_s,
        flight_velocity_m_s=flight_velocity_m_s,
    )
    for field in (
        "gross_momentum_thrust_n",
        "pressure_thrust_n",
        "gross_thrust_n",
        "ram_drag_n",
        "net_momentum_thrust_n",
        "net_thrust_n",
    ):
        if not _close(getattr(thrust, field), getattr(expected_thrust, field)):
            raise PropulsionError(
                "THRUST_LEDGER_MISMATCH",
                "supplied thrust ledger does not close",
            )
    expected_core_gas_flow = core_air_mass_flow_kg_s * (1.0 + fuel_air_ratio)
    expected_bypass_flow = inlet_air_mass_flow_kg_s - core_air_mass_flow_kg_s
    if not _close(
        core_nozzle.mass_flow_kg_s, expected_core_gas_flow
    ) or not _close(bypass_nozzle.mass_flow_kg_s, expected_bypass_flow):
        raise PropulsionError(
            "MASS_FLOW_LEDGER_MISMATCH",
            "core or bypass mass-flow ledger does not close",
        )
    fuel_mass_flow = fuel_air_ratio * core_air_mass_flow_kg_s
    fuel_chemical_power = fuel_mass_flow * fuel_lower_heating_value_j_per_kg
    if fuel_chemical_power <= 0.0 or not isfinite(fuel_chemical_power):
        raise PropulsionError(
            "NON_POSITIVE_FUEL_CHEMICAL_POWER",
            "fuel chemical power must be positive",
        )
    core_velocity = core_nozzle.exit_velocity_m_s
    bypass_velocity = bypass_nozzle.exit_velocity_m_s
    core_gas_mass_flow = core_nozzle.mass_flow_kg_s
    jet_power = (
        0.5
        * (
            core_gas_mass_flow * core_velocity**2
            + bypass_nozzle.mass_flow_kg_s * bypass_velocity**2
            - inlet_air_mass_flow_kg_s * flight_velocity_m_s**2
        )
        + core_nozzle.pressure_thrust_n * core_velocity
        + bypass_nozzle.pressure_thrust_n * bypass_velocity
    )
    if not isfinite(jet_power):
        raise PropulsionError(
            "NON_POSITIVE_JET_POWER", "jet power must be finite"
        )
    propulsive_power = thrust.net_thrust_n * flight_velocity_m_s
    efficiency_split_note = None
    # This jet-power split omits the kinetic energy of fuel carried aboard.
    # With finite fuel mass and nearly equal jet/flight speeds, its apparent
    # propulsive efficiency can exceed one despite positive, usable thrust.
    # Withhold that split rather than clipping it or discarding the design.
    if jet_power <= 0.0 or propulsive_power > jet_power * (
        1.0 + _EFFICIENCY_TOLERANCE
    ):
        thermal_efficiency = None
        propulsive_efficiency = None
        efficiency_split_note = (
            "Jet-power efficiency split is not applicable: finite fuel mass "
            "and the carried-fuel kinetic-energy approximation can yield "
            "nonpositive jet power or an apparent propulsive efficiency "
            "above one. Thrust, TSFC and direct overall efficiency remain "
            "available."
        )
        overall_efficiency = _bounded_efficiency(
            "overall efficiency", propulsive_power / fuel_chemical_power
        )
    else:
        thermal_efficiency = _bounded_efficiency(
            "thermal efficiency", jet_power / fuel_chemical_power
        )
        propulsive_efficiency = _bounded_efficiency(
            "propulsive efficiency", propulsive_power / jet_power
        )
        overall_efficiency = thermal_efficiency * propulsive_efficiency
    return TurbofanMetrics(
        fuel_air_ratio,
        fuel_mass_flow,
        thrust.net_thrust_n / inlet_air_mass_flow_kg_s,
        fuel_mass_flow / thrust.net_thrust_n,
        fuel_mass_flow / thrust.net_thrust_n * 3.6e6,
        jet_power,
        fuel_chemical_power,
        propulsive_power,
        thermal_efficiency,
        propulsive_efficiency,
        overall_efficiency,
        high_spool.relative_residual,
        low_spool.relative_residual,
        actual_overall_pressure_ratio,
        efficiency_split_note,
    )
