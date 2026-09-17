"""Complete design-point solver for a two-spool separate-flow turbofan."""

from __future__ import annotations

from dataclasses import fields, replace
from math import isfinite

from .atmosphere import resolve_ambient
from .combustion import create_default_combustion_backend
from .propulsion import (
    PropulsionError,
    compute_thrust_breakdown,
    compute_turbofan_metrics,
    solve_converging_nozzle,
)
from .turbofan_models import (
    STATION_ORDER,
    AmbientState,
    CombustionBackend,
    CombustionResult,
    FlowPropertyBackend,
    FlowStation,
    NozzleResult,
    SpoolBalance,
    ThrustBreakdown,
    TurbofanInputs,
    TurbofanMetrics,
    TurbofanResult,
)
from .turbomachinery import (
    CoolPropAirFlowProperties,
    TurbomachineryError,
    apply_adiabatic_pressure_recovery,
    compress_flow,
    expand_turbine_for_load,
    solve_inlet,
)

_PROPERTY_METHODS = ("state_tp", "state_hp", "state_sp")
_MASS_BALANCE_RESIDUAL_LIMIT = 1.0e-12
_ELEMENT_BALANCE_RESIDUAL_LIMIT = 1.0e-8
_ENERGY_BALANCE_RESIDUAL_LIMIT = 1.0e-7
_SPOOL_POWER_RESIDUAL_LIMIT = 1.0e-9


def _ordered_stations(
    stations: dict[str, FlowStation],
) -> dict[str, FlowStation]:
    """Return resolved stations in the published engine order."""
    return {
        label: stations[label] for label in STATION_ORDER if label in stations
    }


def _result(
    inputs: TurbofanInputs,
    *,
    ambient: AmbientState | None,
    flight_velocity_m_s: float,
    stations: dict[str, FlowStation],
    combustion: CombustionResult | None,
    high_spool: SpoolBalance | None,
    low_spool: SpoolBalance | None,
    core_nozzle: NozzleResult | None,
    bypass_nozzle: NozzleResult | None,
    thrust: ThrustBreakdown | None,
    metrics: TurbofanMetrics | None,
    issues: tuple[str, ...] = (),
) -> TurbofanResult:
    """Build a complete or partial result with deterministic station order."""
    return TurbofanResult(
        inputs=inputs,
        ambient=ambient,
        flight_velocity_m_s=flight_velocity_m_s,
        stations=_ordered_stations(stations),
        combustion=combustion,
        high_spool=high_spool,
        low_spool=low_spool,
        core_nozzle=core_nozzle,
        bypass_nozzle=bypass_nozzle,
        thrust=thrust,
        metrics=metrics,
        issues=issues,
    )


def _empty_result(inputs: TurbofanInputs, issue: str) -> TurbofanResult:
    """Return an invalid result before any component has been evaluated."""
    return _result(
        inputs,
        ambient=None,
        flight_velocity_m_s=0.0,
        stations={},
        combustion=None,
        high_spool=None,
        low_spool=None,
        core_nozzle=None,
        bypass_nozzle=None,
        thrust=None,
        metrics=None,
        issues=(issue,),
    )


def _validate_inputs(inputs: TurbofanInputs) -> str | None:
    """Validate scalar inputs before building expensive default backends."""
    if not isinstance(inputs, TurbofanInputs):
        return "INVALID_INPUT"
    if inputs.ambient_mode not in {"isa", "manual"}:
        return "INVALID_INPUT"
    try:
        for item in fields(TurbofanInputs):
            if item.name == "ambient_mode":
                continue
            if not isfinite(float(getattr(inputs, item.name))):
                return "INVALID_INPUT"
    except (AttributeError, TypeError, ValueError):
        return "INVALID_INPUT"

    if inputs.core_air_mass_flow_kg_s <= 0.0 or inputs.bypass_ratio < 0.0:
        return "INVALID_INPUT"
    if (
        not 0.0 < inputs.combustion_efficiency <= 1.0
        or not 0.0 < inputs.combustor_pressure_recovery <= 1.0
        or inputs.turbine_inlet_temperature_k <= 0.0
        or inputs.fuel_temperature_k <= 0.0
        or inputs.fuel_lhv_j_per_kg <= 0.0
    ):
        return "INVALID_INPUT"
    if (
        inputs.fan_pressure_ratio < 1.0
        or inputs.overall_pressure_ratio <= inputs.fan_pressure_ratio
        or (inputs.fan_pressure_ratio == 1.0 and inputs.bypass_ratio != 0.0)
    ):
        return "INVALID_OPR_OR_FPR"
    return None


def _has_property_interface(candidate: object) -> bool:
    return all(
        callable(getattr(candidate, method, None))
        for method in _PROPERTY_METHODS
    )


def _combustion_properties(combustion: object) -> FlowPropertyBackend | None:
    """Resolve the frozen-product backend for turbines and the core nozzle."""
    candidate = getattr(combustion, "gas", combustion)
    if not _has_property_interface(candidate):
        return None
    return candidate  # type: ignore[return-value]


def solve_turbofan(
    inputs: TurbofanInputs,
    air_properties: FlowPropertyBackend | None = None,
    combustion: CombustionBackend | None = None,
) -> TurbofanResult:
    """Solve one two-spool, separate-flow turbofan design point.

    Ordinary physical failures are returned as stable issue codes together with
    every station and ledger that was completed before the failure.
    """
    input_issue = _validate_inputs(inputs)
    if input_issue is not None:
        return _empty_result(inputs, input_issue)

    air = (
        air_properties
        if air_properties is not None
        else CoolPropAirFlowProperties()
    )
    burner = (
        combustion
        if combustion is not None
        else create_default_combustion_backend()
    )
    if not _has_property_interface(air):
        return _empty_result(inputs, "INVALID_INPUT")
    if not callable(getattr(burner, "solve_equilibrium", None)):
        return _empty_result(inputs, "INVALID_COMBUSTION_BACKEND")
    gas = _combustion_properties(burner)
    if gas is None:
        return _empty_result(inputs, "INVALID_COMBUSTION_BACKEND")

    ambient: AmbientState | None = None
    flight_velocity = 0.0
    stations: dict[str, FlowStation] = {}
    combustion_result: CombustionResult | None = None
    high_spool: SpoolBalance | None = None
    low_spool: SpoolBalance | None = None
    core_nozzle: NozzleResult | None = None
    bypass_nozzle: NozzleResult | None = None
    thrust: ThrustBreakdown | None = None
    metrics: TurbofanMetrics | None = None

    def invalid(issue: str) -> TurbofanResult:
        return _result(
            inputs,
            ambient=ambient,
            flight_velocity_m_s=flight_velocity,
            stations=stations,
            combustion=combustion_result,
            high_spool=high_spool,
            low_spool=low_spool,
            core_nozzle=core_nozzle,
            bypass_nozzle=bypass_nozzle,
            thrust=thrust,
            metrics=None,
            issues=(issue,),
        )

    try:
        ambient = resolve_ambient(inputs)
        station_0 = air.state_tp(
            "0",
            temperature_k=ambient.temperature_k,
            pressure_pa=ambient.pressure_pa,
            kind="static",
        )
        stations["0"] = station_0

        flight_velocity, station_2 = solve_inlet(
            station_0,
            mach_number=inputs.flight_mach,
            pressure_recovery=inputs.inlet_pressure_recovery,
            properties=air,
            outlet_label="2",
        )
        stations["2"] = station_2

        if inputs.fan_pressure_ratio == 1.0:
            station_13 = replace(station_2, label="13")
        else:
            station_13 = compress_flow(
                station_2,
                outlet_pressure_pa=(
                    station_2.pressure_pa * inputs.fan_pressure_ratio
                ),
                isentropic_efficiency=inputs.fan_efficiency,
                properties=air,
                outlet_label="13",
            )
        stations["13"] = station_13

        station_25 = replace(station_13, label="25")
        stations["25"] = station_25
        station_3 = compress_flow(
            station_25,
            outlet_pressure_pa=(
                station_2.pressure_pa * inputs.overall_pressure_ratio
            ),
            isentropic_efficiency=inputs.hpc_efficiency,
            properties=air,
            outlet_label="3",
        )
        stations["3"] = station_3

        combustion_result = burner.solve_equilibrium(
            station_3,
            outlet_pressure_pa=(
                station_3.pressure_pa * inputs.combustor_pressure_recovery
            ),
            target_temperature_k=inputs.turbine_inlet_temperature_k,
            fuel_temperature_k=inputs.fuel_temperature_k,
            combustion_efficiency=inputs.combustion_efficiency,
            fuel_lhv_j_per_kg=inputs.fuel_lhv_j_per_kg,
        )
        if combustion_result.issues:
            return invalid(combustion_result.issues[0])
        if combustion_result.outlet is None:
            return invalid("COMBUSTION_NO_OUTLET")
        if (
            not isfinite(combustion_result.fuel_air_ratio)
            or combustion_result.fuel_air_ratio < 0.0
            or not isfinite(
                combustion_result.fuel_lower_heating_value_j_per_kg
            )
            or combustion_result.fuel_lower_heating_value_j_per_kg <= 0.0
        ):
            return invalid("COMBUSTION_EQUILIBRIUM_FAILED")
        for residual, limit, issue in (
            (
                combustion_result.normalized_mass_residual,
                _MASS_BALANCE_RESIDUAL_LIMIT,
                "MASS_BALANCE_RESIDUAL",
            ),
            (
                combustion_result.normalized_element_residual,
                _ELEMENT_BALANCE_RESIDUAL_LIMIT,
                "ELEMENT_BALANCE_RESIDUAL",
            ),
            (
                combustion_result.normalized_energy_residual,
                _ENERGY_BALANCE_RESIDUAL_LIMIT,
                "ENERGY_BALANCE_RESIDUAL",
            ),
        ):
            if not isfinite(residual) or abs(residual) >= limit:
                return invalid(issue)

        station_4 = replace(combustion_result.outlet, label="4")
        stations["4"] = station_4
        gas_to_core_mass_ratio = 1.0 + combustion_result.fuel_air_ratio

        hpc_work = station_3.enthalpy_j_per_kg - station_25.enthalpy_j_per_kg
        station_45, high_spool = expand_turbine_for_load(
            station_4,
            shaft_name="high",
            required_shaft_work_j_per_kg_core_air=hpc_work,
            gas_to_core_mass_ratio=gas_to_core_mass_ratio,
            isentropic_efficiency=inputs.hpt_efficiency,
            mechanical_efficiency=inputs.high_spool_mechanical_efficiency,
            properties=gas,
            outlet_label="45",
        )
        stations["45"] = station_45
        if (
            not isfinite(high_spool.relative_residual)
            or abs(high_spool.relative_residual) >= _SPOOL_POWER_RESIDUAL_LIMIT
        ):
            return invalid("SPOOL_POWER_RESIDUAL")

        fan_work = (1.0 + inputs.bypass_ratio) * (
            station_13.enthalpy_j_per_kg - station_2.enthalpy_j_per_kg
        )
        station_5, low_spool = expand_turbine_for_load(
            station_45,
            shaft_name="low",
            required_shaft_work_j_per_kg_core_air=fan_work,
            gas_to_core_mass_ratio=gas_to_core_mass_ratio,
            isentropic_efficiency=inputs.lpt_efficiency,
            mechanical_efficiency=inputs.low_spool_mechanical_efficiency,
            properties=gas,
            outlet_label="5",
        )
        stations["5"] = station_5
        if (
            not isfinite(low_spool.relative_residual)
            or abs(low_spool.relative_residual) >= _SPOOL_POWER_RESIDUAL_LIMIT
        ):
            return invalid("SPOOL_POWER_RESIDUAL")

        station_7 = apply_adiabatic_pressure_recovery(
            station_5,
            pressure_recovery=inputs.core_duct_pressure_recovery,
            properties=gas,
            outlet_label="7",
        )
        stations["7"] = station_7
        station_17 = apply_adiabatic_pressure_recovery(
            station_13,
            pressure_recovery=inputs.bypass_duct_pressure_recovery,
            properties=air,
            outlet_label="17",
        )
        stations["17"] = station_17

        core_mass_flow = (
            gas_to_core_mass_ratio * inputs.core_air_mass_flow_kg_s
        )
        bypass_mass_flow = inputs.bypass_ratio * inputs.core_air_mass_flow_kg_s
        core_nozzle = solve_converging_nozzle(
            station_7,
            ambient_pressure_pa=ambient.pressure_pa,
            mass_flow_kg_s=core_mass_flow,
            isentropic_efficiency=inputs.core_nozzle_efficiency,
            properties=gas,
            nozzle_name="core",
            outlet_label="8",
        )
        if core_nozzle.exit is None:
            return invalid("NOZZLE_INVALID_EXIT_STATE")
        stations["8"] = replace(core_nozzle.exit, label="8")

        bypass_nozzle = solve_converging_nozzle(
            station_17,
            ambient_pressure_pa=ambient.pressure_pa,
            mass_flow_kg_s=bypass_mass_flow,
            isentropic_efficiency=inputs.bypass_nozzle_efficiency,
            properties=air,
            nozzle_name="bypass",
            outlet_label="18",
        )
        if bypass_nozzle.exit is None:
            stations["18"] = replace(station_17, label="18")
        else:
            stations["18"] = replace(bypass_nozzle.exit, label="18")

        inlet_mass_flow = (
            1.0 + inputs.bypass_ratio
        ) * inputs.core_air_mass_flow_kg_s
        thrust = compute_thrust_breakdown(
            core_nozzle,
            bypass_nozzle,
            inlet_air_mass_flow_kg_s=inlet_mass_flow,
            flight_velocity_m_s=flight_velocity,
        )
        metrics = compute_turbofan_metrics(
            fuel_air_ratio=combustion_result.fuel_air_ratio,
            core_air_mass_flow_kg_s=inputs.core_air_mass_flow_kg_s,
            inlet_air_mass_flow_kg_s=inlet_mass_flow,
            flight_velocity_m_s=flight_velocity,
            fuel_lower_heating_value_j_per_kg=(
                combustion_result.fuel_lower_heating_value_j_per_kg
            ),
            core_nozzle=core_nozzle,
            bypass_nozzle=bypass_nozzle,
            thrust=thrust,
            high_spool=high_spool,
            low_spool=low_spool,
            actual_overall_pressure_ratio=(
                station_3.pressure_pa / station_2.pressure_pa
            ),
        )
    except (TurbomachineryError, PropulsionError) as exc:
        return invalid(exc.code)
    except ValueError:
        return invalid("INVALID_INPUT")

    return _result(
        inputs,
        ambient=ambient,
        flight_velocity_m_s=flight_velocity,
        stations=stations,
        combustion=combustion_result,
        high_spool=high_spool,
        low_spool=low_spool,
        core_nozzle=core_nozzle,
        bypass_nozzle=bypass_nozzle,
        thrust=thrust,
        metrics=metrics,
    )
