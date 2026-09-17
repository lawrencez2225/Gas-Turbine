"""AET lecture 6: two-spool, separate-exhaust turbofan design points.

Both streams use the same calorically perfect air. Fuel supplies heat, but
its mass addition is neglected. No bleed, cooling, booster, gearbox, mixing,
or component maps are modelled. All dimensional inputs and results use SI.
"""

from dataclasses import dataclass
from math import isfinite

from .aet import (
    NozzleMode,
    NozzleResult,
    PerfectAir,
    _positive,
    solve_nozzle,
    total_from_static,
)
from .models import StatePoint


@dataclass(frozen=True)
class TurbofanInputs:
    """Design inputs; OPR includes the core fan, BPR is bypass/core flow.

    ``fan_pressure_ratio`` applies to the outer (bypass) fan. The inner fan
    uses ``core_fan_pressure_ratio``. Both fans have the same efficiency.
    Each turbine's mechanical efficiency is ``mechanical_efficiency``.
    """

    ambient_temperature_k: float = 228.0
    ambient_pressure_pa: float = 30000.0
    flight_mach: float = 0.8
    core_mass_flow_kg_s: float = 20.0
    bypass_ratio: float = 6.0
    overall_pressure_ratio: float = 30.0
    fan_pressure_ratio: float = 1.5
    core_fan_pressure_ratio: float = 1.5
    turbine_inlet_temperature_k: float = 1450.0
    fan_efficiency: float = 0.90
    compressor_efficiency: float = 0.85
    hp_turbine_efficiency: float = 0.90
    lp_turbine_efficiency: float = 0.90
    mechanical_efficiency: float = 0.99
    intake_pressure_recovery: float = 0.99
    combustor_pressure_recovery: float = 0.97
    core_duct_pressure_recovery: float = 0.98
    bypass_duct_pressure_recovery: float = 0.98
    combustion_efficiency: float = 0.99
    fuel_lhv_j_kg: float = 43e6
    nozzle_mode: NozzleMode = "fully_expanded"


@dataclass(frozen=True)
class TurbofanResult:
    """Total station states, static nozzle exits, powers, and net thrust.

    Efficiencies are fractions. TSFC is kg/(N s), not kg/(kN h). A missing
    bypass nozzle means zero bypass flow; missing efficiencies mean their
    stated definition is inapplicable, not that a calculation was replaced.
    """

    inputs: TurbofanInputs
    stations: tuple[StatePoint, ...]
    core_nozzle: NozzleResult
    bypass_nozzle: NozzleResult | None
    flight_velocity_m_s: float
    bypass_mass_flow_kg_s: float
    total_mass_flow_kg_s: float
    fuel_air_ratio: float
    fuel_mass_flow_kg_s: float
    compressor_power_w: float
    fan_power_w: float
    hp_turbine_power_w: float
    lp_turbine_power_w: float
    hp_shaft_residual_w: float
    lp_shaft_residual_w: float
    core_net_thrust_n: float
    bypass_net_thrust_n: float
    momentum_thrust_n: float
    pressure_thrust_n: float
    gross_thrust_n: float
    ram_drag_n: float
    net_thrust_n: float
    tsfc_kg_n_s: float | None
    jet_power_w: float
    propulsive_efficiency: float | None
    thermal_efficiency: float | None
    overall_efficiency: float | None


def _turbine_exit(
    inlet_temperature_k: float,
    inlet_pressure_pa: float,
    extracted_power_w: float,
    mass_flow_kg_s: float,
    isentropic_efficiency: float,
    gas: PerfectAir,
    label: str,
) -> tuple[float, float]:
    """Infer total exit T/P from demanded gas power and turbine efficiency."""
    temperature_drop_k = extracted_power_w / (mass_flow_kg_s * gas.cp)
    exit_temperature_k = inlet_temperature_k - temperature_drop_k
    isentropic_exit_temperature_k = (
        inlet_temperature_k - temperature_drop_k / isentropic_efficiency
    )
    if isentropic_exit_temperature_k <= 0:
        raise ValueError(f"{label}所需等熵焓降过大，无法满足轴功需求。")
    exit_pressure_pa = inlet_pressure_pa * (
        isentropic_exit_temperature_k / inlet_temperature_k
    ) ** (gas.gamma / (gas.gamma - 1))
    return exit_temperature_k, exit_pressure_pa


def solve_turbofan(
    inputs: TurbofanInputs, gas: PerfectAir = PerfectAir()
) -> TurbofanResult:
    """Solve a specified BPR design point, without matching the jet speeds.

    OPR=P03/P02 includes the inner fan. HPT drives only the HP compressor;
    LPT drives both fan streams. Nozzle areas are sized anew at each point.
    The lecture's kinetic-energy efficiency split is used only when BOTH
    active nozzles have exit static pressure equal to ambient pressure.
    Infeasible component states raise ValueError rather than using a fallback.
    """
    _positive(
        ambient_temperature_k=inputs.ambient_temperature_k,
        ambient_pressure_pa=inputs.ambient_pressure_pa,
        core_mass_flow_kg_s=inputs.core_mass_flow_kg_s,
        turbine_inlet_temperature_k=inputs.turbine_inlet_temperature_k,
        fuel_lhv_j_kg=inputs.fuel_lhv_j_kg,
    )
    if not isfinite(inputs.bypass_ratio) or not 0 <= inputs.bypass_ratio <= 20:
        raise ValueError("本教学模型的涵道比范围为 0–20。")
    if (
        not isfinite(inputs.overall_pressure_ratio)
        or not 2 <= inputs.overall_pressure_ratio <= 60
    ):
        raise ValueError("总压比必须在 2–60 范围内。")
    for name in ("fan_pressure_ratio", "core_fan_pressure_ratio"):
        value = getattr(inputs, name)
        if not isfinite(value) or value < 1:
            raise ValueError("内、外涵风扇压比必须不小于 1。")
    if inputs.core_fan_pressure_ratio > inputs.overall_pressure_ratio:
        raise ValueError(
            "内涵风扇压比不能大于总压比：高压压气机压比必须不小于 1。"
        )
    for name in (
        "fan_efficiency",
        "compressor_efficiency",
        "hp_turbine_efficiency",
        "lp_turbine_efficiency",
        "mechanical_efficiency",
        "intake_pressure_recovery",
        "combustor_pressure_recovery",
        "core_duct_pressure_recovery",
        "bypass_duct_pressure_recovery",
        "combustion_efficiency",
    ):
        value = getattr(inputs, name)
        if not isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be in (0, 1]")
    if inputs.nozzle_mode not in ("fully_expanded", "convergent"):
        raise ValueError("Unknown nozzle mode")

    cp_j_per_kg_k = gas.cp
    isentropic_exponent = (gas.gamma - 1) / gas.gamma
    core_mass_flow_kg_s = inputs.core_mass_flow_kg_s
    bypass_mass_flow_kg_s = core_mass_flow_kg_s * inputs.bypass_ratio
    total_mass_flow_kg_s = core_mass_flow_kg_s + bypass_mass_flow_kg_s

    # Station notation follows the lecture; the leading 0 denotes total
    # properties. The inlet loses total pressure but not total enthalpy.
    t02_k, p00_pa, flight_velocity_m_s = total_from_static(
        inputs.ambient_temperature_k,
        inputs.ambient_pressure_pa,
        inputs.flight_mach,
        gas,
    )
    p02_pa = p00_pa * inputs.intake_pressure_recovery
    t021_k = t02_k * (
        1
        + (inputs.core_fan_pressure_ratio**isentropic_exponent - 1)
        / inputs.fan_efficiency
    )
    t013_k = t02_k * (
        1
        + (inputs.fan_pressure_ratio**isentropic_exponent - 1)
        / inputs.fan_efficiency
    )
    p021_pa = p02_pa * inputs.core_fan_pressure_ratio
    p013_pa = p02_pa * inputs.fan_pressure_ratio
    hp_compressor_pressure_ratio = (
        inputs.overall_pressure_ratio / inputs.core_fan_pressure_ratio
    )
    t03_k = t021_k * (
        1
        + (hp_compressor_pressure_ratio**isentropic_exponent - 1)
        / inputs.compressor_efficiency
    )
    p03_pa = p02_pa * inputs.overall_pressure_ratio
    t04_k = inputs.turbine_inlet_temperature_k
    p04_pa = p03_pa * inputs.combustor_pressure_recovery
    if t04_k <= t03_k:
        raise ValueError("T04 不高于高压压气机出口 T03：没有正加热量。")
    fuel_air_ratio = (
        cp_j_per_kg_k
        * (t04_k - t03_k)
        / (inputs.combustion_efficiency * inputs.fuel_lhv_j_kg)
    )
    fuel_mass_flow_kg_s = core_mass_flow_kg_s * fuel_air_ratio

    compressor_power_w = core_mass_flow_kg_s * cp_j_per_kg_k * (t03_k - t021_k)
    fan_power_w = cp_j_per_kg_k * (
        core_mass_flow_kg_s * (t021_k - t02_k)
        + bypass_mass_flow_kg_s * (t013_k - t02_k)
    )
    # Mechanical losses leave the gas energy balance: each turbine must
    # extract more gas power than its driven compressor/fan receives.
    hp_turbine_power_w = compressor_power_w / inputs.mechanical_efficiency
    lp_turbine_power_w = fan_power_w / inputs.mechanical_efficiency
    t045_k, p045_pa = _turbine_exit(
        t04_k,
        p04_pa,
        hp_turbine_power_w,
        core_mass_flow_kg_s,
        inputs.hp_turbine_efficiency,
        gas,
        "高压涡轮",
    )
    t05_k, p05_pa = _turbine_exit(
        t045_k,
        p045_pa,
        lp_turbine_power_w,
        core_mass_flow_kg_s,
        inputs.lp_turbine_efficiency,
        gas,
        "低压涡轮",
    )
    p07_pa = p05_pa * inputs.core_duct_pressure_recovery
    p018_pa = p013_pa * inputs.bypass_duct_pressure_recovery
    try:
        core_nozzle = solve_nozzle(
            t05_k,
            p07_pa,
            inputs.ambient_pressure_pa,
            core_mass_flow_kg_s,
            inputs.nozzle_mode,
            gas,
        )
    except ValueError as exc:
        raise ValueError(
            f"核心喷管：{exc} 可降低涵道比或风扇压比，或提高 T04。"
        ) from exc

    bypass_nozzle = None
    if bypass_mass_flow_kg_s > 0:
        try:
            bypass_nozzle = solve_nozzle(
                t013_k,
                p018_pa,
                inputs.ambient_pressure_pa,
                bypass_mass_flow_kg_s,
                inputs.nozzle_mode,
                gas,
            )
        except ValueError as exc:
            raise ValueError(f"外涵喷管：{exc}") from exc

    core_momentum_thrust_n = core_mass_flow_kg_s * (
        core_nozzle.velocity_m_s - flight_velocity_m_s
    )
    core_net_thrust_n = core_momentum_thrust_n + core_nozzle.pressure_thrust_n
    jet_power_w = (
        core_mass_flow_kg_s
        * (core_nozzle.velocity_m_s**2 - flight_velocity_m_s**2)
        / 2
    )
    pressure_thrust_n = core_nozzle.pressure_thrust_n
    # Zero bypass flow physically contributes zero thrust and kinetic power;
    # nozzle failures above never enter this no-bypass branch.
    bypass_momentum_thrust_n = 0.0
    bypass_net_thrust_n = 0.0
    if bypass_nozzle is not None:
        bypass_momentum_thrust_n = bypass_mass_flow_kg_s * (
            bypass_nozzle.velocity_m_s - flight_velocity_m_s
        )
        bypass_net_thrust_n = (
            bypass_momentum_thrust_n + bypass_nozzle.pressure_thrust_n
        )
        pressure_thrust_n += bypass_nozzle.pressure_thrust_n
        jet_power_w += (
            bypass_mass_flow_kg_s
            * (bypass_nozzle.velocity_m_s**2 - flight_velocity_m_s**2)
            / 2
        )

    ram_drag_n = total_mass_flow_kg_s * flight_velocity_m_s
    momentum_thrust_n = core_momentum_thrust_n + bypass_momentum_thrust_n
    net_thrust_n = core_net_thrust_n + bypass_net_thrust_n
    fuel_power_w = fuel_mass_flow_kg_s * inputs.fuel_lhv_j_kg
    matched_nozzles = all(
        abs(nozzle.pressure_pa - inputs.ambient_pressure_pa)
        <= 1e-8 * inputs.ambient_pressure_pa
        for nozzle in (core_nozzle, bypass_nozzle)
        if nozzle is not None
    )
    propulsive_efficiency = None
    thermal_efficiency = None
    if matched_nozzles and net_thrust_n > 0 and jet_power_w > 0:
        propulsive_efficiency = (
            net_thrust_n * flight_velocity_m_s / jet_power_w
        )
        thermal_efficiency = jet_power_w / fuel_power_w

    stations = tuple(
        gas.state_tp(label, temperature_k=temperature, pressure_pa=pressure)
        for label, temperature, pressure in (
            ("02", t02_k, p02_pa),
            ("021", t021_k, p021_pa),
            ("03", t03_k, p03_pa),
            ("04", t04_k, p04_pa),
            ("045", t045_k, p045_pa),
            ("05", t05_k, p05_pa),
            ("07", t05_k, p07_pa),
            ("013", t013_k, p013_pa),
            ("018", t013_k, p018_pa),
        )
    )
    return TurbofanResult(
        inputs=inputs,
        stations=stations,
        core_nozzle=core_nozzle,
        bypass_nozzle=bypass_nozzle,
        flight_velocity_m_s=flight_velocity_m_s,
        bypass_mass_flow_kg_s=bypass_mass_flow_kg_s,
        total_mass_flow_kg_s=total_mass_flow_kg_s,
        fuel_air_ratio=fuel_air_ratio,
        fuel_mass_flow_kg_s=fuel_mass_flow_kg_s,
        compressor_power_w=compressor_power_w,
        fan_power_w=fan_power_w,
        hp_turbine_power_w=hp_turbine_power_w,
        lp_turbine_power_w=lp_turbine_power_w,
        hp_shaft_residual_w=(
            inputs.mechanical_efficiency
            * core_mass_flow_kg_s
            * cp_j_per_kg_k
            * (t04_k - t045_k)
            - compressor_power_w
        ),
        lp_shaft_residual_w=(
            inputs.mechanical_efficiency
            * core_mass_flow_kg_s
            * cp_j_per_kg_k
            * (t045_k - t05_k)
            - fan_power_w
        ),
        core_net_thrust_n=core_net_thrust_n,
        bypass_net_thrust_n=bypass_net_thrust_n,
        momentum_thrust_n=momentum_thrust_n,
        pressure_thrust_n=pressure_thrust_n,
        gross_thrust_n=momentum_thrust_n + ram_drag_n + pressure_thrust_n,
        ram_drag_n=ram_drag_n,
        net_thrust_n=net_thrust_n,
        tsfc_kg_n_s=(
            fuel_mass_flow_kg_s / net_thrust_n if net_thrust_n > 0 else None
        ),
        jet_power_w=jet_power_w,
        propulsive_efficiency=propulsive_efficiency,
        thermal_efficiency=thermal_efficiency,
        overall_efficiency=(
            net_thrust_n * flight_velocity_m_s / fuel_power_w
            if net_thrust_n > 0
            else None
        ),
    )
