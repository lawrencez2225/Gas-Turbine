"""AET models: calorically perfect air, 1-D nozzle and design-point turbojet.

Reference: AET-Notes_2025-2026, lectures 2, 3 and 4. SI throughout.
These are deliberately transparent teaching models, not component-map solvers.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log, sqrt
from typing import Literal

from .models import StatePoint


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class PerfectAir:
    """Constant gamma/R; consistent cp, h=cp*T and relative entropy."""

    gamma: float = 1.4
    gas_constant: float = 287.0

    def __post_init__(self) -> None:
        _positive(gas_constant=self.gas_constant)
        if not isfinite(self.gamma) or not 1 < self.gamma <= 2:
            raise ValueError("gamma must be in (1, 2]")

    @property
    def cp(self) -> float:
        return self.gamma * self.gas_constant / (self.gamma - 1)

    def state_tp(
        self, label: str, *, temperature_k: float, pressure_pa: float
    ) -> StatePoint:
        _positive(temperature_k=temperature_k, pressure_pa=pressure_pa)
        entropy = self.cp * log(
            temperature_k / 288.15
        ) - self.gas_constant * log(pressure_pa / 101325)
        return StatePoint(
            label,
            temperature_k,
            pressure_pa,
            self.cp * temperature_k,
            entropy,
            self.cp,
            self.cp - self.gas_constant,
        )

    def state_ps(
        self, label: str, *, pressure_pa: float, entropy_j_per_kg_k: float
    ) -> StatePoint:
        _positive(pressure_pa=pressure_pa)
        temperature = 288.15 * exp(
            (
                entropy_j_per_kg_k
                + self.gas_constant * log(pressure_pa / 101325)
            )
            / self.cp
        )
        return self.state_tp(
            label, temperature_k=temperature, pressure_pa=pressure_pa
        )

    def state_ph(
        self, label: str, *, pressure_pa: float, enthalpy_j_per_kg: float
    ) -> StatePoint:
        return self.state_tp(
            label,
            temperature_k=enthalpy_j_per_kg / self.cp,
            pressure_pa=pressure_pa,
        )


def total_from_static(
    temperature: float,
    pressure: float,
    mach: float,
    gas: PerfectAir = PerfectAir(),
) -> tuple[float, float, float]:
    """Return T0, P0 and speed in the engine frame (AET lecture 3)."""
    _positive(temperature=temperature, pressure=pressure)
    if not isfinite(mach) or mach < 0:
        raise ValueError("Mach number must be finite and nonnegative")
    factor = 1 + (gas.gamma - 1) * mach**2 / 2
    return (
        temperature * factor,
        pressure * factor ** (gas.gamma / (gas.gamma - 1)),
        mach * sqrt(gas.gamma * gas.gas_constant * temperature),
    )


def nondimensional_flow(mach: float, gas: PerfectAir = PerfectAir()) -> float:
    """m_dot*sqrt(cp*T0)/(A*P0), peak 1.281 at M=1 for gamma=1.4."""
    if not isfinite(mach) or mach < 0:
        raise ValueError("Mach number must be finite and nonnegative")
    g = gas.gamma
    return (
        mach
        * g
        / sqrt(g - 1)
        * (1 + (g - 1) * mach**2 / 2) ** (-(g + 1) / (2 * (g - 1)))
    )


NozzleMode = Literal["convergent", "fully_expanded"]


@dataclass(frozen=True)
class NozzleResult:
    mode: NozzleMode
    choked: bool
    temperature_k: float
    pressure_pa: float
    velocity_m_s: float
    mach: float
    mass_flux_kg_s_m2: float
    area_m2: float
    critical_pressure_pa: float
    pressure_thrust_n: float


def solve_nozzle(
    total_temperature: float,
    total_pressure: float,
    ambient_pressure: float,
    mass_flow: float,
    mode: NozzleMode = "convergent",
    gas: PerfectAir = PerfectAir(),
) -> NozzleResult:
    """Size an isentropic nozzle for a specified design mass flow.

    fully_expanded selects the ideal matched-area design (possibly C-D), not a
    fixed-geometry off-design nozzle. A convergent nozzle never exceeds M=1.
    """
    _positive(
        total_temperature=total_temperature,
        total_pressure=total_pressure,
        ambient_pressure=ambient_pressure,
        mass_flow=mass_flow,
    )
    if mode not in ("convergent", "fully_expanded"):
        raise ValueError("Unknown nozzle mode")
    if total_pressure <= ambient_pressure:
        raise ValueError("喷管总压不高于环境压力，不能按本模型产生正向排气。")
    g = gas.gamma
    critical = total_pressure * (2 / (g + 1)) ** (g / (g - 1))
    choked = ambient_pressure <= critical * (1 + 1e-12)
    exit_pressure = (
        max(ambient_pressure, critical)
        if mode == "convergent"
        else ambient_pressure
    )
    exit_temperature = total_temperature * (
        exit_pressure / total_pressure
    ) ** ((g - 1) / g)
    velocity = sqrt(2 * gas.cp * (total_temperature - exit_temperature))
    mach = velocity / sqrt(g * gas.gas_constant * exit_temperature)
    flux = exit_pressure / (gas.gas_constant * exit_temperature) * velocity
    area = mass_flow / flux
    return NozzleResult(
        mode,
        choked,
        exit_temperature,
        exit_pressure,
        velocity,
        mach,
        flux,
        area,
        critical,
        (exit_pressure - ambient_pressure) * area,
    )


@dataclass(frozen=True)
class TurbojetInputs:
    ambient_temperature_k: float = 288.15
    ambient_pressure_pa: float = 101325.0
    flight_mach: float = 0.8
    air_mass_flow_kg_s: float = 20.0
    pressure_ratio: float = 12.0
    turbine_inlet_temperature_k: float = 1450.0
    compressor_efficiency: float = 0.85
    turbine_efficiency: float = 0.90
    intake_pressure_recovery: float = 0.99
    combustor_pressure_recovery: float = 0.97
    duct_pressure_recovery: float = 0.98
    mechanical_efficiency: float = 0.99
    combustion_efficiency: float = 0.99
    fuel_lhv_j_kg: float = 43e6
    include_fuel_mass: bool = False
    nozzle_mode: NozzleMode = "fully_expanded"


@dataclass(frozen=True)
class TurbojetResult:
    inputs: TurbojetInputs
    stations: tuple[StatePoint, ...]
    nozzle: NozzleResult
    flight_velocity_m_s: float
    fuel_air_ratio: float
    fuel_mass_flow_kg_s: float
    exhaust_mass_flow_kg_s: float
    compressor_power_w: float
    turbine_power_w: float
    shaft_residual_w: float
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


def solve_turbojet(
    inputs: TurbojetInputs, gas: PerfectAir = PerfectAir()
) -> TurbojetResult:
    """Single spool with turbine expansion determined by shaft balance.

    No external shaft load. Fuel mass can be neglected (lecture approximation)
    or included with the same cp and zero fuel sensible enthalpy at reference.
    Efficiencies based solely on jet KE are withheld for underexpanded nozzles.
    """
    i = inputs
    _positive(
        ambient_temperature=i.ambient_temperature_k,
        ambient_pressure=i.ambient_pressure_pa,
        air_mass_flow=i.air_mass_flow_kg_s,
        turbine_inlet_temperature=i.turbine_inlet_temperature_k,
        fuel_lhv=i.fuel_lhv_j_kg,
    )
    if not isfinite(i.pressure_ratio) or not 2 <= i.pressure_ratio <= 60:
        raise ValueError("压比必须在 2–60 范围内。")
    for name in (
        "compressor_efficiency",
        "turbine_efficiency",
        "intake_pressure_recovery",
        "combustor_pressure_recovery",
        "duct_pressure_recovery",
        "mechanical_efficiency",
        "combustion_efficiency",
    ):
        value = getattr(i, name)
        if not isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be in (0, 1]")
    t02, p00, v0 = total_from_static(
        i.ambient_temperature_k, i.ambient_pressure_pa, i.flight_mach, gas
    )
    p02 = p00 * i.intake_pressure_recovery
    exponent = (gas.gamma - 1) / gas.gamma
    t03 = t02 * (
        1 + (i.pressure_ratio**exponent - 1) / i.compressor_efficiency
    )
    p03 = p02 * i.pressure_ratio
    t04 = i.turbine_inlet_temperature_k
    if t04 <= t03:
        raise ValueError(
            "T04 不高于压气机出口 T03：没有正加热量，请降低压比或提高 T04。"
        )
    p04 = p03 * i.combustor_pressure_recovery
    denominator = i.combustion_efficiency * i.fuel_lhv_j_kg - (
        gas.cp * t04 if i.include_fuel_mass else 0
    )
    if denominator <= 0:
        raise ValueError("给定燃料热值不足以达到目标 T04。")
    f = gas.cp * (t04 - t03) / denominator
    ma = i.air_mass_flow_kg_s
    me = ma * (1 + f) if i.include_fuel_mass else ma
    compressor_power = ma * gas.cp * (t03 - t02)
    turbine_power = compressor_power / i.mechanical_efficiency
    t05 = t04 - turbine_power / (me * gas.cp)
    t05s = t04 - (t04 - t05) / i.turbine_efficiency
    if t05s <= 0:
        raise ValueError("涡轮所需等熵焓降过大，无法满足压气机轴功需求。")
    p05 = p04 * (t05s / t04) ** (1 / exponent)
    p07 = p05 * i.duct_pressure_recovery
    nozzle = solve_nozzle(
        t05, p07, i.ambient_pressure_pa, me, i.nozzle_mode, gas
    )
    states = tuple(
        gas.state_tp(label, temperature_k=t, pressure_pa=p)
        for label, t, p in (
            ("02", t02, p02),
            ("03", t03, p03),
            ("04", t04, p04),
            ("05", t05, p05),
            ("07", t05, p07),
        )
    )
    ram_drag = ma * v0
    momentum = me * nozzle.velocity_m_s - ram_drag
    gross = me * nozzle.velocity_m_s + nozzle.pressure_thrust_n
    net = gross - ram_drag
    fuel_flow = ma * f
    fuel_power = fuel_flow * i.fuel_lhv_j_kg
    jet_power = (me * nozzle.velocity_m_s**2 - ma * v0**2) / 2
    matched = (
        abs(nozzle.pressure_pa - i.ambient_pressure_pa)
        <= 1e-8 * i.ambient_pressure_pa
    )
    eta_p = (
        net * v0 / jet_power if matched and jet_power > 0 and net > 0 else None
    )
    eta_th = (
        jet_power / fuel_power
        if matched and jet_power > 0 and net > 0
        else None
    )
    # The lecture's KE-flux split neglects the carried-fuel kinetic-energy
    # accounting. Finite fuel mass and a small jet/flight speed difference mean
    # that approximation can give eta_p > 1. Do not clip or report it as a true
    # energy efficiency; retain thrust and the directly defined overall ratio.
    if eta_p is not None and (not 0 <= eta_p <= 1 or not 0 <= eta_th <= 1):
        eta_p = eta_th = None
    eta_o = net * v0 / fuel_power if net > 0 else None
    return TurbojetResult(
        i,
        states,
        nozzle,
        v0,
        f,
        fuel_flow,
        me,
        compressor_power,
        turbine_power,
        i.mechanical_efficiency * turbine_power - compressor_power,
        momentum,
        nozzle.pressure_thrust_n,
        gross,
        ram_drag,
        net,
        fuel_flow / net if net > 0 else None,
        jet_power,
        eta_p,
        eta_th,
        eta_o,
    )
