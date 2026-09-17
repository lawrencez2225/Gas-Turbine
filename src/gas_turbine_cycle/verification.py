"""Independent constant-property calculations (not engine validation).

The reference path uses closed-form equations and never calls the engine's
component solvers. A calorically perfect gas and heat-addition backend make the
production solver obey the same explicitly simplified assumptions.
"""

from dataclasses import dataclass, replace
from math import exp, log, sqrt

import pandas as pd

from .turbofan import solve_turbofan
from .turbofan_models import CombustionResult, FlowStation, TurbofanInputs

SOURCES = {
    "Isentropic flow": (
        "https://www.grc.nasa.gov/www/k-12/airplane/isentrop.html"
    ),
    "Thrust and nozzle equations": (
        "https://www.grc.nasa.gov/WWW/K-12/BGP/thsum.html"
    ),
    "General thrust equation": (
        "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/thrust-force/"
    ),
}
RELATIVE_TOLERANCE = 1e-7


@dataclass(frozen=True)
class PerfectGas:
    cp: float = 1004.5
    gamma: float = 1.4

    @property
    def r(self):
        return self.cp * (1 - 1 / self.gamma)

    def state_tp(
        self,
        label,
        *,
        temperature_k,
        pressure_pa,
        mass_fractions=(),
        kind="total",
    ):
        t, p = temperature_k, pressure_pa
        return FlowStation(
            label,
            kind,
            t,
            p,
            self.cp * t,
            self.cp * log(t / 288.15) - self.r * log(p / 101325),
            p / (self.r * t),
            sqrt(self.gamma * self.r * t),
            self.cp,
            self.cp / self.gamma,
            tuple(mass_fractions),
        )

    def state_hp(self, label, *, enthalpy_j_per_kg, pressure_pa, **kwargs):
        return self.state_tp(
            label,
            temperature_k=enthalpy_j_per_kg / self.cp,
            pressure_pa=pressure_pa,
            **kwargs,
        )

    def state_sp(self, label, *, entropy_j_per_kg_k, pressure_pa, **kwargs):
        t = 288.15 * exp(
            (entropy_j_per_kg_k + self.r * log(pressure_pa / 101325)) / self.cp
        )
        return self.state_tp(
            label, temperature_k=t, pressure_pa=pressure_pa, **kwargs
        )


@dataclass(frozen=True)
class CaloricBurner:
    gas: PerfectGas = PerfectGas(1150.0, 1.33)

    def solve_equilibrium(
        self,
        inlet,
        *,
        outlet_pressure_pa,
        target_temperature_k,
        fuel_temperature_k,
        combustion_efficiency,
        fuel_lhv_j_per_kg,
    ):
        # This reference model omits chemistry and fuel sensible enthalpy.
        outlet = self.gas.state_tp(
            "4",
            temperature_k=target_temperature_k,
            pressure_pa=outlet_pressure_pa,
        )
        f = (outlet.enthalpy_j_per_kg - inlet.enthalpy_j_per_kg) / (
            combustion_efficiency * fuel_lhv_j_per_kg
            - outlet.enthalpy_j_per_kg
        )
        return CombustionResult(
            outlet,
            f,
            f / 0.068,
            fuel_lhv_j_per_kg,
            (1 - combustion_efficiency) * f * fuel_lhv_j_per_kg,
            0.0,
            0.0,
            0.0,
            (),
            (),
            "analytic-only",
            False,
        )


def benchmark_cases():
    base = TurbofanInputs(
        ambient_mode="manual",
        core_nozzle_efficiency=1.0,
        bypass_nozzle_efficiency=1.0,
    )
    return {
        "sea_level_static": base,
        "cruise_M0.8": replace(
            base,
            flight_mach=0.8,
            manual_ambient_temperature_k=216.65,
            manual_ambient_pressure_pa=22632.0,
        ),
        "low_fan_pressure": replace(
            base, fan_pressure_ratio=1.1, bypass_ratio=2.0, flight_mach=0.3
        ),
    }


def analytic_reference(i: TurbofanInputs) -> dict[str, float]:
    """Closed-form, two-spool cycle; cp_air=1004.5, cp_gas=1150 J/(kg K)."""
    ca, ga, cg, gg = 1004.5, 1.4, 1150.0, 1.33
    ea, eg = (ga - 1) / ga, (gg - 1) / gg
    ta, pa = i.manual_ambient_temperature_k, i.manual_ambient_pressure_pa
    velocity = i.flight_mach * sqrt(ga * ca * ea * ta)
    t2 = ta * (1 + (ga - 1) / 2 * i.flight_mach**2)
    p2 = pa * (t2 / ta) ** (1 / ea) * i.inlet_pressure_recovery
    t13 = t2 * (1 + (i.fan_pressure_ratio**ea - 1) / i.fan_efficiency)
    p13 = p2 * i.fan_pressure_ratio
    t3 = t13 * (
        1
        + ((i.overall_pressure_ratio / i.fan_pressure_ratio) ** ea - 1)
        / i.hpc_efficiency
    )
    p3 = p2 * i.overall_pressure_ratio
    t4, p4 = i.turbine_inlet_temperature_k, p3 * i.combustor_pressure_recovery
    f = (cg * t4 - ca * t3) / (
        i.combustion_efficiency * i.fuel_lhv_j_per_kg - cg * t4
    )
    wh, wl = ca * (t3 - t13), (1 + i.bypass_ratio) * ca * (t13 - t2)
    t45 = t4 - wh / ((1 + f) * cg * i.high_spool_mechanical_efficiency)
    p45 = p4 * (1 - (t4 - t45) / (i.hpt_efficiency * t4)) ** (1 / eg)
    t5 = t45 - wl / ((1 + f) * cg * i.low_spool_mechanical_efficiency)
    p5 = p45 * (1 - (t45 - t5) / (i.lpt_efficiency * t45)) ** (1 / eg)
    output = {
        "fuel_air_ratio": f,
        "high_spool_work_J_kg": wh,
        "low_spool_work_J_kg": wl,
    }
    for label, t, p in (
        ("2", t2, p2),
        ("13", t13, p13),
        ("3", t3, p3),
        ("4", t4, p4),
        ("45", t45, p45),
        ("5", t5, p5),
    ):
        output[f"T{label}_K"] = t
        output[f"P{label}_Pa"] = p
    gross = 0.0
    for name, t, p, mdot, cp, gamma in (
        (
            "core",
            t5,
            p5 * i.core_duct_pressure_recovery,
            i.core_air_mass_flow_kg_s * (1 + f),
            cg,
            gg,
        ),
        (
            "bypass",
            t13,
            p13 * i.bypass_duct_pressure_recovery,
            i.core_air_mass_flow_kg_s * i.bypass_ratio,
            ca,
            ga,
        ),
    ):
        pe = max(pa, p * (2 / (gamma + 1)) ** (gamma / (gamma - 1)))
        te = t * (pe / p) ** ((gamma - 1) / gamma)
        ve = sqrt(2 * cp * (t - te))
        area = mdot * cp * (1 - 1 / gamma) * te / (pe * ve)
        pressure_thrust = (pe - pa) * area
        gross += mdot * ve + pressure_thrust
        output.update(
            {
                f"{name}_velocity_m_s": ve,
                f"{name}_area_m2": area,
                f"{name}_pressure_thrust_N": pressure_thrust,
                f"{name}_choked": float(pe > pa),
            }
        )
    net = gross - i.core_air_mass_flow_kg_s * (1 + i.bypass_ratio) * velocity
    output["net_thrust_N"] = net
    output["TSFC_kg_kN_h"] = f * i.core_air_mass_flow_kg_s / net * 3.6e6
    return output


def run_benchmarks() -> pd.DataFrame:
    rows = []
    for case, inputs in benchmark_cases().items():
        reference = analytic_reference(inputs)
        result = solve_turbofan(
            inputs, air_properties=PerfectGas(), combustion=CaloricBurner()
        )
        if not result.valid:
            raise RuntimeError(f"Benchmark {case} failed: {result.issues}")
        actual = {
            "fuel_air_ratio": result.combustion.fuel_air_ratio,
            "high_spool_work_J_kg": (
                result.high_spool.compressor_or_fan_demand_j_per_kg_core_air
            ),
            "low_spool_work_J_kg": (
                result.low_spool.compressor_or_fan_demand_j_per_kg_core_air
            ),
            "net_thrust_N": result.thrust.net_thrust_n,
            "TSFC_kg_kN_h": result.metrics.tsfc_kg_per_kn_h,
        }
        for label in ("2", "13", "3", "4", "45", "5"):
            actual[f"T{label}_K"] = result.station(label).temperature_k
            actual[f"P{label}_Pa"] = result.station(label).pressure_pa
        for name, nozzle in (
            ("core", result.core_nozzle),
            ("bypass", result.bypass_nozzle),
        ):
            actual.update(
                {
                    f"{name}_velocity_m_s": nozzle.exit_velocity_m_s,
                    f"{name}_area_m2": nozzle.exit_area_m2,
                    f"{name}_pressure_thrust_N": nozzle.pressure_thrust_n,
                    f"{name}_choked": float(nozzle.choked),
                }
            )
        for metric, expected in reference.items():
            error = abs(actual[metric] - expected)
            tolerance = 1e-8 + RELATIVE_TOLERANCE * abs(expected)
            rows.append(
                {
                    "case": case,
                    "metric": metric,
                    "reference": expected,
                    "computed": actual[metric],
                    "absolute_error": error,
                    "relative_error": (
                        error / abs(expected) if expected else None
                    ),
                    "absolute_tolerance": tolerance,
                    "passed": error <= tolerance,
                }
            )
    return pd.DataFrame(rows)
