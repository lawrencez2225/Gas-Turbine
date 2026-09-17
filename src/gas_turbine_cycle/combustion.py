"""Cantera equilibrium combustion and frozen-composition flow properties."""

from __future__ import annotations

from math import isfinite
from pathlib import Path
from typing import Literal, Mapping, Sequence

import cantera as ct

from .mechanisms import MechanismMissingError, MechanismSpec, resolve_mechanism
from .turbofan_models import (
    CombustionResult,
    Composition,
    FiniteRatePoint,
    FiniteRateResult,
    FlowStation,
    StationKind,
)

FAR_MIN = 1e-6
FAR_MAX = 0.12
FAR_TEMPERATURE_TOLERANCE_K = 0.05
FAR_MAX_ITERATIONS = 80
LOCAL_PHI_MIN = 0.5
LOCAL_PHI_MAX = 1.2
RESIDENCE_TIME_MIN_S = 1.0e-4
RESIDENCE_TIME_MAX_S = 5.0e-2
FINITE_RATE_DISCLAIMER = (
    "Idealized perfectly stirred primary zone followed by adiabatic dilution; "
    "results are mechanism- and residence-time-sensitive."
)
_HP_ENTHALPY_ABSOLUTE_TOLERANCE_J_PER_KG = 1.0e-7
_HP_ENTHALPY_RELATIVE_TOLERANCE = 1.0e-12
_HP_MAX_REFINEMENT_ITERATIONS = 8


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


def primary_air_fraction(
    overall_far: float,
    local_equivalence_ratio: float,
    stoich_far: float,
) -> float:
    """Return the core-air fraction assigned to the primary reaction zone."""
    try:
        fraction = overall_far / (local_equivalence_ratio * stoich_far)
    except ZeroDivisionError as exc:
        raise ValueError(
            "primary-zone air fraction is outside (0, 1]"
        ) from exc
    if not isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("primary-zone air fraction is outside (0, 1]")
    return fraction


def species_reporting(
    *,
    mole_fractions: Mapping[str, float],
    mass_fractions: Mapping[str, float],
    overall_far: float,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Convert fractions to wet/dry ppm and g/kg-fuel emission indices."""
    if not isfinite(overall_far) or overall_far <= 0.0:
        raise ValueError("overall fuel-air ratio must be finite and positive")
    dry_fraction = 1.0 - float(mole_fractions.get("H2O", 0.0))
    if not isfinite(dry_fraction) or dry_fraction <= 0.0:
        raise ValueError("dry-gas fraction must be finite and positive")

    names = tuple(dict.fromkeys((*mole_fractions, *mass_fractions)))
    wet = {
        name: 1.0e6 * float(mole_fractions.get(name, 0.0)) for name in names
    }
    dry = {name: value / dry_fraction for name, value in wet.items()}
    emission_indices = {
        name: (
            1000.0
            * float(mass_fractions.get(name, 0.0))
            * (1.0 + overall_far)
            / overall_far
        )
        for name in names
    }
    return wet, dry, emission_indices


def _new_solution(mechanism: MechanismSpec) -> ct.Solution:
    if mechanism.phase_name is None:
        return ct.Solution(mechanism.input_file)
    return ct.Solution(mechanism.input_file, mechanism.phase_name)


def _air_mole_fractions(
    mechanism: MechanismSpec,
) -> dict[str, float]:
    return {
        mechanism.oxygen_species: 1.0,
        mechanism.nitrogen_species: 3.76,
    }


def _stoichiometric_far(
    gas: ct.Solution,
    mechanism: MechanismSpec,
) -> float:
    gas.TP = 300.0, ct.one_atm
    gas.set_equivalence_ratio(
        1.0,
        fuel=mechanism.fuel_species,
        oxidizer=_air_mole_fractions(mechanism),
    )
    fuel_mass_fraction = float(gas[mechanism.fuel_species].Y[0])
    return fuel_mass_fraction / (1.0 - fuel_mass_fraction)


def _reported_species(
    gas: ct.Solution,
    mechanism: MechanismSpec,
) -> tuple[dict[str, float], dict[str, float]]:
    actual_names = {name.upper(): name for name in gas.species_names}
    labels = [
        "CO2",
        "H2O",
        "O2",
        "CO",
        "H2",
        mechanism.fuel_species,
    ]
    if mechanism.supports_nox:
        labels.extend(("NO", "NO2", "N2O"))

    selected = {
        label: actual_names[label.upper()]
        for label in labels
        if label.upper() in actual_names
    }
    mole = {label: float(gas[name].X[0]) for label, name in selected.items()}
    mass = {label: float(gas[name].Y[0]) for label, name in selected.items()}
    if mechanism.supports_nox:
        mole["NOx"] = mole.get("NO", 0.0) + mole.get("NO2", 0.0)
        mass["NOx"] = mass.get("NO", 0.0) + mass.get("NO2", 0.0)
    return mole, mass


def solve_finite_rate(
    equilibrium: CombustionResult,
    *,
    inlet_air: FlowStation,
    local_equivalence_ratio: float,
    residence_times_s: Sequence[float],
) -> FiniteRateResult:
    """Solve an ideal primary-zone PSR and frozen-chemistry dilution path."""
    if (
        not isfinite(local_equivalence_ratio)
        or not LOCAL_PHI_MIN <= local_equivalence_ratio <= LOCAL_PHI_MAX
    ):
        raise ValueError("local equivalence ratio must be within [0.5, 1.2]")

    residence_times = tuple(float(value) for value in residence_times_s)
    if not residence_times or any(
        not isfinite(value)
        or not RESIDENCE_TIME_MIN_S <= value <= RESIDENCE_TIME_MAX_S
        for value in residence_times
    ):
        raise ValueError("residence time must be within [1e-4, 5e-2] s")

    if equilibrium.outlet is None or equilibrium.issues:
        return FiniteRateResult(
            points=(),
            mechanism_key=equilibrium.mechanism_key,
            supports_nox=equilibrium.supports_nox,
            disclaimer=FINITE_RATE_DISCLAIMER,
            issues=("FINITE_RATE_REQUIRES_VALID_EQUILIBRIUM",),
        )

    mechanism = resolve_mechanism(equilibrium.mechanism_key)
    setup = _new_solution(mechanism)
    pressure = equilibrium.outlet.pressure_pa
    if inlet_air.mass_fractions:
        setup.TPY = (
            inlet_air.temperature_k,
            pressure,
            dict(inlet_air.mass_fractions),
        )
    else:
        setup.TPX = (
            inlet_air.temperature_k,
            pressure,
            _air_mole_fractions(mechanism),
        )
    h_air = float(setup.enthalpy_mass)
    y_air = setup.Y.copy()

    stoich_far = _stoichiometric_far(setup, mechanism)
    primary_fraction = primary_air_fraction(
        equilibrium.fuel_air_ratio,
        local_equivalence_ratio,
        stoich_far,
    )

    setup.Y = {mechanism.fuel_species: 1.0}
    y_fuel = setup.Y.copy()
    primary_mass = primary_fraction + equilibrium.fuel_air_ratio
    primary_enthalpy = (
        (1.0 + equilibrium.fuel_air_ratio)
        * equilibrium.outlet.enthalpy_j_per_kg
        - (1.0 - primary_fraction) * h_air
    ) / primary_mass
    primary_mass_fractions = (
        primary_fraction * y_air + equilibrium.fuel_air_ratio * y_fuel
    ) / primary_mass

    points: list[FiniteRatePoint] = []
    for residence_time in residence_times:
        try:
            inlet_gas = _new_solution(mechanism)
            inlet_gas.HPY = (
                primary_enthalpy,
                pressure,
                primary_mass_fractions,
            )
            reactor_gas = _new_solution(mechanism)
            reactor_gas.HPY = (
                primary_enthalpy,
                pressure,
                primary_mass_fractions,
            )
            reactor_gas.equilibrate("HP")

            inlet_reservoir = ct.Reservoir(
                inlet_gas,
                clone=True,
            )
            reactor = ct.IdealGasReactor(
                reactor_gas,
                clone=True,
            )
            exhaust = ct.Reservoir(
                reactor_gas,
                clone=True,
            )
            mass_flow = ct.MassFlowController(
                inlet_reservoir,
                reactor,
                # The reactor mass changes as temperature and composition
                # evolve. Updating mdot keeps tau = mass/mdot at the requested
                # value, including near the extinction branch.
                mdot=lambda _time, reactor=reactor, tau=residence_time: (
                    reactor.mass / tau
                ),
            )
            pressure_control = ct.PressureController(
                reactor,
                exhaust,
                primary=mass_flow,
                K=1.0e-5,
            )
            network = ct.ReactorNet([reactor])
            network.solve_steady()

            product = reactor.phase
            primary_temperature_k = float(product.T)
            product_state = product.state
            reaction_heat = (
                -product.delta_enthalpy * product.net_rates_of_progress
            )
            equations = product.reaction_equations()
            largest = sorted(
                enumerate(reaction_heat),
                key=lambda item: abs(float(item[1])),
                reverse=True,
            )[:10]
            contributions = tuple(
                (equations[index], float(value)) for index, value in largest
            )

            dilution_gas = _new_solution(mechanism)
            dilution_gas.TPY = (
                inlet_air.temperature_k,
                product.P,
                y_air,
            )
            hot_product = _new_solution(mechanism)
            hot_product.state = product_state

            diluted = ct.Quantity(
                hot_product,
                mass=primary_mass,
                constant="HP",
            )
            if primary_fraction < 1.0:
                diluted += ct.Quantity(
                    dilution_gas,
                    mass=1.0 - primary_fraction,
                    constant="HP",
                )

            mole, mass = _reported_species(
                diluted.phase,
                mechanism,
            )
            wet, dry, emission_indices = species_reporting(
                mole_fractions=mole,
                mass_fractions=mass,
                overall_far=equilibrium.fuel_air_ratio,
            )
            points.append(
                FiniteRatePoint(
                    residence_time_s=residence_time,
                    primary_air_fraction=primary_fraction,
                    primary_temperature_k=primary_temperature_k,
                    diluted_temperature_k=float(diluted.T),
                    heat_release_rate_w_per_m3=float(sum(reaction_heat)),
                    wet_ppm=tuple(wet.items()),
                    dry_ppm=tuple(dry.items()),
                    emission_indices_g_per_kg_fuel=tuple(
                        emission_indices.items()
                    ),
                    reaction_heat_contributions_w_per_m3=(contributions),
                )
            )
            del pressure_control
        except ct.CanteraError:
            points.append(
                FiniteRatePoint(
                    residence_time_s=residence_time,
                    primary_air_fraction=primary_fraction,
                    primary_temperature_k=float("nan"),
                    diluted_temperature_k=float("nan"),
                    heat_release_rate_w_per_m3=float("nan"),
                    wet_ppm=(),
                    dry_ppm=(),
                    emission_indices_g_per_kg_fuel=(),
                    reaction_heat_contributions_w_per_m3=(),
                    issues=("FINITE_RATE_NOT_CONVERGED",),
                )
            )

    result_issues = tuple(
        dict.fromkeys(issue for point in points for issue in point.issues)
    )
    return FiniteRateResult(
        points=tuple(points),
        mechanism_key=mechanism.key,
        supports_nox=mechanism.supports_nox,
        disclaimer=FINITE_RATE_DISCLAIMER,
        issues=result_issues,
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
        enthalpy_tolerance = max(
            _HP_ENTHALPY_ABSOLUTE_TOLERANCE_J_PER_KG,
            _HP_ENTHALPY_RELATIVE_TOLERANCE * abs(enthalpy_j_per_kg),
        )
        for _ in range(_HP_MAX_REFINEMENT_ITERATIONS):
            self._gas.HP = enthalpy_j_per_kg, pressure_pa
            actual_enthalpy = float(self._gas.enthalpy_mass)
            if (
                not all(
                    isfinite(value)
                    for value in (actual_enthalpy, self._gas.T, self._gas.P)
                )
                or self._gas.T <= 0.0
                or self._gas.P <= 0.0
            ):
                raise ValueError("Cantera returned an invalid HP state")
            if abs(actual_enthalpy - enthalpy_j_per_kg) <= enthalpy_tolerance:
                break
        else:
            raise ValueError(
                "Cantera HP state did not converge to the requested enthalpy"
            )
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
        if (
            any(value <= 0.0 for value in scalar_inputs)
            or combustion_efficiency > 1.0
            or outlet_pressure_pa > inlet.pressure_pa
            or target_temperature_k <= inlet.temperature_k
        ):
            return self._failed_result("INVALID_INPUT", fuel_lhv_j_per_kg)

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
                    (1.0 - combustion_efficiency) * far * fuel_lhv_j_per_kg
                )
                h_mixture = (h_air + far * h_fuel - heat_loss) / (1.0 + far)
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
                    raise ValueError(
                        "non-finite equilibrium temperature residual"
                    )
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
            element_residual = (
                max(
                    abs(before - after)
                    for before, after in zip(
                        element_input, element_output, strict=True
                    )
                )
                / element_scale
            )
            mass_residual = abs(sum(y_mixture) - sum(self._gas.Y))
            energy_residual = abs(
                float(self._gas.enthalpy_mass) - h_mixture
            ) / max(abs(h_mixture), 1.0)
            heat_loss = (1.0 - combustion_efficiency) * far * fuel_lhv_j_per_kg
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
    """Create the selected backend with offline fallback for absent HyChem."""
    try:
        mechanism = resolve_mechanism(choice, project_root=project_root)
    except MechanismMissingError:
        mechanism = resolve_mechanism("ndodecane-reitz")
    return CanteraCombustionBackend(mechanism)
