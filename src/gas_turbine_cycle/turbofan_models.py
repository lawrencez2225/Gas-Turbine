"""Immutable domain types shared by the turbofan calculation modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Protocol, Sequence, TypeAlias

StationKind: TypeAlias = Literal["static", "total"]
Composition: TypeAlias = tuple[tuple[str, float], ...]
Issues: TypeAlias = tuple[str, ...]
STATION_ORDER = (
    "0",
    "2",
    "13",
    "25",
    "3",
    "4",
    "45",
    "5",
    "7",
    "8",
    "17",
    "18",
)


@dataclass(frozen=True, slots=True)
class FlowStation:
    """A static or total thermodynamic flow state in SI mass-specific units."""

    label: str
    kind: StationKind
    temperature_k: float
    pressure_pa: float
    enthalpy_j_per_kg: float
    entropy_j_per_kg_k: float
    density_kg_per_m3: float
    speed_of_sound_m_s: float
    cp_j_per_kg_k: float
    cv_j_per_kg_k: float
    mass_fractions: Composition = ()

    @property
    def gamma(self) -> float:
        """Return the specific-heat ratio at this state."""
        return self.cp_j_per_kg_k / self.cv_j_per_kg_k


@dataclass(frozen=True, slots=True)
class AmbientState:
    """Static atmospheric conditions at the engine inlet reference plane."""

    altitude_m: float
    temperature_k: float
    pressure_pa: float
    density_kg_per_m3: float
    speed_of_sound_m_s: float


@dataclass(frozen=True, slots=True)
class TurbofanInputs:
    """Two-spool, separate-flow turbofan design-point inputs in SI units."""

    altitude_m: float = 0.0
    flight_mach: float = 0.0
    ambient_mode: Literal["isa", "manual"] = "isa"
    manual_ambient_temperature_k: float = 288.15
    manual_ambient_pressure_pa: float = 101_325.0
    core_air_mass_flow_kg_s: float = 50.0
    bypass_ratio: float = 8.0
    fan_pressure_ratio: float = 1.5
    overall_pressure_ratio: float = 30.0
    turbine_inlet_temperature_k: float = 1_700.0
    inlet_pressure_recovery: float = 0.995
    fan_efficiency: float = 0.90
    hpc_efficiency: float = 0.88
    hpt_efficiency: float = 0.90
    lpt_efficiency: float = 0.92
    high_spool_mechanical_efficiency: float = 0.99
    low_spool_mechanical_efficiency: float = 0.99
    combustor_pressure_recovery: float = 0.95
    combustion_efficiency: float = 0.99
    core_duct_pressure_recovery: float = 0.99
    bypass_duct_pressure_recovery: float = 0.99
    core_nozzle_efficiency: float = 0.98
    bypass_nozzle_efficiency: float = 0.98
    fuel_temperature_k: float = 300.0
    fuel_lhv_j_per_kg: float = 43.1e6


class FlowPropertyBackend(Protocol):
    """Backend protocol for constructing immutable thermodynamic states."""

    def state_tp(
        self,
        label: str,
        *,
        temperature_k: float,
        pressure_pa: float,
        mass_fractions: Composition = (),
        kind: StationKind = "total",
    ) -> FlowStation:
        """Return a state defined by temperature and pressure."""

    def state_hp(
        self,
        label: str,
        *,
        enthalpy_j_per_kg: float,
        pressure_pa: float,
        mass_fractions: Composition = (),
        kind: StationKind = "total",
    ) -> FlowStation:
        """Return a state defined by enthalpy and pressure."""

    def state_sp(
        self,
        label: str,
        *,
        entropy_j_per_kg_k: float,
        pressure_pa: float,
        mass_fractions: Composition = (),
        kind: StationKind = "total",
    ) -> FlowStation:
        """Return a state defined by entropy and pressure."""


@dataclass(frozen=True, slots=True)
class CombustionResult:
    outlet: FlowStation | None
    fuel_air_ratio: float
    equivalence_ratio: float
    fuel_lower_heating_value_j_per_kg: float
    heat_loss_j_per_kg_core_air: float
    normalized_mass_residual: float
    normalized_element_residual: float
    normalized_energy_residual: float
    mole_fractions: Composition
    mass_fractions: Composition
    mechanism_key: str
    supports_nox: bool
    issues: Issues = ()

    @property
    def valid(self) -> bool:
        """Whether combustion reached a usable outlet state without issues."""
        return self.outlet is not None and not self.issues


class CombustionBackend(Protocol):
    """Protocol implemented by equilibrium combustion backends."""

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
        """Return the equilibrium combustion result for an inlet flow state."""


@dataclass(frozen=True, slots=True)
class FiniteRatePoint:
    residence_time_s: float
    primary_air_fraction: float
    primary_temperature_k: float
    diluted_temperature_k: float
    heat_release_rate_w_per_m3: float
    wet_ppm: Composition
    dry_ppm: Composition
    emission_indices_g_per_kg_fuel: Composition
    reaction_heat_contributions_w_per_m3: Composition
    issues: Issues = ()


@dataclass(frozen=True, slots=True)
class FiniteRateResult:
    points: tuple[FiniteRatePoint, ...]
    mechanism_key: str
    supports_nox: bool
    disclaimer: str
    issues: Issues = ()


@dataclass(frozen=True, slots=True)
class SpoolBalance:
    name: str
    compressor_or_fan_demand_j_per_kg_core_air: float
    turbine_gas_power_j_per_kg_core_air: float
    delivered_shaft_power_j_per_kg_core_air: float
    mechanical_loss_j_per_kg_core_air: float
    residual_j_per_kg_core_air: float
    relative_residual: float


@dataclass(frozen=True, slots=True)
class NozzleResult:
    name: str
    inlet: FlowStation
    exit: FlowStation | None
    mass_flow_kg_s: float
    efficiency: float
    choked: bool
    critical_pressure_pa: float | None
    exit_velocity_m_s: float
    exit_mach_number: float
    exit_area_m2: float
    gross_momentum_thrust_n: float
    pressure_thrust_n: float
    issues: Issues = ()


@dataclass(frozen=True, slots=True)
class ThrustBreakdown:
    gross_momentum_thrust_n: float
    pressure_thrust_n: float
    gross_thrust_n: float
    ram_drag_n: float
    net_momentum_thrust_n: float
    net_thrust_n: float


@dataclass(frozen=True, slots=True)
class TurbofanMetrics:
    """SI performance; None efficiencies have an applicability note."""

    fuel_air_ratio: float
    fuel_mass_flow_kg_s: float
    specific_thrust_n_per_kg_s: float
    tsfc_kg_per_n_s: float
    tsfc_kg_per_kn_h: float
    jet_power_w: float
    fuel_chemical_power_w: float
    propulsive_power_w: float
    thermal_efficiency: float | None
    propulsive_efficiency: float | None
    overall_efficiency: float
    high_spool_relative_residual: float
    low_spool_relative_residual: float
    actual_overall_pressure_ratio: float
    efficiency_split_note: str | None = None


@dataclass(frozen=True, slots=True)
class TurbofanResult:
    inputs: TurbofanInputs
    ambient: AmbientState | None
    flight_velocity_m_s: float
    stations: Mapping[str, FlowStation]
    combustion: CombustionResult | None
    high_spool: SpoolBalance | None
    low_spool: SpoolBalance | None
    core_nozzle: NozzleResult | None
    bypass_nozzle: NozzleResult | None
    thrust: ThrustBreakdown | None
    metrics: TurbofanMetrics | None
    issues: Issues = ()

    @property
    def valid(self) -> bool:
        """Whether a complete engine result was produced without issues."""
        return self.metrics is not None and not self.issues

    def station(self, label: str) -> FlowStation:
        """Return the flow station identified by its standard label."""
        return self.stations[label]


@dataclass(frozen=True, slots=True)
class TurbofanMapData:
    kind: str
    x_name: str
    y_name: str
    x_values: Sequence[float]
    y_values: Sequence[float]
    net_thrust_kn: object
    specific_thrust_n_per_kg_s: object
    tsfc_kg_per_kn_h: object
    valid_mask: object
    issue_counts: tuple[tuple[str, int], ...]
    point_issues: tuple[Issues, ...] = ()
