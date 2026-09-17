"""Real-Cantera tests for equilibrium combustion and frozen flow states."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from math import isfinite

import cantera as ct
import pytest
from turbofan_fakes import ConstantIdealGasBackend

from gas_turbine_cycle.combustion import (
    CanteraCombustionBackend,
    _reported_species,
    create_default_combustion_backend,
    primary_air_fraction,
    solve_finite_rate,
    species_reporting,
)
from gas_turbine_cycle.mechanisms import (
    MechanismMissingError,
    MechanismSpec,
    resolve_mechanism,
)


@pytest.fixture(scope="module")
def hychem_backend() -> CanteraCombustionBackend:
    return CanteraCombustionBackend(resolve_mechanism("hychem-a2-nox"))


@pytest.fixture
def inlet():
    return ConstantIdealGasBackend().state_tp(
        "3", temperature_k=750.0, pressure_pa=2_100_000.0
    )


def test_equilibrium_reaches_target_tit_and_closes_balances(
    hychem_backend: CanteraCombustionBackend,
    inlet,
):
    result = hychem_backend.solve_equilibrium(
        inlet,
        outlet_pressure_pa=1_995_000.0,
        target_temperature_k=1700.0,
        fuel_temperature_k=300.0,
        combustion_efficiency=0.99,
        fuel_lhv_j_per_kg=43.1e6,
    )

    assert result.valid, result.issues
    assert result.outlet is not None
    assert result.outlet.temperature_k == pytest.approx(1700.0, abs=0.1)
    assert 0.0 < result.fuel_air_ratio < 0.12
    assert result.equivalence_ratio > 0.0
    assert sum(value for _, value in result.mass_fractions) == pytest.approx(
        1.0
    )
    assert result.normalized_mass_residual < 1e-12
    assert result.normalized_element_residual < 1e-8
    assert result.normalized_energy_residual < 1e-7
    assert result.mechanism_key == "hychem-a2-nox"
    assert result.supports_nox


def test_unbracketed_tit_returns_stable_issue(
    hychem_backend: CanteraCombustionBackend,
    inlet,
):
    result = hychem_backend.solve_equilibrium(
        inlet,
        outlet_pressure_pa=2e6,
        target_temperature_k=9999.0,
        fuel_temperature_k=300.0,
        combustion_efficiency=0.99,
        fuel_lhv_j_per_kg=43.1e6,
    )

    assert result.outlet is None
    assert result.issues == ("COMBUSTION_FAR_NOT_BRACKETED",)


@pytest.mark.parametrize(
    "target_temperature_k",
    [float("nan"), float("inf"), -float("inf")],
)
def test_non_finite_target_tit_returns_equilibrium_failed(
    hychem_backend: CanteraCombustionBackend,
    inlet,
    target_temperature_k: float,
):
    result = hychem_backend.solve_equilibrium(
        inlet,
        outlet_pressure_pa=2e6,
        target_temperature_k=target_temperature_k,
        fuel_temperature_k=300.0,
        combustion_efficiency=0.99,
        fuel_lhv_j_per_kg=43.1e6,
    )

    assert result.outlet is None
    assert result.issues == ("COMBUSTION_EQUILIBRIUM_FAILED",)


def test_frozen_flow_state_operations_preserve_equilibrium_composition(
    hychem_backend: CanteraCombustionBackend,
    inlet,
):
    result = hychem_backend.solve_equilibrium(
        inlet,
        outlet_pressure_pa=1_995_000.0,
        target_temperature_k=1700.0,
        fuel_temperature_k=300.0,
        combustion_efficiency=0.99,
        fuel_lhv_j_per_kg=43.1e6,
    )
    assert result.outlet is not None

    mechanism = resolve_mechanism("hychem-a2-nox")
    frozen_composition = ((mechanism.nitrogen_species, 1.0),)

    tp = hychem_backend.state_tp(
        "tp",
        temperature_k=1450.0,
        pressure_pa=1_500_000.0,
        mass_fractions=frozen_composition,
    )
    reference = ct.Solution(mechanism.input_file)
    reference.TPY = 1450.0, 1_500_000.0, dict(frozen_composition)

    assert tp.mass_fractions == frozen_composition
    assert tp.cp_j_per_kg_k == pytest.approx(reference.cp_mass, rel=1e-12)
    assert tp.density_kg_per_m3 == pytest.approx(reference.density, rel=1e-12)
    assert tp.enthalpy_j_per_kg == pytest.approx(
        reference.enthalpy_mass, rel=1e-12
    )

    hp = hychem_backend.state_hp(
        "hp",
        enthalpy_j_per_kg=tp.enthalpy_j_per_kg,
        pressure_pa=1_250_000.0,
        mass_fractions=frozen_composition,
    )
    reference.HPY = (
        tp.enthalpy_j_per_kg,
        1_250_000.0,
        dict(frozen_composition),
    )
    assert hp.temperature_k == pytest.approx(reference.T, rel=1e-12)
    assert hp.cp_j_per_kg_k == pytest.approx(reference.cp_mass, rel=1e-12)
    assert hp.density_kg_per_m3 == pytest.approx(reference.density, rel=1e-12)

    sp = hychem_backend.state_sp(
        "sp",
        entropy_j_per_kg_k=tp.entropy_j_per_kg_k,
        pressure_pa=1_250_000.0,
        mass_fractions=frozen_composition,
    )
    reference.SPY = (
        tp.entropy_j_per_kg_k,
        1_250_000.0,
        dict(frozen_composition),
    )

    assert hp.mass_fractions == frozen_composition
    assert sp.mass_fractions == frozen_composition
    assert hp.enthalpy_j_per_kg == pytest.approx(
        tp.enthalpy_j_per_kg, rel=1e-10
    )
    assert sp.entropy_j_per_kg_k == pytest.approx(
        tp.entropy_j_per_kg_k, rel=1e-10
    )
    assert sp.temperature_k == pytest.approx(reference.T, rel=1e-12)
    assert sp.cp_j_per_kg_k == pytest.approx(reference.cp_mass, rel=1e-12)
    assert sp.density_kg_per_m3 == pytest.approx(reference.density, rel=1e-12)


def test_default_factory_falls_back_without_claiming_nox_support(tmp_path):
    backend = create_default_combustion_backend(project_root=tmp_path)

    assert backend.mechanism.key == "ndodecane-reitz"
    assert not backend.mechanism.supports_nox


def test_backend_does_not_expose_its_mutable_cantera_solution():
    mechanism = resolve_mechanism("ndodecane-reitz")
    first = CanteraCombustionBackend(mechanism)
    second = CanteraCombustionBackend(mechanism)

    assert not hasattr(first, "gas")
    assert not hasattr(second, "gas")


@pytest.fixture(scope="module")
def gri30_mechanism() -> MechanismSpec:
    return MechanismSpec(
        key="gri30-methane",
        input_file="gri30.yaml",
        phase_name=None,
        fuel_species="CH4",
        oxygen_species="O2",
        nitrogen_species="N2",
        supports_nox=True,
        expected_species=53,
        expected_reactions=325,
    )


def equilibrium_result(
    backend: CanteraCombustionBackend,
    inlet,
    *,
    fuel_lhv_j_per_kg: float,
    fuel_temperature_k: float = 300.0,
):
    result = backend.solve_equilibrium(
        inlet,
        outlet_pressure_pa=1_995_000.0,
        target_temperature_k=1700.0,
        fuel_temperature_k=fuel_temperature_k,
        combustion_efficiency=0.99,
        fuel_lhv_j_per_kg=fuel_lhv_j_per_kg,
    )
    assert result.valid, result.issues
    return result


def test_primary_air_fraction_uses_local_phi() -> None:
    assert primary_air_fraction(0.025, 0.8, 0.068) == pytest.approx(
        0.025 / (0.8 * 0.068)
    )


@pytest.mark.parametrize(
    "args",
    [
        (0.0, 0.8, 0.068),
        (0.08, 0.8, 0.068),
        (float("nan"), 0.8, 0.068),
    ],
)
def test_primary_air_fraction_rejects_invalid_fraction(args) -> None:
    with pytest.raises(ValueError, match="primary-zone air fraction"):
        primary_air_fraction(*args)


def test_concentration_and_emission_units() -> None:
    wet, dry, ei = species_reporting(
        mole_fractions={"CO": 2e-4, "H2O": 0.1},
        mass_fractions={"CO": 1e-4},
        overall_far=0.025,
    )
    assert wet["CO"] == pytest.approx(200.0)
    assert dry["CO"] == pytest.approx(200.0 / 0.9)
    assert ei["CO"] == pytest.approx(1000.0 * 1e-4 * 1.025 / 0.025)


def test_finite_rate_gri30_returns_valid_2_ms_point(
    monkeypatch,
    gri30_mechanism: MechanismSpec,
    inlet,
) -> None:
    backend = CanteraCombustionBackend(gri30_mechanism)
    equilibrium = equilibrium_result(
        backend,
        inlet,
        fuel_lhv_j_per_kg=50.0e6,
    )
    monkeypatch.setattr(
        "gas_turbine_cycle.combustion.resolve_mechanism",
        lambda _choice: gri30_mechanism,
    )

    result = solve_finite_rate(
        equilibrium,
        inlet_air=inlet,
        local_equivalence_ratio=0.8,
        residence_times_s=(2.0e-3,),
    )

    assert not result.issues
    assert result.supports_nox
    assert len(result.points) == 1
    point = result.points[0]
    assert not point.issues
    assert point.residence_time_s == pytest.approx(2.0e-3)
    assert 0.0 < point.primary_air_fraction <= 1.0
    assert (
        inlet.temperature_k
        < point.diluted_temperature_k
        < point.primary_temperature_k
    )
    assert all(
        isfinite(value)
        for value in (
            point.primary_temperature_k,
            point.diluted_temperature_k,
            point.heat_release_rate_w_per_m3,
        )
    )
    assert len(point.reaction_heat_contributions_w_per_m3) <= 10
    required_species = {
        "CO2",
        "H2O",
        "O2",
        "CO",
        "H2",
        "CH4",
        "NO",
        "NO2",
        "N2O",
        "NOx",
    }
    assert required_species <= dict(point.wet_ppm).keys()
    assert isinstance(result.points, tuple)
    with pytest.raises(FrozenInstanceError):
        point.primary_temperature_k = 0.0


@pytest.mark.parametrize(
    "local_phi",
    [0.49, 1.21, float("nan")],
)
def test_finite_rate_rejects_invalid_local_phi(
    monkeypatch,
    gri30_mechanism: MechanismSpec,
    inlet,
    local_phi: float,
) -> None:
    backend = CanteraCombustionBackend(gri30_mechanism)
    equilibrium = equilibrium_result(
        backend,
        inlet,
        fuel_lhv_j_per_kg=50.0e6,
    )
    monkeypatch.setattr(
        "gas_turbine_cycle.combustion.resolve_mechanism",
        lambda _choice: gri30_mechanism,
    )

    with pytest.raises(ValueError, match="local equivalence ratio"):
        solve_finite_rate(
            equilibrium,
            inlet_air=inlet,
            local_equivalence_ratio=local_phi,
            residence_times_s=(2.0e-3,),
        )


@pytest.mark.parametrize(
    "residence_time_s",
    [9.9e-5, 5.01e-2, float("inf")],
)
def test_finite_rate_rejects_invalid_residence_time(
    monkeypatch,
    gri30_mechanism: MechanismSpec,
    inlet,
    residence_time_s: float,
) -> None:
    backend = CanteraCombustionBackend(gri30_mechanism)
    equilibrium = equilibrium_result(
        backend,
        inlet,
        fuel_lhv_j_per_kg=50.0e6,
    )
    monkeypatch.setattr(
        "gas_turbine_cycle.combustion.resolve_mechanism",
        lambda _choice: gri30_mechanism,
    )

    with pytest.raises(ValueError, match="residence time"):
        solve_finite_rate(
            equilibrium,
            inlet_air=inlet,
            local_equivalence_ratio=0.8,
            residence_times_s=(residence_time_s,),
        )


def test_finite_rate_hychem_preserves_residence_time_order(
    inlet,
) -> None:
    try:
        mechanism = resolve_mechanism("hychem-a2-nox")
    except MechanismMissingError:
        pytest.skip("optional HyChem mechanism is not installed")
    backend = CanteraCombustionBackend(mechanism)
    equilibrium = equilibrium_result(
        backend,
        inlet,
        fuel_lhv_j_per_kg=43.1e6,
    )
    residence_times = (3.0e-3, 1.0e-3)

    result = solve_finite_rate(
        equilibrium,
        inlet_air=inlet,
        local_equivalence_ratio=0.8,
        residence_times_s=residence_times,
    )

    assert result.supports_nox
    assert (
        tuple(point.residence_time_s for point in result.points)
        == residence_times
    )
    assert all(not point.issues for point in result.points)


def test_finite_rate_primary_enthalpy_uses_equilibrium_energy_balance(
    monkeypatch,
    gri30_mechanism: MechanismSpec,
    inlet,
) -> None:
    backend = CanteraCombustionBackend(gri30_mechanism)
    equilibrium = equilibrium_result(
        backend,
        inlet,
        fuel_lhv_j_per_kg=50.0e6,
        fuel_temperature_k=650.0,
    )
    monkeypatch.setattr(
        "gas_turbine_cycle.combustion.resolve_mechanism",
        lambda _choice: gri30_mechanism,
    )
    real_reactor = ct.IdealGasReactor
    captured: dict[str, float] = {}

    def capturing_reactor(contents, *args, **kwargs):
        captured["enthalpy"] = float(contents.enthalpy_mass)
        return real_reactor(contents, *args, **kwargs)

    monkeypatch.setattr(
        "gas_turbine_cycle.combustion.ct.IdealGasReactor",
        capturing_reactor,
    )
    result = solve_finite_rate(
        equilibrium,
        inlet_air=inlet,
        local_equivalence_ratio=0.8,
        residence_times_s=(2.0e-3,),
    )

    air = ct.Solution(gri30_mechanism.input_file)
    air.TPX = (
        inlet.temperature_k,
        equilibrium.outlet.pressure_pa,
        {"O2": 1.0, "N2": 3.76},
    )
    alpha = result.points[0].primary_air_fraction
    primary_mass = alpha + equilibrium.fuel_air_ratio
    expected = (
        (1.0 + equilibrium.fuel_air_ratio)
        * equilibrium.outlet.enthalpy_j_per_kg
        - (1.0 - alpha) * air.enthalpy_mass
    ) / primary_mass
    assert captured["enthalpy"] == pytest.approx(
        expected,
        rel=1.0e-8,
        abs=1.0e-2,
    )


def test_reported_species_omits_nox_family_when_unsupported() -> None:
    mechanism = resolve_mechanism("ndodecane-reitz")
    gas = ct.Solution(mechanism.input_file, mechanism.phase_name)
    gas.TPX = 1000.0, ct.one_atm, {"o2": 1.0, "n2": 3.76}

    mole, mass = _reported_species(gas, mechanism)

    forbidden = {"NO", "NO2", "N2O", "NOx"}
    assert forbidden.isdisjoint(mole)
    assert forbidden.isdisjoint(mass)


def test_finite_rate_aggregates_unique_point_failure_codes(
    monkeypatch,
    gri30_mechanism: MechanismSpec,
    inlet,
) -> None:
    backend = CanteraCombustionBackend(gri30_mechanism)
    equilibrium = equilibrium_result(
        backend,
        inlet,
        fuel_lhv_j_per_kg=50.0e6,
    )
    monkeypatch.setattr(
        "gas_turbine_cycle.combustion.resolve_mechanism",
        lambda _choice: gri30_mechanism,
    )

    class FailingReactorNet:
        def __init__(self, _reactors) -> None:
            pass

        def solve_steady(self) -> None:
            raise ct.CanteraError("forced finite-rate failure")

    monkeypatch.setattr(
        "gas_turbine_cycle.combustion.ct.ReactorNet",
        FailingReactorNet,
    )
    result = solve_finite_rate(
        equilibrium,
        inlet_air=inlet,
        local_equivalence_ratio=0.8,
        residence_times_s=(2.0e-3, 3.0e-3),
    )

    assert tuple(
        point.residence_time_s for point in result.points
    ) == pytest.approx((2.0e-3, 3.0e-3))
    assert all(
        point.issues == ("FINITE_RATE_NOT_CONVERGED",)
        for point in result.points
    )
    assert result.issues == ("FINITE_RATE_NOT_CONVERGED",)
