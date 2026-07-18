"""Real-Cantera tests for equilibrium combustion and frozen flow states."""

from __future__ import annotations

import cantera as ct
import pytest

from gas_turbine_cycle.combustion import (
    CanteraCombustionBackend,
    create_default_combustion_backend,
)
from gas_turbine_cycle.mechanisms import resolve_mechanism

from turbofan_fakes import ConstantIdealGasBackend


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
    assert sum(value for _, value in result.mass_fractions) == pytest.approx(1.0)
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
    assert tp.enthalpy_j_per_kg == pytest.approx(reference.enthalpy_mass, rel=1e-12)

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
    assert hp.enthalpy_j_per_kg == pytest.approx(tp.enthalpy_j_per_kg, rel=1e-10)
    assert sp.entropy_j_per_kg_k == pytest.approx(tp.entropy_j_per_kg_k, rel=1e-10)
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
