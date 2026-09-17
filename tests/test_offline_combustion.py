"""Real-HyChem proof that equilibrium combustion needs no network access."""

import socket
import urllib.request

import pytest

from gas_turbine_cycle.combustion import CanteraCombustionBackend
from gas_turbine_cycle.mechanisms import (
    MechanismMissingError,
    resolve_mechanism,
)


def test_installed_hychem_equilibrium_succeeds_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("runtime attempted network access")

    monkeypatch.setattr(socket, "create_connection", fail_network)
    monkeypatch.setattr(urllib.request, "urlopen", fail_network)

    try:
        mechanism = resolve_mechanism("hychem-a2-nox")
    except MechanismMissingError:
        pytest.skip(
            "optional local HyChem mechanism is not installed; "
            "offline tests must not download it"
        )

    backend = CanteraCombustionBackend(mechanism)
    inlet = backend.state_tp(
        "3",
        temperature_k=750.0,
        pressure_pa=2_100_000.0,
    )
    result = backend.solve_equilibrium(
        inlet,
        outlet_pressure_pa=1_995_000.0,
        target_temperature_k=1700.0,
        fuel_temperature_k=300.0,
        combustion_efficiency=0.99,
        fuel_lhv_j_per_kg=43.1e6,
    )

    assert result.valid, result.issues
    assert result.outlet is not None
    assert result.mechanism_key == "hychem-a2-nox"
    assert result.supports_nox
