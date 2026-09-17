"""Tests for ISA and manually specified ambient flight conditions."""

import pytest

from gas_turbine_cycle.atmosphere import (
    isa_atmosphere,
    manual_atmosphere,
    resolve_ambient,
)
from gas_turbine_cycle.turbofan_models import TurbofanInputs


def test_isa_reference_states() -> None:
    sea = isa_atmosphere(0.0)
    eleven = isa_atmosphere(11_000.0)
    fifteen = isa_atmosphere(15_000.0)

    assert sea.temperature_k == pytest.approx(288.15)
    assert sea.pressure_pa == pytest.approx(101_325.0)
    assert sea.density_kg_per_m3 == pytest.approx(1.2250, rel=2e-4)
    assert eleven.temperature_k == pytest.approx(216.65)
    assert eleven.pressure_pa == pytest.approx(22_632.0, rel=3e-4)
    assert fifteen.pressure_pa == pytest.approx(12_045.0, rel=5e-4)


@pytest.mark.parametrize("altitude_m", [-0.01, 15_000.01])
def test_isa_rejects_out_of_range_altitude(altitude_m: float) -> None:
    with pytest.raises(ValueError, match="altitude"):
        isa_atmosphere(altitude_m)


def test_manual_atmosphere_calculates_derived_properties() -> None:
    ambient = manual_atmosphere(
        altitude_m=2_000.0,
        temperature_k=280.0,
        pressure_pa=80_000.0,
    )

    assert ambient.altitude_m == 2_000.0
    assert ambient.temperature_k == 280.0
    assert ambient.pressure_pa == 80_000.0
    assert ambient.density_kg_per_m3 == pytest.approx(
        80_000.0 / (287.05287 * 280.0)
    )
    assert ambient.speed_of_sound_m_s == pytest.approx(
        (1.4 * 287.05287 * 280.0) ** 0.5
    )


@pytest.mark.parametrize(
    ("altitude_m", "temperature_k", "pressure_pa", "message"),
    [
        (-0.01, 288.15, 101_325.0, "altitude"),
        (15_000.01, 288.15, 101_325.0, "altitude"),
        (0.0, 0.0, 101_325.0, "positive"),
        (0.0, 288.15, 0.0, "positive"),
    ],
)
def test_manual_atmosphere_rejects_invalid_inputs(
    altitude_m: float,
    temperature_k: float,
    pressure_pa: float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        manual_atmosphere(
            altitude_m=altitude_m,
            temperature_k=temperature_k,
            pressure_pa=pressure_pa,
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", ["temperature", "pressure"])
def test_manual_atmosphere_rejects_nonfinite_inputs(
    field: str, value: float
) -> None:
    temperature_k = value if field == "temperature" else 288.15
    pressure_pa = value if field == "pressure" else 101_325.0

    with pytest.raises(ValueError, match="positive"):
        manual_atmosphere(
            altitude_m=0.0,
            temperature_k=temperature_k,
            pressure_pa=pressure_pa,
        )


def test_resolve_ambient_uses_isa_mode() -> None:
    ambient = resolve_ambient(TurbofanInputs(altitude_m=5_000.0))

    assert ambient == isa_atmosphere(5_000.0)


def test_resolve_ambient_uses_manual_mode() -> None:
    inputs = TurbofanInputs(
        altitude_m=3_000.0,
        ambient_mode="manual",
        manual_ambient_temperature_k=270.0,
        manual_ambient_pressure_pa=70_000.0,
    )

    assert resolve_ambient(inputs) == manual_atmosphere(
        altitude_m=3_000.0,
        temperature_k=270.0,
        pressure_pa=70_000.0,
    )
