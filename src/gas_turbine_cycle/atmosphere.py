"""ISA and manually specified ambient flight conditions."""

from math import exp, isfinite, sqrt

from .turbofan_models import AmbientState, TurbofanInputs


def isa_atmosphere(altitude_m: float) -> AmbientState:
    """Return the International Standard Atmosphere through 15 km."""

    if not 0.0 <= altitude_m <= 15_000.0:
        raise ValueError("altitude must be within 0-15000 m")
    if altitude_m <= 11_000.0:
        temperature = 288.15 - 0.0065 * altitude_m
        pressure = 101_325.0 * (temperature / 288.15) ** 5.2558797
    else:
        temperature = 216.65
        pressure_11 = 22_632.0401
        pressure = pressure_11 * exp(
            -9.80665 * (altitude_m - 11_000.0) / (287.05287 * temperature)
        )
    density = pressure / (287.05287 * temperature)
    sound = sqrt(1.4 * 287.05287 * temperature)
    return AmbientState(altitude_m, temperature, pressure, density, sound)


def manual_atmosphere(
    *, altitude_m: float, temperature_k: float, pressure_pa: float
) -> AmbientState:
    """Return an ambient state from manually entered static conditions."""

    if not 0.0 <= altitude_m <= 15_000.0:
        raise ValueError("altitude must be within 0-15000 m")
    if (
        not isfinite(temperature_k)
        or not isfinite(pressure_pa)
        or temperature_k <= 0.0
        or pressure_pa <= 0.0
    ):
        raise ValueError("manual temperature and pressure must be positive")
    density = pressure_pa / (287.05287 * temperature_k)
    sound = sqrt(1.4 * 287.05287 * temperature_k)
    return AmbientState(altitude_m, temperature_k, pressure_pa, density, sound)


def resolve_ambient(inputs: TurbofanInputs) -> AmbientState:
    """Resolve ISA or manual ambient conditions selected by the inputs."""

    if inputs.ambient_mode == "isa":
        return isa_atmosphere(inputs.altitude_m)
    return manual_atmosphere(
        altitude_m=inputs.altitude_m,
        temperature_k=inputs.manual_ambient_temperature_k,
        pressure_pa=inputs.manual_ambient_pressure_pa,
    )
