"""CoolProp-backed variable-property calculations for dry air."""

from __future__ import annotations

from CoolProp.CoolProp import PropsSI

from .models import StatePoint


class PropertyLookupError(RuntimeError):
    """Raised when CoolProp cannot construct a physically valid air state."""


class AirProperties:
    """Evaluate variable thermophysical properties using CoolProp HEOS air."""

    fluid = "HEOS::Air"

    def state_tp(
        self,
        label: str,
        *,
        temperature_k: float,
        pressure_pa: float,
    ) -> StatePoint:
        """Return an air state specified by temperature and absolute pressure."""

        try:
            return StatePoint(
                label=label,
                temperature_k=float(temperature_k),
                pressure_pa=float(pressure_pa),
                enthalpy_j_per_kg=PropsSI(
                    "Hmass", "T", temperature_k, "P", pressure_pa, self.fluid
                ),
                entropy_j_per_kg_k=PropsSI(
                    "Smass", "T", temperature_k, "P", pressure_pa, self.fluid
                ),
                cp_j_per_kg_k=PropsSI(
                    "Cpmass", "T", temperature_k, "P", pressure_pa, self.fluid
                ),
                cv_j_per_kg_k=PropsSI(
                    "Cvmass", "T", temperature_k, "P", pressure_pa, self.fluid
                ),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise PropertyLookupError(
                f"Cannot evaluate air state {label!r} from "
                f"T={temperature_k!r} K and P={pressure_pa!r} Pa: {exc}"
            ) from exc

    def state_ps(
        self,
        label: str,
        *,
        pressure_pa: float,
        entropy_j_per_kg_k: float,
    ) -> StatePoint:
        """Return an air state specified by pressure and mass entropy."""

        try:
            temperature_k = PropsSI(
                "T",
                "P",
                pressure_pa,
                "Smass",
                entropy_j_per_kg_k,
                self.fluid,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise PropertyLookupError(
                f"Cannot evaluate air state {label!r} from "
                f"P={pressure_pa!r} Pa and s={entropy_j_per_kg_k!r} J/(kg K): {exc}"
            ) from exc
        return self.state_tp(
            label, temperature_k=temperature_k, pressure_pa=pressure_pa
        )

    def state_ph(
        self,
        label: str,
        *,
        pressure_pa: float,
        enthalpy_j_per_kg: float,
    ) -> StatePoint:
        """Return an air state specified by pressure and mass enthalpy."""

        try:
            temperature_k = PropsSI(
                "T",
                "P",
                pressure_pa,
                "Hmass",
                enthalpy_j_per_kg,
                self.fluid,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise PropertyLookupError(
                f"Cannot evaluate air state {label!r} from "
                f"P={pressure_pa!r} Pa and h={enthalpy_j_per_kg!r} J/kg: {exc}"
            ) from exc
        return self.state_tp(
            label, temperature_k=temperature_k, pressure_pa=pressure_pa
        )
