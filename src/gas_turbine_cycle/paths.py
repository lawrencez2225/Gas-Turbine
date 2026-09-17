"""Precomputed thermodynamic process paths for plotting and export."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .cycle import CycleResult, PropertyProvider
from .models import StatePoint
from .thermodynamics import AirProperties

_COLUMNS = (
    "cycle",
    "process",
    "point_index",
    "state_label",
    "entropy_kj_per_kg_k",
    "temperature_k",
    "pressure_kpa",
)


def process_paths(
    result: CycleResult,
    *,
    properties: PropertyProvider | None = None,
    points: int = 50,
) -> pd.DataFrame:
    """Return endpoint-consistent T-s data without plotting calculations."""

    if not result.valid:
        raise ValueError(
            f"cannot build paths for invalid cycle: {result.issues}"
        )
    if points < 2:
        raise ValueError("points must be at least 2")

    air = properties if properties is not None else AirProperties()
    state_1, state_2, state_3, state_4 = (
        result.state(label) for label in ("1", "2", "3", "4")
    )
    segments = (
        (
            "1-2",
            "1",
            "2",
            _adiabatic_guide(state_1, state_2, air=air, points=points),
        ),
        (
            "2-3",
            "2",
            "3",
            _constant_pressure_guide(state_2, state_3, air=air, points=points),
        ),
        (
            "3-4",
            "3",
            "4",
            _adiabatic_guide(state_3, state_4, air=air, points=points),
        ),
        (
            "4-1",
            "4",
            "1",
            _constant_pressure_guide(state_4, state_1, air=air, points=points),
        ),
    )

    records: list[dict[str, float | int | str]] = []
    for process, start_label, end_label, states in segments:
        for index, state in enumerate(states):
            label = (
                start_label
                if index == 0
                else end_label if index == points - 1 else ""
            )
            records.append(
                {
                    "cycle": result.mode,
                    "process": process,
                    "point_index": index,
                    "state_label": label,
                    "entropy_kj_per_kg_k": state.entropy_j_per_kg_k / 1000.0,
                    "temperature_k": state.temperature_k,
                    "pressure_kpa": state.pressure_pa / 1000.0,
                }
            )
    return pd.DataFrame.from_records(records, columns=_COLUMNS)


def _adiabatic_guide(
    start: StatePoint,
    end: StatePoint,
    *,
    air: PropertyProvider,
    points: int,
) -> Iterable[StatePoint]:
    pressures = np.geomspace(start.pressure_pa, end.pressure_pa, points)
    entropies = np.linspace(
        start.entropy_j_per_kg_k,
        end.entropy_j_per_kg_k,
        points,
    )
    states: list[StatePoint] = []
    for index, (pressure_pa, entropy) in enumerate(
        zip(pressures, entropies, strict=True)
    ):
        if index == 0:
            states.append(start)
        elif index == points - 1:
            states.append(end)
        else:
            states.append(
                air.state_ps(
                    "",
                    pressure_pa=float(pressure_pa),
                    entropy_j_per_kg_k=float(entropy),
                )
            )
    return states


def _constant_pressure_guide(
    start: StatePoint,
    end: StatePoint,
    *,
    air: PropertyProvider,
    points: int,
) -> Iterable[StatePoint]:
    temperatures = np.linspace(start.temperature_k, end.temperature_k, points)
    states: list[StatePoint] = []
    for index, temperature_k in enumerate(temperatures):
        if index == 0:
            states.append(start)
        elif index == points - 1:
            states.append(end)
        else:
            states.append(
                air.state_tp(
                    "",
                    temperature_k=float(temperature_k),
                    pressure_pa=start.pressure_pa,
                )
            )
    return states
