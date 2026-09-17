"""Tests for precomputed T-s process-path data."""

import numpy as np
import pytest

from gas_turbine_cycle.cycle import solve_cycle
from gas_turbine_cycle.models import CycleInputs
from gas_turbine_cycle.paths import process_paths


@pytest.mark.parametrize("ideal", [False, True])
def test_process_paths_join_all_four_cycle_states(ideal: bool) -> None:
    result = solve_cycle(CycleInputs(), ideal=ideal)

    frame = process_paths(result, points=12)

    assert tuple(frame["process"].drop_duplicates()) == (
        "1-2",
        "2-3",
        "3-4",
        "4-1",
    )
    assert len(frame) == 48
    assert np.isfinite(
        frame[
            ["entropy_kj_per_kg_k", "temperature_k", "pressure_kpa"]
        ].to_numpy()
    ).all()
    for process, start_label, end_label in (
        ("1-2", "1", "2"),
        ("2-3", "2", "3"),
        ("3-4", "3", "4"),
        ("4-1", "4", "1"),
    ):
        segment = frame.loc[frame["process"] == process]
        start = result.state(start_label)
        end = result.state(end_label)
        assert segment.iloc[0]["temperature_k"] == pytest.approx(
            start.temperature_k, rel=1e-7
        )
        assert segment.iloc[-1]["temperature_k"] == pytest.approx(
            end.temperature_k, rel=1e-7
        )
        assert segment.iloc[0]["entropy_kj_per_kg_k"] == pytest.approx(
            start.entropy_j_per_kg_k / 1000.0, abs=1e-7
        )
        assert segment.iloc[-1]["entropy_kj_per_kg_k"] == pytest.approx(
            end.entropy_j_per_kg_k / 1000.0, abs=1e-7
        )


def test_actual_adiabatic_paths_show_entropy_generation() -> None:
    frame = process_paths(solve_cycle(CycleInputs()), points=10)

    for process in ("1-2", "3-4"):
        segment = frame.loc[frame["process"] == process, "entropy_kj_per_kg_k"]
        assert segment.iloc[-1] > segment.iloc[0]
