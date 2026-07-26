"""Tests for in-memory publication figure and CSV exports."""

from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from PIL import Image

from gas_turbine_cycle.exports import csv_bytes, figure_bytes, json_bytes
from gas_turbine_cycle.turbofan import solve_turbofan
from gas_turbine_cycle.turbofan_figures import matplotlib_station_conditions
from gas_turbine_cycle.turbofan_models import TurbofanInputs
from tests.turbofan_fakes import ConstantIdealGasBackend, StubCombustionBackend


@pytest.fixture
def simple_figure():
    figure, axis = plt.subplots()
    axis.plot([0.0, 1.0], [0.0, 1.0])
    yield figure
    plt.close(figure)


@pytest.mark.parametrize(
    ("fmt", "signature"),
    (("png", b"\x89PNG"), ("pdf", b"%PDF"), ("svg", b"<?xml")),
)
def test_figure_bytes_supports_publication_formats(simple_figure, fmt, signature) -> None:
    payload = figure_bytes(simple_figure, fmt, dpi=300)

    assert isinstance(payload, bytes)
    assert payload.startswith(signature)
    assert len(payload) > 100


def test_figure_bytes_rejects_unknown_format(simple_figure) -> None:
    with pytest.raises(ValueError, match="format"):
        figure_bytes(simple_figure, "jpg")


def test_png_export_defaults_to_600_dpi(simple_figure) -> None:
    payload = figure_bytes(simple_figure, "png")

    with Image.open(BytesIO(payload)) as image:
        horizontal_dpi, vertical_dpi = image.info["dpi"]

    assert horizontal_dpi == pytest.approx(600.0, rel=0.01)
    assert vertical_dpi == pytest.approx(600.0, rel=0.01)


def test_figure_metadata_uses_neutral_project_creator() -> None:
    recorded: dict[str, object] = {}

    class RecordingFigure:
        def savefig(self, _buffer, **kwargs):
            recorded.update(kwargs)

    figure_bytes(RecordingFigure(), "png")

    assert recorded["metadata"] == {
        "Creator": "Gas Turbine Cycle research dashboard"
    }


def test_csv_bytes_is_excel_friendly_utf8_with_no_index() -> None:
    frame = pd.DataFrame({"\u72b6\u6001": ["1", "2"], "temperature_K": [288.15, 600.0]})

    payload = csv_bytes(frame)

    assert payload.startswith(b"\xef\xbb\xbf")
    text = payload.decode("utf-8-sig")
    assert text.splitlines()[0] == "\u72b6\u6001,temperature_K"
    assert not text.splitlines()[0].startswith(",")

def test_json_bytes_is_deterministic_utf8_and_rejects_nan() -> None:
    payload = json_bytes({"\u6a21\u578b": "\u53cc\u8f6c\u5b50\u5206\u6392\u6da1\u6247", "OPR": 30.0})
    text = payload.decode("utf-8")

    assert '"\u6a21\u578b": "\u53cc\u8f6c\u5b50\u5206\u6392\u6da1\u6247"' in text
    assert text.index('"OPR"') < text.index('"\u6a21\u578b"')
    with pytest.raises(ValueError):
        json_bytes({"invalid": float("nan")})
    with pytest.raises(TypeError, match="mapping"):
        json_bytes(["not", "a", "mapping"])


def test_turbofan_paper_figure_exports_at_600_dpi() -> None:
    result = solve_turbofan(
        TurbofanInputs(),
        air_properties=ConstantIdealGasBackend(),
        combustion=StubCombustionBackend(
            gas=ConstantIdealGasBackend(cp_j_per_kg_k=1_150.0, gamma=1.33)
        ),
    )
    figure = matplotlib_station_conditions(result)

    try:
        payload = figure_bytes(figure, "png")
        with Image.open(BytesIO(payload)) as image:
            horizontal_dpi, vertical_dpi = image.info["dpi"]
            assert image.width > 4_000
    finally:
        plt.close(figure)

    assert horizontal_dpi == pytest.approx(600.0, rel=0.01)
    assert vertical_dpi == pytest.approx(600.0, rel=0.01)
