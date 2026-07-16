"""Tests for in-memory publication figure and CSV exports."""

from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from PIL import Image

from gas_turbine_cycle.exports import csv_bytes, figure_bytes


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


def test_csv_bytes_is_excel_friendly_utf8_with_no_index() -> None:
    frame = pd.DataFrame({"\u72b6\u6001": ["1", "2"], "temperature_K": [288.15, 600.0]})

    payload = csv_bytes(frame)

    assert payload.startswith(b"\xef\xbb\xbf")
    text = payload.decode("utf-8-sig")
    assert text.splitlines()[0] == "\u72b6\u6001,temperature_K"
    assert not text.splitlines()[0].startswith(",")
