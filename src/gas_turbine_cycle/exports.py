"""In-memory export helpers for publication figures and research tables."""

from __future__ import annotations

from io import BytesIO

import pandas as pd
from matplotlib.figure import Figure


_SUPPORTED_FIGURE_FORMATS = frozenset({"png", "svg", "pdf"})


def figure_bytes(figure: Figure, fmt: str, dpi: int = 600) -> bytes:
    """Serialize a Matplotlib figure without writing to the filesystem."""

    normalized_format = fmt.lower().lstrip(".")
    if normalized_format not in _SUPPORTED_FIGURE_FORMATS:
        supported = ", ".join(sorted(_SUPPORTED_FIGURE_FORMATS))
        raise ValueError(
            f"unsupported figure format {fmt!r}; expected one of: {supported}"
        )
    buffer = BytesIO()
    figure.savefig(
        buffer,
        format=normalized_format,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Creator": "Variable-property Brayton-cycle dashboard"},
    )
    return buffer.getvalue()


def csv_bytes(data: pd.DataFrame) -> bytes:
    """Serialize a table as UTF-8 with BOM for reliable Excel opening."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("csv export data must be a pandas DataFrame")
    return data.to_csv(index=False).encode("utf-8-sig")
