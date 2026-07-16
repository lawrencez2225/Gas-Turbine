"""Command-line entry point for the offline Streamlit dashboard."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import subprocess
import sys


def build_streamlit_command(extra_args: Sequence[str] = ()) -> list[str]:
    """Build the local Streamlit command used by the gtcycle launcher."""

    project_root = Path(__file__).resolve().parents[2]
    app_path = project_root / "app.py"
    if not app_path.is_file():
        raise FileNotFoundError(f"Streamlit application not found: {app_path}")
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.headless",
        "false",
        *extra_args,
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the dashboard and return Streamlit's process exit code."""

    arguments = tuple(sys.argv[1:] if argv is None else argv)
    try:
        return subprocess.call(build_streamlit_command(arguments))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
