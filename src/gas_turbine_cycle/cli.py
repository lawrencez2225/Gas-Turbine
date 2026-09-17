"""Launch all three offline models from this single project directory."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

MODELS = ("cycle", "simple", "full")


def project_root() -> Path:
    """Resolve this source tree, without looking for other checkouts."""

    root = Path(__file__).resolve().parents[2]
    if not (root / "app.py").is_file():
        raise FileNotFoundError(
            f"Streamlit application not found: {root / 'app.py'}"
        )
    return root


def launch_environment(root: Path, model: str) -> dict[str, str]:
    """Bind imports to the same directory as the selected application."""

    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; choose from {MODELS}")
    environment = os.environ.copy()
    # Older editable installations must not redirect imports to another tree.
    environment["PYTHONPATH"] = str(root / "src")
    environment["MPLBACKEND"] = "Agg"
    environment["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    environment["GTCYCLE_MODEL"] = model
    return environment


def build_streamlit_command(extra_args: Sequence[str] = ()) -> list[str]:
    """Build Streamlit's command for the single local application."""

    app_path = project_root() / "app.py"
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


def main(
    argv: Sequence[str] | None = None, *, variant: str | None = None
) -> int:
    """Launch one dashboard, optionally selecting its initial model."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=MODELS, help="Initial sidebar model"
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Print paths without starting a server",
    )
    options, arguments = parser.parse_known_args(
        sys.argv[1:] if argv is None else argv
    )
    model = (
        options.model or variant or os.environ.get("GTCYCLE_MODEL", "cycle")
    )
    try:
        root = project_root()
        environment = launch_environment(root, model)
        if options.doctor:
            report = {
                "python": sys.executable,
                "project": str(root),
                "app": str(root / "app.py"),
                "source": environment["PYTHONPATH"],
                "model": model,
                "matplotlib_backend": environment["MPLBACKEND"],
            }
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0
        return subprocess.call(
            build_streamlit_command(arguments), cwd=root, env=environment
        )
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Cannot launch dashboard: {error}", file=sys.stderr)
        return 1


def simple_main() -> int:
    """Compatibility command selecting the simplified engine model."""

    return main(variant="simple")


def full_main() -> int:
    """Compatibility command selecting the complete engine model."""

    return main(variant="full")


if __name__ == "__main__":
    raise SystemExit(main())
