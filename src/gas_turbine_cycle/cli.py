"""Command-line entry point for the offline Streamlit dashboard."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys


def project_root(variant: str = "full", explicit: str | None = None) -> Path:
    """Resolve a checkout without changing branches or the installed package."""
    root = Path(explicit).expanduser().resolve() if explicit else Path(__file__).resolve().parents[2]
    if variant == "simple" and explicit is None:
        listing = subprocess.run(
            ["git", "worktree", "list", "--porcelain"], cwd=root,
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout
        for block in listing.split("\n\n"):
            lines = block.splitlines()
            if "branch refs/heads/main" in lines:
                root = Path(next(line[9:] for line in lines if line.startswith("worktree ")))
                break
        else:
            raise FileNotFoundError("No main checkout found. Use --project PATH to select the simple checkout.")
    if not (root / "app.py").is_file() or not (root / "src/gas_turbine_cycle").is_dir():
        raise FileNotFoundError(f"Not a gas-turbine project checkout: {root}")
    return root


def launch_environment(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    # Do not inherit another checkout through PYTHONPATH or the editable .pth.
    env["PYTHONPATH"] = str(root / "src")
    env["MPLBACKEND"] = "Agg"
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    return env


def build_streamlit_command(extra_args: Sequence[str] = (), *, root: Path | None = None) -> list[str]:
    """Build the local Streamlit command used by the gtcycle launcher."""

    root = root or project_root()
    app_path = root / "app.py"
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


def main(argv: Sequence[str] | None = None, *, variant: str = "full") -> int:
    """Launch the dashboard and return Streamlit's process exit code."""

    parser = argparse.ArgumentParser(description="Launch an explicitly selected offline dashboard checkout.")
    parser.add_argument("--project", help="Explicit checkout directory")
    parser.add_argument("--simple", action="store_true", help="Use the main worktree")
    parser.add_argument("--doctor", action="store_true", help="Print paths without starting a server")
    options, arguments = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    try:
        root = project_root("simple" if options.simple else variant, options.project)
        env = launch_environment(root)
        env["GTCYCLE_MODEL"] = "simple" if options.simple or variant=="simple" else "full"
        if options.doctor:
            print(json.dumps({"python": sys.executable, "project": str(root),
                              "source": env["PYTHONPATH"], "matplotlib_backend": env["MPLBACKEND"]},
                             indent=2, ensure_ascii=False))
            return 0
        return subprocess.call(build_streamlit_command(arguments, root=root), cwd=root, env=env)
    except KeyboardInterrupt:
        return 130
    except (OSError, subprocess.SubprocessError) as error:
        print(f"Cannot launch dashboard: {error}", file=sys.stderr)
        return 1


def simple_main() -> int:
    return main(variant="simple")


if __name__ == "__main__":
    raise SystemExit(main())
