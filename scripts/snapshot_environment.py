"""Capture installed package versions without local paths or credentials."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

from gas_turbine_cycle.cases import dependency_versions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conda-exe", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    explicit = subprocess.check_output(
        [args.conda_exe, "list", "--explicit", "--prefix", sys.prefix],
        text=True,
    )
    lines = []
    for line in explicit.splitlines():
        if line.startswith("#") or not line.strip() or line == "@EXPLICIT":
            lines.append(line)
            continue
        url = urlparse(line)
        if (
            url.scheme != "https"
            or url.hostname not in ("conda.anaconda.org", "repo.anaconda.com")
            or url.username
            or url.password
            or url.query
            or "/t/" in url.path
        ):
            raise ValueError(
                "Unrecognized or credential-bearing package URL; no snapshot"
                " written"
            )
        lines.append(line)
    packages = json.loads(
        subprocess.check_output(
            [args.conda_exe, "list", "--json", "--prefix", sys.prefix],
            text=True,
        )
    )
    pip_lines = []
    for package in packages:
        if (
            package.get("channel") == "pypi"
            and package["name"] != "gas-turbine-cycle"
        ):
            if not re.fullmatch(
                r"[A-Za-z0-9_.-]+", package["name"]
            ) or not re.fullmatch(r"[A-Za-z0-9_.+!-]+", package["version"]):
                raise ValueError("Invalid package identifier")
            pip_lines.append(f"{package['name']}=={package['version']}")
    output = root / "dependencies"
    output.mkdir(exist_ok=True)
    (output / "conda-win-64.lock").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (output / "tested-versions.json").write_text(
        json.dumps(dependency_versions(), indent=2) + "\n", encoding="utf-8"
    )
    (output / "pip-win-64.lock").write_text(
        "\n".join(sorted(pip_lines)) + "\n", encoding="utf-8"
    )
    print("Saved public package URLs and version snapshot in dependencies/.")


if __name__ == "__main__":
    main()
