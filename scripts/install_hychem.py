"""Install the verified HyChem Jet-A mechanism into the local cache."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import cantera as ct

from gas_turbine_cycle.mechanisms import (
    HYCHEM_BYTES,
    HYCHEM_SHA256,
    HYCHEM_URL,
    default_mechanism_directory,
)


def verify_payload(payload: bytes) -> None:
    if len(payload) != HYCHEM_BYTES:
        raise ValueError(f"unexpected byte count: {len(payload)}")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != HYCHEM_SHA256:
        raise ValueError(f"unexpected SHA-256: {digest}")


def convert_cti(cti_path: Path, yaml_path: Path) -> None:
    from cantera.cti2yaml import convert

    convert(
        filename=str(cti_path),
        output_name=str(yaml_path),
        encoding="utf-8",
    )


def validate_yaml(yaml_path: Path) -> tuple[int, int]:
    gas = ct.Solution(str(yaml_path), transport_model=None)
    if gas.n_species != 71 or gas.n_reactions != 538:
        raise ValueError(
            f"unexpected mechanism size: {gas.n_species}/{gas.n_reactions}"
        )
    required = {"POSF10325", "NO", "NO2", "N2O"}
    if not required.issubset(gas.species_names):
        raise ValueError("required Jet-A/NOx species are missing")
    return gas.n_species, gas.n_reactions


def fetch_payload() -> bytes:
    with urlopen(HYCHEM_URL, timeout=60) as response:
        return response.read()


def install_hychem(project_root: Path | None = None) -> Path:
    mechanism_directory = default_mechanism_directory(project_root)
    final_cti = mechanism_directory / "A2NOx_skeletal.cti"
    final_yaml = mechanism_directory / "A2NOx_skeletal.yaml"

    if final_yaml.is_file():
        try:
            validate_yaml(final_yaml)
        except (OSError, ValueError, ct.CanteraError):
            pass
        else:
            return final_yaml

    mechanism_directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        dir=mechanism_directory.parent, prefix="hychem-"
    ) as temp_dir:
        temporary_cti = Path(temp_dir) / final_cti.name
        temporary_yaml = Path(temp_dir) / final_yaml.name
        payload = fetch_payload()
        verify_payload(payload)
        temporary_cti.write_bytes(payload)
        convert_cti(temporary_cti, temporary_yaml)
        validate_yaml(temporary_yaml)
        temporary_cti.replace(final_cti)
        temporary_yaml.replace(final_yaml)

    return final_yaml


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    arguments = parser.parse_args(argv)
    final_yaml = default_mechanism_directory() / "A2NOx_skeletal.yaml"
    if arguments.verify_only:
        species, reactions = validate_yaml(final_yaml)
        print(f"{final_yaml}: {species} species, {reactions} reactions")
        return 0

    final_yaml = install_hychem()
    species, reactions = validate_yaml(final_yaml)
    print(f"{final_yaml}: {species} species, {reactions} reactions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
