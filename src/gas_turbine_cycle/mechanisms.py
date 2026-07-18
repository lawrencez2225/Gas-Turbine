"""Metadata and resolution for locally installed combustion mechanisms."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


HYCHEM_URL = (
    "https://web.stanford.edu/group/haiwanglab/HyChem/"
    "download/cantera/A2NOx_skeletal.cti"
)
HYCHEM_BYTES = 116_044
HYCHEM_SHA256 = (
    "5618ae19b95d7f82a8814ddde5f7f00f"
    "cceb8f2f980372f993246efbb76aeeaa"
)
MECHANISM_INSTALL_COMMAND = (
    "conda run -n gas-turbine-cycle "
    "python scripts/install_hychem.py"
)


class MechanismMissingError(FileNotFoundError):
    """Raised when the optional, locally cached Jet-A mechanism is absent."""


@dataclass(frozen=True, slots=True)
class MechanismSpec:
    key: str
    input_file: str
    phase_name: str | None
    fuel_species: str
    oxygen_species: str
    nitrogen_species: str
    supports_nox: bool
    expected_species: int
    expected_reactions: int | None


def default_mechanism_directory(project_root: Path | None = None) -> Path:
    root = project_root or Path(__file__).resolve().parents[2]
    return root / ".local" / "mechanisms"


def resolve_mechanism(
    choice: Literal["hychem-a2-nox", "ndodecane-reitz"] = "hychem-a2-nox",
    *,
    project_root: Path | None = None,
) -> MechanismSpec:
    if choice == "ndodecane-reitz":
        return MechanismSpec(
            "ndodecane-reitz",
            "nDodecane_Reitz.yaml",
            "nDodecane_IG",
            "c12h26",
            "o2",
            "n2",
            False,
            100,
            432,
        )

    path = default_mechanism_directory(project_root) / "A2NOx_skeletal.yaml"
    if not path.is_file():
        raise MechanismMissingError(
            f"Jet-A mechanism missing. Run: {MECHANISM_INSTALL_COMMAND}"
        )
    return MechanismSpec(
        "hychem-a2-nox",
        str(path),
        None,
        "POSF10325",
        "O2",
        "N2",
        True,
        71,
        538,
    )
