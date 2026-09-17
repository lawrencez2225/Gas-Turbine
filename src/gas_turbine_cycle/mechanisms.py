"""Metadata and resolution for locally installed combustion mechanisms."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

HYCHEM_URL = (
    "https://web.stanford.edu/group/haiwanglab/HyChem/"
    "download/cantera/A2NOx_skeletal.cti"
)
HYCHEM_SOURCE_URL = (
    "https://web.stanford.edu/group/haiwanglab/HyChem/"
    "pages/download_cantera.html"
)
HYCHEM_BYTES = 116_044
HYCHEM_SHA256 = (
    "5618ae19b95d7f82a8814ddde5f7f00fcceb8f2f980372f993246efbb76aeeaa"
)
MECHANISM_INSTALL_COMMAND = (
    "conda run -n gas-turbine-cycle python scripts/install_hychem.py"
)


class MechanismMissingError(FileNotFoundError):
    """Raised when the optional, locally cached Jet-A mechanism is absent."""


MechanismChoice: TypeAlias = Literal["hychem-a2-nox", "ndodecane-reitz"]


@dataclass(frozen=True, slots=True)
class ScientificLimits:
    model_output: str
    certification_emissions: bool
    excluded_physics: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MechanismMetadata:
    key: MechanismChoice
    display_name: str
    chemistry_scope: str
    chemistry_model: str
    species_count: int
    cantera_reaction_objects: int
    supports_nox: bool
    is_jet_a_hychem: bool
    includes_ntc_low_temperature_chemistry: bool
    official_source_url: str | None
    citation: str | None
    scientific_limits: ScientificLimits


SCIENTIFIC_LIMITS = ScientificLimits(
    model_output="homogeneous-reactor, mechanism-level trend",
    certification_emissions=False,
    excluded_physics=(
        "spray/atomization",
        "droplet evaporation",
        "spatial mixing",
        "combustor/flame-tube flow field",
        "wall heat transfer",
    ),
)

_MECHANISM_METADATA: dict[MechanismChoice, MechanismMetadata] = {
    "hychem-a2-nox": MechanismMetadata(
        key="hychem-a2-nox",
        display_name="Stanford HyChem A2 / POSF10325",
        chemistry_scope="high-temperature gas-phase chemistry",
        chemistry_model="HyChem v2 plus Glarborg NOx chemistry",
        species_count=71,
        cantera_reaction_objects=538,
        supports_nox=True,
        is_jet_a_hychem=True,
        includes_ntc_low_temperature_chemistry=False,
        official_source_url=HYCHEM_SOURCE_URL,
        citation=(
            "C. Saggese et al., A physics-based approach to modeling real-fuel"
            " combustion chemistry - V. NOx formation from a typical Jet A,"
            " Combustion and Flame 212 (2020) 270-278."
        ),
        scientific_limits=SCIENTIFIC_LIMITS,
    ),
    "ndodecane-reitz": MechanismMetadata(
        key="ndodecane-reitz",
        display_name="nDodecane-Reitz",
        chemistry_scope="Cantera built-in gas-phase chemistry",
        chemistry_model="nDodecane-Reitz; no NOx chemistry; not Jet-A HyChem",
        species_count=100,
        cantera_reaction_objects=432,
        supports_nox=False,
        is_jet_a_hychem=False,
        includes_ntc_low_temperature_chemistry=True,
        official_source_url=None,
        citation=None,
        scientific_limits=SCIENTIFIC_LIMITS,
    ),
}


def mechanism_metadata(choice: MechanismChoice) -> MechanismMetadata:
    """Return immutable provenance and scientific-limit metadata."""

    try:
        return _MECHANISM_METADATA[choice]
    except KeyError as error:
        raise ValueError(
            f"unknown combustion mechanism: {choice!r}"
        ) from error


def mechanism_metadata_payload(choice: MechanismChoice) -> dict[str, object]:
    """Return selected mechanism metadata as a strict-JSON-ready payload."""

    metadata = mechanism_metadata(choice)
    limits = metadata.scientific_limits
    return {
        "key": metadata.key,
        "display_name": metadata.display_name,
        "chemistry_scope": metadata.chemistry_scope,
        "chemistry_model": metadata.chemistry_model,
        "species_count": metadata.species_count,
        "cantera_reaction_objects": metadata.cantera_reaction_objects,
        "supports_nox": metadata.supports_nox,
        "is_jet_a_hychem": metadata.is_jet_a_hychem,
        "includes_ntc_low_temperature_chemistry": (
            metadata.includes_ntc_low_temperature_chemistry
        ),
        "official_source_url": metadata.official_source_url,
        "citation": metadata.citation,
        "scientific_limits": {
            "model_output": limits.model_output,
            "certification_emissions": limits.certification_emissions,
            "excluded_physics": list(limits.excluded_physics),
        },
    }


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
    choice: MechanismChoice = "hychem-a2-nox",
    *,
    project_root: Path | None = None,
) -> MechanismSpec:
    metadata = mechanism_metadata(choice)
    if choice == "ndodecane-reitz":
        return MechanismSpec(
            "ndodecane-reitz",
            "nDodecane_Reitz.yaml",
            "nDodecane_IG",
            "c12h26",
            "o2",
            "n2",
            metadata.supports_nox,
            metadata.species_count,
            metadata.cantera_reaction_objects,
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
        metadata.supports_nox,
        metadata.species_count,
        metadata.cantera_reaction_objects,
    )
