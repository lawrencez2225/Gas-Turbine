"""Versioned, inert JSON cases and privacy-preserving run provenance."""

import json
import platform
import subprocess
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
from math import isfinite
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .mechanisms import resolve_mechanism
from .turbofan_models import TurbofanInputs

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = (
    "numpy",
    "pandas",
    "streamlit",
    "plotly",
    "matplotlib",
    "cantera",
    "CoolProp",
    "pytest",
)
MECHANISMS = ("hychem-a2-nox", "ndodecane-reitz")
MAP_KINDS = ("bpr_fpr", "opr_tit", "altitude_mach")
BOUNDS = {
    "altitude_m": (0, 15000),
    "flight_mach": (0, 0.9),
    "manual_ambient_temperature_k": (180, 330),
    "manual_ambient_pressure_pa": (10000, 120000),
    "core_air_mass_flow_kg_s": (5, 200),
    "bypass_ratio": (0, 20),
    "fan_pressure_ratio": (1.01, 2.2),
    "overall_pressure_ratio": (2, 60),
    "turbine_inlet_temperature_k": (1000, 1800),
    "fuel_temperature_k": (200, 500),
    "fuel_lhv_j_per_kg": (1e6, 1e8),
}
for _name in (
    "fan_efficiency",
    "hpc_efficiency",
    "hpt_efficiency",
    "lpt_efficiency",
):
    BOUNDS[_name] = (0.70, 1)
for _name in (
    "high_spool_mechanical_efficiency",
    "low_spool_mechanical_efficiency",
):
    BOUNDS[_name] = (0.95, 1)
for _name in (
    "inlet_pressure_recovery",
    "combustor_pressure_recovery",
    "core_duct_pressure_recovery",
    "bypass_duct_pressure_recovery",
    "core_nozzle_efficiency",
    "bypass_nozzle_efficiency",
):
    BOUNDS[_name] = (0.85, 1)
BOUNDS["combustion_efficiency"] = (0.90, 1)


@dataclass(frozen=True)
class StudySettings:
    map_kind: str = "bpr_fpr"
    resolution: int = 31
    primary_phi: float = 0.8
    residence_time_ms: float = 2.0


@dataclass(frozen=True)
class ResearchCase:
    label: str
    inputs: TurbofanInputs
    mechanism: str
    study: StudySettings = StudySettings()


def _number(value, name, lower, upper):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
    ):
        raise ValueError(f"{name}: expected a finite number")
    if not lower <= value <= upper:
        raise ValueError(f"{name}: expected [{lower}, {upper}]")
    return float(value)


def parse_case(raw: bytes | str) -> tuple[ResearchCase, dict]:
    if len(raw) > 256_000:
        raise ValueError("Case is larger than 256 kB")
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeError) as error:
        raise ValueError("Invalid UTF-8 JSON case") from error
    expected = {
        "schema",
        "schema_version",
        "label",
        "inputs",
        "mechanism",
        "study",
        "provenance",
    }
    if not isinstance(payload, dict) or set(payload) != expected:
        raise ValueError(
            "Not a research-case file; use the versioned case JSON export"
        )
    if (
        payload["schema"] != "gas-turbine-case"
        or type(payload["schema_version"]) is not int
        or payload["schema_version"] != 1
    ):
        raise ValueError("Unsupported case schema version")
    label = payload["label"]
    if not isinstance(label, str) or not 1 <= len(label.strip()) <= 100:
        raise ValueError("Case name must contain 1-100 characters")
    if payload["mechanism"] not in MECHANISMS:
        raise ValueError("Unsupported combustion mechanism")
    data = payload["inputs"]
    if not isinstance(data, dict) or set(data) != {
        f.name for f in fields(TurbofanInputs)
    }:
        raise ValueError(
            "Case must contain exactly the supported input fields"
        )
    if data["ambient_mode"] not in ("isa", "manual"):
        raise ValueError("Unsupported atmosphere mode")
    inputs = {
        name: _number(data[name], name, *limits)
        for name, limits in BOUNDS.items()
    }
    inputs["ambient_mode"] = data["ambient_mode"]
    if inputs["overall_pressure_ratio"] <= inputs["fan_pressure_ratio"]:
        raise ValueError("OPR must exceed FPR")
    if not inputs["turbine_inlet_temperature_k"].is_integer():
        raise ValueError(
            "TIT must be an integer temperature for this dashboard"
        )
    study = payload["study"]
    if not isinstance(study, dict) or set(study) != {
        f.name for f in fields(StudySettings)
    }:
        raise ValueError("Unsupported study settings")
    if (
        study["map_kind"] not in MAP_KINDS
        or type(study["resolution"]) is not int
        or study["resolution"] not in (21, 31, 41, 61)
    ):
        raise ValueError("Unsupported map kind or resolution")
    phi = _number(study["primary_phi"], "primary_phi", 0.5, 1.2)
    tau = _number(study["residence_time_ms"], "residence_time_ms", 0.1, 50.0)
    if not isinstance(payload["provenance"], dict):
        raise ValueError("Invalid provenance record")
    return (
        ResearchCase(
            label.strip(),
            TurbofanInputs(**inputs),
            payload["mechanism"],
            StudySettings(study["map_kind"], study["resolution"], phi, tau),
        ),
        payload["provenance"],
    )


def dependency_versions():
    versions = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def source_fingerprint(root: Path = ROOT):
    digest = sha256()
    paths = sorted((root / "src/gas_turbine_cycle").glob("*.py"))
    paths += [
        root / "app.py",
        root / "environment.yml",
        root / "pyproject.toml",
    ]
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def mechanism_fingerprint(choice: str):
    import cantera as ct

    spec = resolve_mechanism(choice)
    path = Path(spec.input_file)
    if not path.is_file():
        path = next(
            (
                Path(d) / spec.input_file
                for d in ct.get_data_directories()
                if (Path(d) / spec.input_file).is_file()
            ),
            None,
        )
    if path is None:
        raise FileNotFoundError(f"Cannot fingerprint mechanism: {choice}")
    return {
        "key": choice,
        "file": path.name,
        "phase": spec.phase_name,
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }


def provenance(choice: str):
    def git(*args):
        try:
            return subprocess.run(
                ["git", *args],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain")
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git("rev-parse", "HEAD"),
        "working_tree_dirty": None if status is None else bool(status),
        "source_sha256": source_fingerprint(),
        "dependencies": dependency_versions(),
        "platform": platform.system(),
        "mechanism": mechanism_fingerprint(choice),
        "model_scope": (
            "steady design-point, no component maps; not measured-engine"
            " validation"
        ),
    }


def case_bytes(case: ResearchCase, record: dict | None = None):
    data = {
        "schema": "gas-turbine-case",
        "schema_version": 1,
        **asdict(case),
        "provenance": provenance(case.mechanism) if record is None else record,
    }
    raw = json.dumps(
        data, ensure_ascii=False, allow_nan=False, indent=2
    ).encode("utf-8")
    parse_case(
        raw
    )  # Export and import must agree on the schema and study bounds.
    return raw


def bundle_bytes(
    case_json: bytes,
    tables: dict[str, bytes],
    figures: dict[str, bytes] | None = None,
):
    data = BytesIO()
    with ZipFile(data, "w", ZIP_DEFLATED) as archive:
        archive.writestr("case.json", case_json)
        for name, content in {**tables, **(figures or {})}.items():
            if Path(name).name != name or "/" in name or "\\" in name:
                raise ValueError("Archive entries must be plain filenames")
            archive.writestr(name, content)
    return data.getvalue()
