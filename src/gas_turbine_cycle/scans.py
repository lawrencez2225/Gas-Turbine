"""Bounded scans, cancellation and version-bound JSON checkpoints."""

import json
import math
import multiprocessing
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter, sleep
from uuid import uuid4

import numpy as np

from .cases import (
    ROOT,
    dependency_versions,
    mechanism_fingerprint,
    source_fingerprint,
)
from .turbofan_models import TurbofanInputs, TurbofanMapData

AXES = {
    "bpr_fpr": ("fan_pressure_ratio", 1.01, 2.2, "bypass_ratio", 0.0, 20.0),
    "opr_tit": (
        "overall_pressure_ratio",
        2.0,
        60.0,
        "turbine_inlet_temperature_k",
        1000.0,
        1800.0,
    ),
    "altitude_mach": ("flight_mach", 0.0, 0.9, "altitude_m", 0.0, 15000.0),
}


@dataclass(frozen=True)
class ScanSpec:
    inputs: TurbofanInputs
    mechanism: str
    kind: str
    x_name: str
    y_name: str
    x_values: tuple[float, ...]
    y_values: tuple[float, ...]
    model_fingerprint: str

    @property
    def total(self):
        return len(self.x_values) * len(self.y_values)

    @property
    def signature(self):
        return sha256(
            json.dumps(asdict(self), sort_keys=True, allow_nan=False).encode()
        ).hexdigest()


def make_spec(inputs, mechanism, kind, resolution):
    if (
        kind not in AXES
        or type(resolution) is not int
        or resolution not in (21, 31, 41, 61)
    ):
        raise ValueError("Unsupported scan grid")
    xn, xlo, xhi, yn, ylo, yhi = AXES[kind]
    fingerprint = {
        "source": source_fingerprint(),
        "mechanism": mechanism_fingerprint(mechanism),
        "dependencies": dependency_versions(),
    }
    return ScanSpec(
        (
            replace(inputs, ambient_mode="isa")
            if kind == "altitude_mach"
            else inputs
        ),
        mechanism,
        kind,
        xn,
        yn,
        tuple(np.linspace(xlo, xhi, resolution)),
        tuple(np.linspace(ylo, yhi, resolution)),
        sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest(),
    )


_WORKER_BACKEND = None


def _new_backend(mechanism):
    from .combustion import CanteraCombustionBackend
    from .mechanisms import resolve_mechanism

    return CanteraCombustionBackend(resolve_mechanism(mechanism))


def _worker_init(mechanism):
    global _WORKER_BACKEND
    _WORKER_BACKEND = _new_backend(mechanism)


def _solve_batch(spec, indices, backend=None):
    from .turbofan import solve_turbofan

    backend = backend if backend is not None else _WORKER_BACKEND
    rows = []
    for index in indices:
        start = perf_counter()
        row, col = divmod(index, len(spec.x_values))
        inputs = replace(
            spec.inputs,
            **{
                spec.x_name: float(spec.x_values[col]),
                spec.y_name: float(spec.y_values[row]),
            },
        )
        result = solve_turbofan(inputs, combustion=backend)
        rows.append(
            {
                "index": index,
                "valid": result.valid,
                "issues": list(result.issues),
                "net_thrust_kn": (
                    result.thrust.net_thrust_n / 1000 if result.valid else None
                ),
                "specific_thrust_n_per_kg_s": (
                    result.metrics.specific_thrust_n_per_kg_s
                    if result.valid
                    else None
                ),
                "tsfc_kg_per_kn_h": (
                    result.metrics.tsfc_kg_per_kn_h if result.valid else None
                ),
                "seconds": perf_counter() - start,
            }
        )
    return rows


def load_checkpoint(path: Path, spec: ScanSpec):
    if not path.exists():
        return {}
    if path.stat().st_size > 10_000_000:
        raise ValueError("Checkpoint is too large")
    try:
        data = json.loads(path.read_text("utf-8"))
        if (
            data["schema"] != 1
            or data["signature"] != spec.signature
            or data["total"] != spec.total
        ):
            raise ValueError("Checkpoint does not match this model and case")
        rows = {}
        for row in data["rows"]:
            index = row["index"]
            if (
                type(index) is not int
                or not 0 <= index < spec.total
                or index in rows
                or type(row["valid"]) is not bool
            ):
                raise ValueError("Invalid checkpoint point")
            if not isinstance(row["issues"], list) or not all(
                isinstance(x, str) for x in row["issues"]
            ):
                raise ValueError("Invalid checkpoint issues")
            for key in (
                "net_thrust_kn",
                "specific_thrust_n_per_kg_s",
                "tsfc_kg_per_kn_h",
            ):
                value = row[key]
                if row["valid"] and (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError("Invalid checkpoint metric")
                if not row["valid"] and value is not None:
                    raise ValueError("Invalid points cannot contain metrics")
            if (
                not isinstance(row["seconds"], (int, float))
                or not math.isfinite(row["seconds"])
                or row["seconds"] < 0
            ):
                raise ValueError("Invalid checkpoint timing")
            rows[index] = row
        return rows
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("Malformed checkpoint") from error


class ScanJob:
    def __init__(
        self, spec: ScanSpec, *, workers=1, directory=None, resume=True
    ):
        if type(workers) is not int or not 1 <= workers <= 4:
            raise ValueError("Use 1-4 workers")
        self.spec, self.workers = spec, workers
        self.path = Path(directory or ROOT / ".local/scans") / (
            spec.signature + ".json"
        )
        self._lock, self._cancel = Lock(), Event()
        self._rows = load_checkpoint(self.path, spec) if resume else {}
        self.status, self.error = "ready", None
        self.elapsed_s = 0.0
        self.resumed_points = len(self._rows)
        self._thread = None

    def start(self):
        if self._thread is not None:
            raise RuntimeError("A scan job can only start once")
        self.status = "running"
        self._thread = Thread(
            target=self._run, name="turbofan-scan", daemon=True
        )
        self._thread.start()
        return self

    def cancel(self):
        self._cancel.set()

    def snapshot(self):
        with self._lock:
            return {
                "status": self.status,
                "error": self.error,
                "elapsed_s": self.elapsed_s,
                "rows": [dict(self._rows[k]) for k in sorted(self._rows)],
                "total": self.spec.total,
                "resumed_points": self.resumed_points,
                "workers": self.workers,
            }

    def _record(self, rows):
        with self._lock:
            self._rows.update((row["index"], row) for row in rows)
            data = {
                "schema": 1,
                "signature": self.spec.signature,
                "total": self.spec.total,
                "spec": asdict(self.spec),
                "rows": list(self._rows.values()),
            }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temp.write_text(
                json.dumps(data, allow_nan=False), encoding="utf-8"
            )
            # Windows indexers/watchers can briefly hold the old file without
            # delete sharing. Retry atomically; never truncate the old
            # checkpoint.
            for attempt in range(6):
                try:
                    temp.replace(self.path)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    sleep(0.05 * (attempt + 1))
        finally:
            temp.unlink(missing_ok=True)

    def _run(self):
        start = perf_counter()
        try:
            remaining = [
                i for i in range(self.spec.total) if i not in self._rows
            ]
            # At most four points per batch keeps cancellation latency
            # bounded by the running chemical solves, not an entire grid row.
            batches = iter(
                [remaining[i : i + 4] for i in range(0, len(remaining), 4)]
            )
            if self.workers == 1:
                backend = (
                    _new_backend(self.spec.mechanism) if remaining else None
                )
                for batch in batches:
                    if self._cancel.is_set():
                        break
                    self._record(_solve_batch(self.spec, batch, backend))
                    self.elapsed_s = perf_counter() - start
            elif remaining:
                with ProcessPoolExecutor(
                    max_workers=self.workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_worker_init,
                    initargs=(self.spec.mechanism,),
                ) as pool:
                    pending = set()
                    exhausted = False
                    while pending or not exhausted:
                        while (
                            not exhausted
                            and not self._cancel.is_set()
                            and len(pending) < self.workers
                        ):
                            batch = next(batches, None)
                            if batch is None:
                                exhausted = True
                            else:
                                pending.add(
                                    pool.submit(_solve_batch, self.spec, batch)
                                )
                        if self._cancel.is_set():
                            exhausted = True
                        if not pending:
                            break
                        done, pending = wait(
                            pending, timeout=0.2, return_when=FIRST_COMPLETED
                        )
                        for future in done:
                            self._record(future.result())
                        self.elapsed_s = perf_counter() - start
            self.status = (
                "complete"
                if len(self._rows) == self.spec.total
                else "cancelled"
            )
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            self.status = "failed"
        finally:
            self.elapsed_s = perf_counter() - start

    def result(self):
        snapshot = self.snapshot()
        if len(snapshot["rows"]) != self.spec.total:
            raise ValueError("Incomplete grids are not publication results")
        shape = (len(self.spec.y_values), len(self.spec.x_values))
        metrics = {
            key: np.full(shape, np.nan)
            for key in (
                "net_thrust_kn",
                "specific_thrust_n_per_kg_s",
                "tsfc_kg_per_kn_h",
            )
        }
        valid = np.zeros(shape, dtype=bool)
        issues = [()] * self.spec.total
        counts = Counter()
        for row in snapshot["rows"]:
            r, c = divmod(row["index"], len(self.spec.x_values))
            valid[r, c] = row["valid"]
            issues[row["index"]] = tuple(row["issues"])
            counts.update(row["issues"])
            if row["valid"]:
                for key in metrics:
                    metrics[key][r, c] = row[key]
        return TurbofanMapData(
            self.spec.kind,
            self.spec.x_name,
            self.spec.y_name,
            self.spec.x_values,
            self.spec.y_values,
            **metrics,
            valid_mask=valid,
            issue_counts=tuple(sorted(counts.items())),
            point_issues=tuple(issues),
        )


_JOBS = {}
_JOBS_LOCK = Lock()


def start_scan(spec, *, workers=1, resume=True):
    """Do not launch duplicate worker pools for the same in-process case."""
    with _JOBS_LOCK:
        existing = _JOBS.get(spec.signature)
        if existing is not None and existing.status == "running":
            return existing
        for key, job in list(_JOBS.items()):
            if job.status != "running":
                del _JOBS[key]
        job = ScanJob(spec, workers=workers, resume=resume).start()
        _JOBS[spec.signature] = job
        return job
