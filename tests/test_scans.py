import json
from dataclasses import replace

import pytest

from gas_turbine_cycle.scans import ScanJob, ScanSpec, load_checkpoint
from gas_turbine_cycle.turbofan_models import TurbofanInputs
from gas_turbine_cycle.turbofan_ui import map_table


def spec():
    return ScanSpec(
        TurbofanInputs(),
        "ndodecane-reitz",
        "bpr_fpr",
        "fan_pressure_ratio",
        "bypass_ratio",
        (1.1, 1.5, 2.0),
        (0.0, 4.0, 8.0),
        "test-model",
    )


def fake_batch(spec, indices, backend=None):
    return [
        {
            "index": i,
            "valid": i != 1,
            "issues": ["TEST_INVALID"] if i == 1 else [],
            "net_thrust_kn": None if i == 1 else 10.0 + i,
            "specific_thrust_n_per_kg_s": None if i == 1 else 100.0,
            "tsfc_kg_per_kn_h": None if i == 1 else 20.0,
            "seconds": 0.01,
        }
        for i in indices
    ]


def test_cancel_checkpoint_resume_and_point_issues(tmp_path, monkeypatch):
    monkeypatch.setattr("gas_turbine_cycle.scans._new_backend", lambda m: None)
    first = ScanJob(spec(), directory=tmp_path)

    def cancel_batch(s, indices, backend=None):
        first.cancel()
        return fake_batch(s, indices, backend)

    monkeypatch.setattr("gas_turbine_cycle.scans._solve_batch", cancel_batch)
    first.start()._thread.join(10)
    assert first.status == "cancelled"
    assert len(first.snapshot()["rows"]) == 4
    with pytest.raises(ValueError, match="Incomplete"):
        first.result()
    monkeypatch.setattr("gas_turbine_cycle.scans._solve_batch", fake_batch)
    resumed = ScanJob(spec(), directory=tmp_path).start()
    resumed._thread.join(10)
    assert resumed.status == "complete"
    assert resumed.resumed_points == 4
    assert len(resumed.snapshot()["rows"]) == 9
    result = resumed.result()
    assert dict(result.issue_counts) == {"TEST_INVALID": 1}
    frame = map_table(result)
    assert frame.loc[1, "point_issues"] == "TEST_INVALID"
    assert frame.loc[2, "point_issues"] == ""


def test_changed_model_rejects_old_checkpoint(tmp_path, monkeypatch):
    job = ScanJob(spec(), directory=tmp_path)
    job._record(fake_batch(spec(), [0]))
    with pytest.raises(ValueError, match="does not match"):
        load_checkpoint(job.path, replace(spec(), model_fingerprint="changed"))


def test_bad_checkpoint_is_not_silently_used(tmp_path):
    job = ScanJob(spec(), directory=tmp_path)
    job._record(fake_batch(spec(), [0]))
    data = json.loads(job.path.read_text())
    data["rows"][0]["net_thrust_kn"] = float("nan")
    job.path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="metric"):
        load_checkpoint(job.path, spec())


def test_worker_exception_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "gas_turbine_cycle.scans._new_backend", lambda m: 1 / 0
    )
    job = ScanJob(spec(), directory=tmp_path).start()
    job._thread.join(10)
    assert job.status == "failed"
    assert "ZeroDivisionError" in job.error


def test_checkpoint_retries_transient_windows_file_lock(tmp_path, monkeypatch):
    from pathlib import Path

    original = Path.replace
    attempts = []

    def locked_once(path, target):
        attempts.append(path)
        if len(attempts) == 1:
            raise PermissionError("simulated watcher lock")
        return original(path, target)

    monkeypatch.setattr(Path, "replace", locked_once)
    monkeypatch.setattr("gas_turbine_cycle.scans.sleep", lambda seconds: None)
    job = ScanJob(spec(), directory=tmp_path)
    job._record(fake_batch(spec(), [0]))
    assert len(attempts) == 2
    assert len(load_checkpoint(job.path, spec())) == 1
