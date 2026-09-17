"""Small real-chemistry serial/parallel equivalence and timing check."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from gas_turbine_cycle.scans import ScanJob, make_spec
from gas_turbine_cycle.turbofan_models import TurbofanInputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mechanism",
        default="hychem-a2-nox",
        choices=("hychem-a2-nox", "ndodecane-reitz"),
    )
    args = parser.parse_args()
    spec = make_spec(TurbofanInputs(), args.mechanism, "bpr_fpr", 21)
    spec = replace(
        spec, x_values=(1.2, 1.3, 1.4, 1.5), y_values=(2.0, 4.0, 6.0, 8.0)
    )
    runs = []
    local = Path(__file__).resolve().parents[1] / "tmp"
    local.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=local, prefix="scan-profile-") as temp:
        for workers in (1, 2):
            started = perf_counter()
            job = ScanJob(
                spec,
                workers=workers,
                directory=Path(temp) / str(workers),
                resume=False,
            ).start()
            job._thread.join(180)
            if job.status != "complete":
                job.cancel()
                raise RuntimeError(
                    f"Scan failed or timed out: {job.snapshot()}"
                )
            runs.append((job.result(), perf_counter() - started))
    np.testing.assert_array_equal(runs[0][0].valid_mask, runs[1][0].valid_mask)
    for metric in (
        "net_thrust_kn",
        "specific_thrust_n_per_kg_s",
        "tsfc_kg_per_kn_h",
    ):
        np.testing.assert_allclose(
            getattr(runs[0][0], metric),
            getattr(runs[1][0], metric),
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )
    print(
        json.dumps(
            {
                "points": spec.total,
                "serial_seconds": runs[0][1],
                "parallel_seconds": runs[1][1],
                "speedup": runs[0][1] / runs[1][1],
                "equivalent": True,
            }
        )
    )


if __name__ == "__main__":
    main()
