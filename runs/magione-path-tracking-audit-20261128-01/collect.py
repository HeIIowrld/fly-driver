"""Extract both six-second paths and body traces from the archived Magione fork."""

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np

from flybrain_drive.path_tracking_audit import score_path

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
FORK = RUNS / "magione-memory-line-validity-20261127-01/fork-348800"
SOURCE = RUNS / "magione-development-deterministic-pair-20261126-01/fixed/physical.npz"
RECONSTRUCTION = RUNS / "monza-22800-physical-pair-20261126-01/verify_pair.py"


def main():
    pose_trace = runpy.run_path(str(RECONSTRUCTION))["pose_trace"]
    registration = json.loads((FORK / "registration.json").read_bytes())
    comparison = json.loads((FORK / "comparison.json").read_bytes())
    with np.load(SOURCE) as raw:
        first = raw["states"][registration["step"]]
    sources = [SOURCE, RECONSTRUCTION, FORK / "comparison.json", FORK / "registration.json",
               FORK / "inputs.npz"]
    outcomes = {}
    with np.load(FORK / "inputs.npz") as inputs:
        remembered = inputs["recalled"]
        reference_arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(remembered, axis=0), axis=1))]
        for arm in ("recalled", "proposed"):
            points = inputs[arm]
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            speeds = np.interp(arc, reference_arc, inputs["pace"])
            physical = FORK / arm / "physical.npz"
            sources.append(physical)
            with np.load(physical) as trace:
                states = np.vstack([first, trace["states"]])
            np.testing.assert_array_equal(states[:, 0], registration["step"] + np.arange(2001))
            xy, yaw = pose_trace(states)
            payload = dict(points=points, arc_m=arc, speed_mps=speeds, trace_xy=xy, yaw_rad=yaw)
            rows = score_path(**payload)
            np.savez_compressed(OUT / f"{arm}.npz", **payload)
            errors = [abs(row["lateral_error_m"]) for row in rows]
            outcomes[arm] = dict(samples=len(rows), mean_abs_lateral_m=float(np.mean(errors)),
                                 max_abs_lateral_m=max(errors),
                                 outside_samples=sum(row["outside_path"] for row in rows),
                                 wheel_times_s=comparison["outcomes"][arm]["wheel_times_s"])
    hashes = {}
    for path in sources:
        with path.open("rb") as stream:
            hashes[path.relative_to(RUNS).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(fork_tick=registration["step"], sample_period_s=.003,
                  seed=None, termination="archived six-second window", outcomes=outcomes,
                  source_sha256=hashes)
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
