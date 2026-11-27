"""Score an open polyline against a body-odometry trace in the same fixed frame."""

import argparse
import json

import numpy as np


def score_path(points, arc_m, speed_mps, trace_xy, yaw_rad):
    """Use forward/left metres, left-positive yaw, and plan distance from its start."""
    points, arc, speeds, trace, yaw = (
        np.asarray(a, dtype=float) for a in (points, arc_m, speed_mps, trace_xy, yaw_rad)
    )
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("Expected at least two planar path points")
    if arc.shape != (len(points),) or speeds.shape != arc.shape or np.any(speeds < 0):
        raise ValueError("Expected one distance and nonnegative target speed per path point")
    if trace.ndim != 2 or trace.shape[1] != 2 or not len(trace) or yaw.shape != (len(trace),):
        raise ValueError("Expected one yaw per planar trace position")
    if not all(np.isfinite(a).all() for a in (points, arc, speeds, trace, yaw)):
        raise ValueError("Path and trace must be finite")

    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    spacing = np.diff(arc)
    if (np.any(lengths <= 0) or np.any(spacing <= 0)
            or not np.allclose(spacing, lengths, rtol=.02, atol=.002)):
        raise ValueError("Arc distance must increase by each segment length")
    unit = delta / lengths[:, None]
    tangent = np.arctan2(unit[:, 1], unit[:, 0])
    result = []
    for xy, heading in zip(trace, yaw, strict=True):
        offset = xy - points[:-1]
        along = (offset * unit).sum(axis=1)
        clamped = np.clip(along, 0, lengths)
        residual = offset - unit * clamped[:, None]
        i = int(np.argmin((residual**2).sum(axis=1)))
        progress = arc[i] + spacing[i] * (clamped[i] / lengths[i])
        outside = (i == 0 and along[i] < 0) or (i == len(delta) - 1 and along[i] > lengths[i])
        dx, dy = residual[i]
        angle = tangent[i] - heading
        result.append(dict(
            progress_m=float(progress - arc[0]),
            lateral_error_m=float(unit[i, 0] * dy - unit[i, 1] * dx),
            heading_error_rad=float(np.arctan2(np.sin(angle), np.cos(angle))),
            outside_path=bool(outside),
            target_speed_mps=None if outside else float(np.interp(progress, arc, speeds)),
        ))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="NPZ with points, arc_m, speed_mps, trace_xy, yaw_rad")
    args = parser.parse_args()
    with np.load(args.archive, allow_pickle=False) as data:
        rows = score_path(**{k: data[k] for k in (
            "points", "arc_m", "speed_mps", "trace_xy", "yaw_rad"
        )})
    print(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
