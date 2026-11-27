import numpy as np
import pytest

from flybrain_drive.path_tracking_audit import score_path


def test_nonuniform_plan_endpoint_and_signed_errors():
    rows = score_path([[0, 0], [2, 0], [2, 4]], [10, 12, 16], [2, 4, 8],
                      [[1, 1], [3, 2], [2, 5], [-1, 0]], [0, 2*np.pi, 0, 0])
    assert [r["target_speed_mps"] for r in rows] == [3, 6, None, None]
    assert [r["progress_m"] for r in rows] == [1, 4, 6, 0]
    assert [r["lateral_error_m"] for r in rows[:2]] == [1, -1]
    assert rows[1]["heading_error_rad"] == pytest.approx(np.pi / 2)


@pytest.mark.parametrize("arc,speed", [([0, 0], [1, 2]), ([0, 2], [1, 2]),
                                       ([0, 1], [-1, 0]), ([0, 1], [1, np.nan])])
def test_reject_invalid_profile(arc, speed):
    with pytest.raises(ValueError):
        score_path([[0, 0], [1, 0]], arc, speed, [[0, 0]], [0])
