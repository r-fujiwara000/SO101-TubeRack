"""机に当てる手順（scripts/touch_calib.py）の前提を、実機なしで確かめる。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "so101" / "so101_new_calib.xml"

pytestmark = pytest.mark.skipif(
    not MODEL.exists(), reason="公式モデルが未取得（scripts/fetch_model.sh で取得する）"
)


def _touch():
    sys.path.insert(0, str(ROOT / "scripts"))
    import touch_calib

    return touch_calib


def test_shoulder_alone_lowers_the_jaw_steadily():
    # 当たりを「肩が止まる」で見るには、肩を進めるたびに爪がはっきり下がっていなければならない
    t = _touch()
    start = t.start_pose(190, 0)
    path = t.shoulder_path(start, t.descent_count(start))
    heights = [t.jaw_bottom(p) for p in path]
    drops = [a - b for a, b in zip(heights, heights[1:], strict=False)]
    assert min(drops) > 0.15
    assert heights[-1] <= -t.OVERTRAVEL_MM
    assert all(p[k] == start[k] for p in path for k in start if k != t.DESCEND)


def test_wrist_alone_barely_lowers_a_vertical_tool():
    # 手首で下ろす案を捨てた理由。工具が真下を向いていると、手首を回しても爪はほとんど下がらない
    t = _touch()
    start = t.start_pose(190, 0)
    assert abs(t.jaw_bottom({**start, 4: start[4] + 10}) - t.jaw_bottom(start)) < 0.5


def test_pitch_tilts_the_tool_forward_and_zero_keeps_it_vertical():
    import math

    import mujoco
    import numpy as np

    sys.path.insert(0, str(ROOT / "scripts"))
    from arm import PAN_AXIS_X, TABLE_Z, build_model, solve_ik, tip_state

    model = build_model()
    data = mujoco.MjData(model)
    target = [PAN_AXIS_X + 190, 0.0, TABLE_Z + 30]
    for pitch in (0.0, 15.0):
        angles, err = solve_ik(model, data, target, pitch_deg=pitch)
        _, approach = tip_state(model, data, angles)
        assert err < 0.5
        assert math.degrees(math.atan2(approach[0], -approach[2])) == pytest.approx(pitch, abs=0.5)
        assert abs(approach[1]) < 0.01
    assert np.allclose(solve_ik(model, data, target)[0], solve_ik(model, data, target, pitch_deg=0.0)[0])
