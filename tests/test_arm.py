"""逆運動学（scripts/arm.py の solve_ik）が、工具の傾きを指定どおりに合わせるかを、実機なしで確かめる。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "so101" / "so101_new_calib.xml"

pytestmark = pytest.mark.skipif(
    not MODEL.exists(), reason="公式モデルが未取得（scripts/fetch_model.sh で取得する）"
)

# 棚の穴の真上で、チューブを縦に持って待つ所（2026-11-04 の 4 番の穴のあたり。工具の先端 160 mm）
HOVER = (257.0, -252.0, 160.0)
COLD_START = (0.0, -10.0, 35.0, 65.0)  # solve_ik の既定の出発点


def _arm():
    import mujoco

    sys.path.insert(0, str(ROOT / "scripts"))
    import arm

    model = arm.build_model()
    return arm, model, mujoco.MjData(model)


def _solve(arm, model, data, point, pitch, roll=90.0, start=COLD_START):
    """手首のひねりを roll にしてから解き、(角度, 位置の残差, 解いた姿勢の工具の傾き) を返す。"""
    data.qpos[model.joint("wrist_roll").qposadr] = math.radians(roll)
    target = [arm.PAN_AXIS_X + point[0], point[1], arm.TABLE_Z + point[2]]
    angles, error = arm.solve_ik(model, data, target, start_deg=start, pitch_deg=pitch)
    return angles, error, arm.tool_pitch(model, data, angles)


def test_a_tool_tilted_past_horizontal_is_told_apart_from_one_short_of_it():
    """水平（90°）の手前と向こうの傾きを、どちらも指定どおりに合わせる。工具の向きの水平の成分は
    84° と 96° で同じ大きさになるので、水平の成分だけで比べていた前の式（2026-11-09 まで）は、
    この 2 つを区別できなかった。"""
    arm, model, data = _arm()
    short, error_short, pitch_short = _solve(arm, model, data, HOVER, 84.0)
    past, error_past, pitch_past = _solve(arm, model, data, HOVER, 96.0)
    assert error_short < 0.01 and error_past < 0.01
    assert pitch_short == pytest.approx(84.0, abs=0.01)
    assert pitch_past == pytest.approx(96.0, abs=0.01)
    assert abs(past[3] - short[3]) > 10.0  # 手首の上下が違う姿勢になる


def test_a_horizontal_tool_gets_the_same_answer_from_any_start():
    """工具を水平にして穴の真上で待つ姿勢を、決まった出発点からでも、起こした所の答えからでも、同じ角度に解く
    （前の式では、出発点によって 2 つの答えに分かれた）。"""
    arm, model, data = _arm()
    stood, _, _ = _solve(arm, model, data, (255.0, -60.0, 160.0), 90.0)
    cold, error_cold, pitch_cold = _solve(arm, model, data, HOVER, 90.0)
    warm, error_warm, pitch_warm = _solve(arm, model, data, HOVER, 90.0, start=stood)
    assert error_cold < 0.01 and error_warm < 0.01
    assert pitch_cold == pytest.approx(90.0, abs=0.01) and pitch_warm == pytest.approx(90.0, abs=0.01)
    assert np.allclose(cold, warm, atol=0.01)


def test_the_tilt_is_measured_outward_in_the_arm_plane_on_either_side():
    """傾きは腕の面の中で測り、腕の外へ倒すと正。腕が右へ 45° 向いていても、工具は腕の外
    （その向き）へ倒れる。"""
    arm, model, data = _arm()
    heading = math.radians(-45.0)
    point = (200.0 * math.cos(heading), 200.0 * math.sin(heading), 40.0)
    angles, error, pitch = _solve(arm, model, data, point, 30.0, roll=0.0)
    _, approach = arm.tip_state(model, data, angles)
    level = approach[:2] / np.linalg.norm(approach[:2])
    assert error < 0.01 and pitch == pytest.approx(30.0, abs=0.01)
    assert level @ np.array([math.cos(heading), math.sin(heading)]) == pytest.approx(1.0, abs=1e-6)
