"""落としたあと待機の場所へ戻す道（scripts/leave_rack.py）を、モデルの検査で確かめる（実機なしで通る）。

棚の記録は、2026-11-04 の置き方（data/raw/rack_20261104_2038.json）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "so101" / "so101_new_calib.xml").exists(),
    reason="公式モデルが未取得（scripts/fetch_model.sh で取得する）",
)

RACK = {**json.loads((ROOT / "data" / "raw" / "rack_20261104_2038.json").read_text(encoding="utf-8")),
        "filled": []}


def _released(hole: int, model, data) -> dict[int, int]:
    """この穴（0 始まり）に、ひねり +90° で縦に持ったチューブを、放す深さで放した直後の姿勢（生値）。

    爪の開きは、jog の「落とす」と同じ。
    """
    import pick_place_run as runner
    import pick_tube as pt
    from arm import PAN_AXIS_X, TABLE_Z, solve_ik

    place = pt.rack_plan(tuple(RACK["holes"][hole]), 90.0, pt.RACK_SHIFT_MM, model, data,
                         pt.RACK_RELEASE_DEPTH_MM)
    runner.set_roll(model, data, place["roll"])
    target = [PAN_AXIS_X + place["forward"], place["left"], TABLE_Z + place["height"]]
    angles, error = solve_ik(model, data, target, pitch_deg=place["pitch"])
    assert error < 0.01
    return runner.to_raw(angles, pt.RACK_OPEN, place["roll"])


@pytest.mark.parametrize("hole", [0, 4, 6, 24])  # 1、5、25 番（届く範囲の角）と、柱にいちばん近い 7 番
def test_the_way_back_from_a_released_tube_passes_the_checks(hole):
    """放した直後の姿勢から、真上へ抜いて待機の場所へ戻るまでの全区間が、放したチューブが穴の上で止まって
    いるとみなしても検査に通る。そのチューブの穴は、つかんでいた所から正しく選ばれる。"""
    import leave_rack
    from repeatability import _scene

    model, data = _scene()
    start = _released(hole, model, data)
    assert leave_rack.released_hole(start, RACK, model, data) == hole
    legs, extra = leave_rack.plan(start, RACK, model, data)
    assert leave_rack.problems(start, legs, extra) == []


@pytest.mark.parametrize("hole", [5, 17])  # 6、18 番（腕の付け根に近い列）
def test_the_holes_next_to_the_camera_post_are_refused(hole):
    """腕の付け根に近い列の穴では、真上へ抜く途中で上腕がカメラの柱に寄るので、検査が止める（動かさない）。
    これらの穴は、jog で落として、このコマンドで戻す使い方には使わない。"""
    import leave_rack
    from repeatability import _scene

    model, data = _scene()
    start = _released(hole, model, data)
    legs, extra = leave_rack.plan(start, RACK, model, data)
    found = leave_rack.problems(start, legs, extra)
    assert found and all("カメラの柱" in issue for issue in found)


def test_the_fixed_jaw_moves_off_the_tube_before_the_lift_goes_straight_up():
    """まず同じ高さで固定の爪をチューブから RACK_AWAY_MM 離し、そこから真上へ抜く。その間、工具の傾きも
    手首のひねりも爪も変わらない。"""
    import leave_rack
    import pick_tube as pt
    from arm import tip_state, tool_pitch
    from repeatability import _scene

    model, data = _scene()
    start = _released(3, model, data)
    angles, _ = leave_rack.angles_of(start)
    first, _ = tip_state(model, data, angles)
    pitch = tool_pitch(model, data, angles)
    legs = leave_rack.lift_path(start, model, data)
    assert len(legs) == 1 + round(leave_rack.LIFT_MM / leave_rack.LIFT_STEP_MM)
    tips = []
    for _, pose in legs:
        angles, _ = leave_rack.angles_of(pose)
        tip, _ = tip_state(model, data, angles)
        tips.append(tip)
        assert tool_pitch(model, data, angles) == pytest.approx(pitch, abs=0.1)
        assert pose[5] == start[5] and pose[6] == start[6]
    assert np.linalg.norm(tips[0][:2] - first[:2]) == pytest.approx(pt.RACK_AWAY_MM, abs=0.5)
    assert tips[0][2] == pytest.approx(first[2], abs=0.5)
    for k, tip in enumerate(tips[1:], start=1):
        assert np.linalg.norm(tip[:2] - tips[0][:2]) < 0.5
        assert tip[2] - first[2] == pytest.approx(leave_rack.LIFT_STEP_MM * k, abs=0.5)


def test_the_way_back_ends_at_the_standby_spot_so_the_next_upright_photo_can_start():
    """最後の姿勢は待機の場所（upright_look が始められる範囲）で、爪は開き、手首のひねりは
    STANDBY_ROLL_DEG。"""
    import leave_rack
    import pick_place_run as runner
    import pick_tube as pt
    import upright_look as ul
    from arm import PAN_AXIS_X, TABLE_Z, tip_state
    from repeatability import _scene

    model, data = _scene()
    start = _released(3, model, data)
    legs, _ = leave_rack.plan(start, RACK, model, data)
    name, last = legs[-1]
    angles, _ = leave_rack.angles_of(last)
    tip, _ = tip_state(model, data, angles)
    standby = np.array([PAN_AXIS_X + pt.STANDBY[0], pt.STANDBY[1], TABLE_Z + pt.STANDBY_HEIGHT])
    assert name == "待機へ"
    assert np.linalg.norm(tip - standby) < ul.STANDBY_RANGE_MM
    assert last[6] == runner.GRIP_OPEN
    assert leave_rack.angles_of(last)[1] == pytest.approx(leave_rack.STANDBY_ROLL_DEG, abs=0.1)


def test_a_pose_that_is_not_holding_a_tube_level_is_refused():
    """工具を真下に向けた待機の姿勢などから流すと、真上へ抜く道を作らずに止まる（棚に立てる姿勢のためのもの）。"""
    import leave_rack
    from repeatability import _scene

    model, data = _scene()
    standby = {1: 2438, 2: 2198, 3: 2352, 4: 3058, 5: 2987, 6: 2693}  # 2026-11-09 に読んだ待機の姿勢
    with pytest.raises(ValueError, match="ほぼ水平"):
        leave_rack.lift_path(standby, model, data)


@pytest.mark.parametrize("hole", [0, 4, 24])  # 1、5、25 番（届く範囲の角）
def test_after_releasing_near_the_bottom_the_way_back_passes_only_for_a_seated_tube(hole):
    """底の手前（SEAT_DEPTH_MM）で放した姿勢（scripts/pick_tube.py --seat）から戻るとき、放したチューブを
    底まで入って立っているとみなせば（--seated）全区間が検査に通る。その道は、同じ高さで根本の側（旋回軸の
    向き）へ SEATED_RETRACT_MM 逃がしてから、真上へ SEATED_LIFT_STEP_MM ずつ抜く（固定の爪を外へ離さない）。
    放す深さで止まったとみなすと（蓋の上 167 mm）、爪を離して真上へ 60 mm 抜いても、爪がその蓋の高さに残り、
    「起こした所へ」で止まる（2026-11-12、置き方 3 の 3 穴でも同じだった）。"""
    import leave_rack
    import pick_place_run as runner
    import pick_tube as pt
    from arm import PAN_AXIS_X, TABLE_Z, solve_ik, tip_state
    from repeatability import _scene

    model, data = _scene()
    place = pt.rack_plan(tuple(RACK["holes"][hole]), pt.RACK_STAND_ROLL_DEG, pt.RACK_SHIFT_MM, model, data,
                         pt.SEAT_DEPTH_MM)
    runner.set_roll(model, data, place["roll"])
    target = [PAN_AXIS_X + place["forward"], place["left"], TABLE_Z + place["height"]]
    angles, error = solve_ik(model, data, target, pitch_deg=place["pitch"])
    assert error < 0.01
    start = runner.to_raw(angles, pt.RACK_OPEN, place["roll"])
    legs, extra = leave_rack.plan(start, RACK, model, data, seated=True)
    assert leave_rack.problems(start, legs, extra) == []
    first, _ = tip_state(model, data, leave_rack.angles_of(start)[0])
    tips = [tip_state(model, data, leave_rack.angles_of(pose)[0])[0] for _, pose in legs[:4]]
    names = ["根本の側へ逃がす", "真上へ 20 mm", "真上へ 40 mm", "真上へ 60 mm"]
    assert [name for name, _ in legs[:4]] == names
    inward = -(first[:2] - np.array([PAN_AXIS_X, 0.0]))
    assert (tips[0][:2] - first[:2]) @ inward / np.linalg.norm(inward) == pytest.approx(
        leave_rack.SEATED_RETRACT_MM, abs=0.5)
    assert np.linalg.norm(tips[0][:2] - first[:2]) == pytest.approx(leave_rack.SEATED_RETRACT_MM, abs=0.5)
    assert tips[0][2] == pytest.approx(first[2], abs=0.5)
    for k, tip in enumerate(tips[1:], start=1):
        assert np.linalg.norm(tip[:2] - tips[0][:2]) < 0.5
        assert tip[2] - first[2] == pytest.approx(leave_rack.SEATED_LIFT_STEP_MM * k, abs=0.5)
    legs, extra = leave_rack.plan(start, RACK, model, data)
    found = leave_rack.problems(start, legs, extra)
    assert found and found[0].startswith("起こした所へ") and "放したチューブ" in found[0]


def test_with_the_tube_already_pulled_out_the_arm_goes_straight_up_without_moving_the_jaw():
    """チューブを抜いたあと（--empty）は、固定の爪を離さずに、そのまま真上へ抜く。検査に入れるのは棚の板
    だけ（放したチューブはない）。穴の真上で止まった姿勢（先が板の 10 mm 上、爪は開き）から全区間が通る。"""
    import leave_rack
    import pick_place_run as runner
    import pick_tube as pt
    from arm import PAN_AXIS_X, TABLE_Z, solve_ik, tip_state
    from repeatability import _scene

    model, data = _scene()
    place = pt.rack_plan(tuple(RACK["holes"][9]), pt.RACK_STAND_ROLL_DEG, pt.RACK_SHIFT_MM, model, data)
    runner.set_roll(model, data, place["roll"])
    target = [PAN_AXIS_X + place["forward"], place["left"], TABLE_Z + place["above"]]
    angles, error = solve_ik(model, data, target, pitch_deg=place["pitch"])
    assert error < 0.01
    start = runner.to_raw(angles, pt.RACK_OPEN, place["roll"])
    legs, extra = leave_rack.plan(start, RACK, model, data, empty=True)
    assert [name for name, _ in legs][:2] == ["真上へ 10 mm", "真上へ 20 mm"]
    assert all(item["name"] != "放したチューブ" for item in extra)
    first, _ = tip_state(model, data, leave_rack.angles_of(start)[0])
    for k, (_, pose) in enumerate(legs[:round(leave_rack.LIFT_MM / leave_rack.LIFT_STEP_MM)], start=1):
        tip, _ = tip_state(model, data, leave_rack.angles_of(pose)[0])
        assert np.linalg.norm(tip[:2] - first[:2]) < 0.5
        assert tip[2] - first[2] == pytest.approx(leave_rack.LIFT_STEP_MM * k, abs=0.5)
    assert leave_rack.problems(start, legs, extra) == []


