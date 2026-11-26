"""腕で穴を教える手順の判定（止まったら読む）を、実機なしで確かめる。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import teach_holes  # noqa: E402


def _still(raw: dict[int, int], seconds: float) -> list[dict[int, int]]:
    return [dict(raw) for _ in range(round(seconds * teach_holes.RATE_HZ))]


def test_a_corner_is_read_when_the_arm_stops_near_it_and_only_once():
    # 生値の 1 番を「前」、2 番を「左」と読み替える仮の先端。3 番が高さ
    targets = {"穴5": (225.0, -240.0), "穴1": (86.0, -242.0)}
    teacher = teach_holes.Teacher(targets, lambda raw: (float(raw[1]), float(raw[2]), float(raw[3])))
    moving = [{1: 150 + k * 5, 2: -100, 3: 70, 4: 0, 5: 0, 6: 2023} for k in range(30)]
    near5 = {1: 234, 2: -232, 3: 56, 4: 0, 5: 0, 6: 2023}  # カメラの読みから 12 mm
    actions = [teacher.step(raw) for raw in moving + _still(near5, 1.5) + _still(near5, 3.0)]
    recorded = [a for a in actions if a is not None]
    assert [a[:2] for a in recorded] == [("record", "穴5")]  # 止まり続けても、1 回だけ
    off = {1: 86, 2: -205, 3: 56, 4: 0, 5: 0, 6: 2023}  # 穴1 から 37 mm（隣の穴）：読まない
    assert all(teacher.step(raw) is None for raw in _still(off, 3.0))
    high = {1: 150, 2: 0, 3: 180, 4: 0, 5: 0, 6: 2023}
    ends = [teacher.step(raw) for raw in _still(high, 1.5)]
    assert ends[-1][0] == "end" and list(teacher.done) == ["穴5"]


def test_a_shaking_hand_is_not_taken_as_a_stop():
    teacher = teach_holes.Teacher({"穴5": (225.0, -240.0)}, lambda raw: (float(raw[1]), float(raw[2]), 56.0))
    shaking = [{1: 225 + (k % 2) * 10, 2: -240, 3: 0, 4: 0, 5: 0, 6: 2023} for k in range(40)]
    assert all(teacher.step(raw) is None for raw in shaking)


def _tube_teacher(holes: dict[int, tuple[float, float]], plate: float = 28.8) -> teach_holes.TubeTeacher:
    # 生値の 1 番を板の高さでの軸の「前」、2 番を「左」、3 番をチューブの先の高さと読み替える（腕の座標 mm）
    return teach_holes.TubeTeacher(holes, plate, lambda raw: ((float(raw[1]), float(raw[2])), float(raw[3])))


def _at(forward: float, left: float, tip: float) -> dict[int, int]:
    return {1: round(forward), 2: round(left), 3: round(tip), 4: 0, 5: 0, 6: 2130}


def test_a_tube_is_taken_at_its_lowest_stop_in_the_hole_and_the_visit_closes_when_it_is_lifted_out():
    teacher = _tube_teacher({11: (201.0, -194.0), 6: (205.0, -158.0)})
    waiting = _at(190, -190, 76)  # 穴の手前（先は上の板の 47 mm 上）：終わりにも、穴の中にもしない
    halfway = _at(202, -193, -6)  # 入れる途中で止まった（35 mm 下）
    bottom = _at(202, -193, -22)  # 底に着いた（51 mm 下）
    out = _at(202, -193, 40)  # 上の板より上に抜いた
    actions = [teacher.step(raw) for raw in _still(waiting, 3.0) + _still(halfway, 1.5) + _still(bottom, 3.0)]
    seats = [a for a in actions if a is not None]
    assert [a[0] for a in seats] == ["seat", "seat", "seat"] and teacher.take_finished() == []
    assert all(a[1]["hole"] == 11 for a in seats)
    teacher.step(out)
    visits = teacher.take_finished()
    assert len(visits) == 1 and len(visits[0]) == 3
    assert min(visits[0], key=lambda seat: seat["tip"])["tip"] == -22.0
    ends = [teacher.step(raw) for raw in _still(_at(200, -190, 115), 1.5)]  # 86 mm 上で止まった
    assert ends[-1][0] == "end" and teacher.close() == []


def test_stops_on_the_plate_or_away_from_every_hole_are_not_taken():
    teacher = _tube_teacher({11: (201.0, -194.0)})
    on_plate = _at(201, -194, 25)  # 先が上の板の上（入っていない）
    between = _at(201, -170, -22)  # 隣の穴との間（12 番から 24 mm）
    assert all(teacher.step(raw) is None for raw in _still(on_plate, 3.0) + _still(between, 3.0))
    assert teacher.close() == []


def test_a_second_hole_starts_a_new_visit_even_if_the_lift_out_was_missed():
    """腕の計算の高さがずれていて、上の板より上に抜けたのを見落としても、別の穴に入れば別の回にする。"""
    teacher = _tube_teacher({11: (201.0, -194.0), 6: (205.0, -158.0)})
    for raw in _still(_at(201, -194, -22), 1.5) + _still(_at(205, -158, -21), 1.5):
        teacher.step(raw)
    visits = teacher.close()
    assert [[seat["hole"] for seat in visit] for visit in visits] == [[11], [6]]


def test_the_planned_insertion_pose_puts_the_tube_axis_through_the_hole_and_its_tip_on_the_bottom():
    """pick_tube.rack_plan の差し込み終わりの姿勢を、tube_position で読み直すと、板の高さで軸が穴を通り、
    先は底にある（腕の計算が正しいとした、モデルの中だけの確かめ）。上の板は、ジョグと教える道具が使う高さ
    （pick_tube.plate_top）で、計画の先はそこから底まで入った深さ（51 mm）だけ下に来る。基準が食い違うと
    「穴の中か」の判定がずれる（2026-10-26 までは、ジョグと教える道具が変換の 28.8 mm を使い、計画の 55 mm と
    26 mm 食い違っていた）。"""
    import math

    import pick_place_run as runner
    import pick_tube
    from arm import PAN_AXIS_X, TABLE_Z, solve_ik
    from repeatability import _scene

    model, data = _scene()
    hole = (201.0, -193.7)  # 2026-10-21 に読んだ 12 番
    place = pick_tube.rack_plan(hole, 92.8, pick_tube.RACK_SHIFT_MM, model, data)
    runner.set_roll(model, data, place["roll"])
    target = [PAN_AXIS_X + place["forward"], place["left"], TABLE_Z + place["height"]]
    angles, error = solve_ik(model, data, target, pitch_deg=place["pitch"])
    raw = runner.to_raw(angles, pick_tube.GRIP_CLOSE, place["roll"])
    plate = pick_tube.plate_top()
    axis, tip = teach_holes.tube_position(raw, model, data, pick_tube.RACK_SHIFT_MM, plate)
    assert error < 1.0
    assert math.hypot(axis[0] - hole[0], axis[1] - hole[1]) < 1.0
    assert abs(tip - (plate - (pick_tube.RACK_TOP_MM - pick_tube.RACK_SEATED_TIP_MM))) < 1.0


def test_teaching_with_a_tube_refuses_an_old_hold_script(tmp_path, monkeypatch):
    """古い ~/hold.py は --keep-gripper を黙って無視し、握る力を抜いてチューブを落とす。
    腕を動かす前に止まる。棚の記録の plate_in_arm_mm は要らない（高さは腕のモデルの基準で比べる）。"""
    import pytest

    rack = {"holes": [[201.0, -193.7]], "path": "rack_x.json"}
    old = tmp_path / "hold.py"
    old.write_text('arm_only = "--off-arm" in sys.argv\n', encoding="utf-8")
    monkeypatch.setattr(teach_holes, "HOLD_SCRIPT", old)
    with pytest.raises(SystemExit):
        teach_holes.check_ready_for_tube(rack)
    old.write_text('keep_gripper = "--keep-gripper" in sys.argv\n', encoding="utf-8")
    teach_holes.check_ready_for_tube(rack)  # 新しい写しなら通る
    monkeypatch.setattr(teach_holes, "HOLD_SCRIPT", tmp_path / "missing.py")
    with pytest.raises(SystemExit):
        teach_holes.check_ready_for_tube(rack)


def test_the_tube_is_dropped_only_after_a_long_stop_right_above_a_hole_and_only_once():
    """穴の真上（軸が穴から 18 mm 以内、先が上の板の 40 mm 下〜30 mm 上）で 3 秒止まったら落とす。"""
    teacher = teach_holes.DropTeacher({13: (211.0, -200.0)}, 28.4,
                                      lambda raw: ((float(raw[1]), float(raw[2])), float(raw[3])))
    waiting = _at(190, -200, 76)  # 穴の手前（先は上の板の 48 mm 上）：落とさない
    passing = _at(211, -200, 12)  # 円すいが穴に入った所で、1.5 秒だけ止まった：まだ落とさない
    cone_in = _at(212, -199, 11)  # 円すいの終わりまで入れて、3 秒止めた（先は上の板の 17 mm 下）
    assert all(teacher.step(raw) is None for raw in _still(waiting, 6.0) + _still(passing, 1.5))
    actions = [teacher.step(raw) for raw in _still(cone_in, 3.0)]
    drops = [a for a in actions if a is not None]
    assert len(drops) == 1 and drops[0][0] == "drop" and drops[0][1]["hole"] == 13
    assert all(teacher.step(raw) is None for raw in _still(cone_in, 6.0))  # 2 回は開かない
    ends = [teacher.step(raw) for raw in _still(_at(205, -195, 115), 3.0)]
    assert ends[-1][0] == "end"


def test_a_stop_beside_the_hole_or_too_high_above_it_does_not_drop():
    teacher = teach_holes.DropTeacher({13: (211.0, -200.0)}, 28.4,
                                      lambda raw: ((float(raw[1]), float(raw[2])), float(raw[3])))
    beside = _at(211, -175, 11)  # 隣の穴との間（25 mm 外れ）
    high = _at(211, -200, 70)  # 上の板の 42 mm 上（高すぎる）
    assert all(teacher.step(raw) is None for raw in _still(beside, 6.0) + _still(high, 6.0))
    assert not teacher.dropped
