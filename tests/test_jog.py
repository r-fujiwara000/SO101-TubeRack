"""キーで持ったチューブを動かす仕組み（scripts/jog.py）の判定と、爪の向きが保たれることを、実機なしで確かめる。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import jog  # noqa: E402

PLATE = 55.0  # 上の板の上面の高さ（机から。腕の計算の高さと同じ基準。pick_tube.plate_top と同じ）


def test_each_key_moves_one_step_in_its_direction():
    offset = np.array([-40.0, 0.0])
    for key, expected in (("w", (-39.0, 0.0, 80.0)), ("s", (-41.0, 0.0, 80.0)), ("a", (-40.0, 1.0, 80.0)),
                          ("d", (-40.0, -1.0, 80.0)), ("r", (-40.0, 0.0, 81.0)), ("f", (-40.0, 0.0, 79.0))):
        moved, tip, note = jog.next_target(offset, 80.0, key, 1.0, PLATE)
        assert (moved[0], moved[1], tip) == expected and note == ""
    assert jog.next_target(offset, 80.0, "x", 1.0, PLATE) is None  # 動かすキーでない


def test_the_tube_tip_never_goes_below_the_bottom_of_the_hole():
    bottom = PLATE - jog.FLOOR_BELOW_MM
    moved, tip, note = jog.next_target(np.zeros(2), bottom + 2.0, "f", 5.0, PLATE)
    assert tip == bottom  # 5 mm 下げるつもりでも、底のすぐ下で止める
    moved, tip, note = jog.next_target(np.zeros(2), bottom, "f", 1.0, PLATE)
    assert tip == bottom and "下げられない" in note


def test_inside_a_hole_the_tube_moves_sideways_only_one_millimetre_at_a_time():
    moved, tip, note = jog.next_target(np.zeros(2), PLATE - 20.0, "a", 5.0, PLATE)
    assert moved[1] == jog.IN_HOLE_STEP_MM and "穴の中" in note
    moved, tip, note = jog.next_target(np.zeros(2), PLATE + 5.0, "a", 5.0, PLATE)  # 板の上なら 5 mm
    assert moved[1] == 5.0 and note == ""


def test_the_display_names_the_nearest_hole_and_whether_the_tip_is_inside():
    """既定では、カメラで読んだ穴とのずれを出さない（正解がその数字に引っ張られないように）。"""
    holes = {12: (175.4, -200.6), 13: (211.3, -199.5)}
    line = jog.describe(PLATE - 17.0, np.array([212.5, -201.0]), holes, PLATE)
    assert line.startswith("14 番の穴の近く") and "17.0 mm 下（穴の中）" in line and "前" not in line
    line = jog.describe(PLATE - 17.0, np.array([212.5, -201.0]), holes, PLATE, show_offset=True)
    assert line.startswith("14 番の穴から 前 +1.2 左 -1.5 mm") and "17.0 mm 下（穴の中）" in line
    line = jog.describe(PLATE + 48.0, np.array([171.0, -200.0]), holes, PLATE)
    assert line.startswith("13 番の穴の近く") and "48.0 mm 上" in line


def test_moving_the_tube_keeps_the_gripper_orientation():
    """ずらしと高さを変えても、持ったチューブの軸の向き（＝爪の向き）は、モデルで 0.5° 以内に保たれ、
    チューブの先は狙った高さに 1 mm 以内で来る（腕の計算が正しいとした、モデルの中だけの確かめ）。"""
    import pick_tube
    import probe_rack
    from repeatability import _scene

    model, data = _scene()
    hole = (211.3, -199.5)  # 2026-10-22 に読んだ 14 番
    place = pick_tube.rack_plan(hole, -90.0, pick_tube.RACK_SHIFT_MM, model, data)
    arm = probe_rack.ProbeArm(place, pick_tube.RACK_SHIFT_MM, None, model, data, plate=PLATE)
    axes = []
    spots = (((-40.0, 0.0), 48.0), ((0.0, 0.0), 10.0), ((3.0, -2.0), -17.0), ((0.0, 0.0), -50.0))
    for offset, above in spots:
        _, target = arm.raw_at(np.array(offset), PLATE + above)
        up, _ = pick_tube.held_from_raw(target, model, data)
        axes.append(up)
        assert abs(arm.tube(target)[0] - (PLATE + above)) < 1.0
    for up in axes[1:]:
        assert math.degrees(math.acos(min(1.0, float(np.dot(up, axes[0]))))) < 0.5


def test_the_tilt_keys_turn_the_tube_by_about_their_step():
    """工具の傾き（pitch）を 2° 変えると、モデルのチューブの軸も約 2° 傾く。ひねり（roll）でも同じ。"""
    import pick_tube
    import probe_rack
    from repeatability import _scene

    model, data = _scene()
    place = pick_tube.rack_plan((211.3, -199.5), -90.0, pick_tube.RACK_SHIFT_MM, model, data)
    arm = probe_rack.ProbeArm(dict(place), pick_tube.RACK_SHIFT_MM, None, model, data, plate=PLATE)
    _, target = arm.raw_at(np.zeros(2), PLATE + 10.0)
    before, _ = pick_tube.held_from_raw(target, model, data)
    for name in ("pitch", "roll"):
        arm.place = {**place, name: place[name] + 2.0}
        _, target = arm.raw_at(np.zeros(2), PLATE + 10.0)
        after, _ = pick_tube.held_from_raw(target, model, data)
        turned = math.degrees(math.acos(min(1.0, float(np.dot(before, after)))))
        assert 1.5 < turned < 2.5, (name, turned)


def test_a_whole_session_runs_with_a_stand_in_for_the_servos(monkeypatch):
    """サーボの代わりに、指令どおりに動く作り物をつないで、キーの並びを最後まで流す（書き間違いで止まらないか）。"""
    import pick_tube
    import probe_rack
    import teach_holes
    from repeatability import _scene

    model, data = _scene()
    place = pick_tube.rack_plan((211.3, -199.5), -90.0, pick_tube.RACK_SHIFT_MM, model, data)
    start = probe_rack.ProbeArm(place, pick_tube.RACK_SHIFT_MM, None, model, data,
                                plate=PLATE).raw_at(np.array([-40.0, 0.0]), PLATE + 48.0)[1]

    class StandIn:
        def __init__(self, torque, gains=None):
            self.goal, self.packet, self.port = {sid: start[sid] for sid in (1, 2, 3, 4, 5)}, None, None

        def read(self):
            return {**self.goal, 6: 2130}

        def go(self, goal, seconds=0.3, settle=0.2):
            self.goal = {sid: int(goal[sid]) for sid in (1, 2, 3, 4, 5)}
            return self.read()

        def close(self, restore=None):
            pass

    # 1 回目の m は z で取り消し、2 回目は 2（放す深さで真上）で残す。落としたあとの結果は 2（傾いて止まった）
    keys = iter("2wwwfiklmzm2xonoy2q")
    rows, opened = [], []
    monkeypatch.setattr(probe_rack, "TouchProbe", StandIn)
    monkeypatch.setattr(jog, "read_key", lambda: next(keys))
    monkeypatch.setattr(jog, "save_row", lambda row: rows.append(row) or Path("jog_tube.csv"))
    monkeypatch.setattr(teach_holes, "_open_fast", lambda packet, port: opened.append(True))
    monkeypatch.setattr(teach_holes, "_snap", lambda snap: "")
    rack = {"holes": [[175.4, -200.6], [211.3, -199.5]], "plate_in_arm_mm": PLATE, "path": "rack.json"}
    jog.jog(place, pick_tube.RACK_SHIFT_MM, rack)
    assert [row["kind"] for row in rows] == ["mark", "drop"] and opened == [True]  # n で 1 回取り消した
    assert [row["label"] for row in rows] == ["放す深さで真上", ""]
    assert [row["outcome"] for row in rows] == ["", "tilted"]
    assert rows[0]["before1"] == "" and rows[1]["before2"] == rows[1]["raw2"]  # 落とした行だけ、開く前の関節
    assert rows[0]["nearest_hole"] == 1
    # 穴の手前（40 mm 手前）なので、いちばん近いのは 1 番。i と k で傾きは元に戻り、l のひねり +0.5° が残る
    assert rows[0]["hole"] == 1 and rows[0]["pitch"] == round(place["pitch"], 2)
    assert rows[0]["roll"] == round(place["roll"] + 0.5, 2)


def test_a_tube_held_at_its_middle_stops_before_the_jaws_reach_the_plate():
    """真ん中をつかんだ（ずらし 0）ときは、爪の下の縁を板から 5 mm 離す所が下限になる。"""
    import pick_tube

    grip = pick_tube._grip_from_tip(0.0)
    floor = max(PLATE - jog.FLOOR_BELOW_MM, PLATE + jog.JAW_CLEAR_MM - (grip - jog.JAW_HALF_MM))
    moved, tip, note = jog.next_target(np.zeros(2), floor + 1.0, "f", 5.0, PLATE, floor)
    assert tip == floor and floor > PLATE - jog.FLOOR_BELOW_MM  # 底（51 mm 下）までは下げない
    clear = PLATE + jog.JAW_CLEAR_MM - (pick_tube._grip_from_tip(20.0) - jog.JAW_HALF_MM)
    shifted = max(PLATE - jog.FLOOR_BELOW_MM, clear)
    assert shifted == PLATE - jog.FLOOR_BELOW_MM  # 蓋の側へ 20 mm ずらした持ち方なら、底まで下げられる


def test_rows_go_to_a_separate_file_when_the_days_file_has_the_older_columns(tmp_path, monkeypatch):
    """状態の列（label）を足す前の形の記録が同じ日のファイルにあれば、混ぜずに _b の付いたファイルに書く。"""
    from datetime import datetime

    monkeypatch.setattr(jog, "ROOT", tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    old = tmp_path / "data" / "raw" / f"jog_tube_{datetime.now():%Y%m%d}.csv"
    before = ",".join(jog.FIELDS[:-1]) + "\n1,2\n"
    old.write_text(before, encoding="utf-8")
    path = jog.save_row({"kind": "mark", "label": "放す深さで真上"})
    assert path.name.endswith("_b.csv") and old.read_text(encoding="utf-8") == before
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(jog.FIELDS)
    assert jog.save_row({"kind": "mark"}) == path  # 2 行目からも同じファイルに足す


def test_pad_buttons_and_cross_keys_become_jog_keys():
    """PS4 のコントローラーの出来事を、キーボードと同じキー 1 文字に読み替える（開いたときの知らせは捨てる）。
    """
    pad = jog.Pad(stream=None)
    assert pad.translate(0x81, 0, 1, 0.0) == ""  # 開いたときの知らせ
    assert pad.translate(1, 0, 1, 0.0) == "f" and pad.translate(1, 0, 0, 0.1) == ""  # × で下げる
    assert pad.translate(1, 1, 1, 0.0) == "m" and pad.translate(1, 8, 1, 0.0) == "o"
    assert pad.translate(2, 7, -32767, 0.0) == "w" and "w" in pad.held  # 十字キーの上（向き 0）
    assert pad.translate(2, 7, 0, 0.2) == "" and not pad.held
    assert pad.translate(1, jog.PAD_VIEW_BUTTON, 1, 0.0) == "" and pad.view == 1  # L3 で 90° 回す
    assert pad.translate(2, 7, -32767, 0.0) == "a" and pad.translate(2, 6, 32767, 0.0) == "w"
    for view in range(4):  # どの向きでも、十字キーの 4 つは前・後・左・右に 1 つずつ当たる
        assert sorted(jog.PAD_VIEWS[view]) == sorted("wasd")


def test_l2_with_the_cross_keys_tilts_the_tube_once_per_press():
    pad = jog.Pad(stream=None)
    assert pad.translate(1, jog.PAD_TILT_BUTTON, 1, 0.0) == ""  # L2 を押した
    assert pad.translate(2, 7, -32767, 0.0) == "i" and not pad.held  # 傾きは押し続けても 1 回
    assert pad.translate(2, 7, 0, 0.1) == "" and pad.translate(2, 6, 32767, 0.2) == "l"
    assert pad.translate(2, 6, 0, 0.3) == "" and pad.translate(1, jog.PAD_TILT_BUTTON, 0, 0.4) == ""
    assert pad.translate(2, 7, -32767, 0.5) == "w"  # L2 を離せば、十字キーは動かすほうに戻る
    assert pad.translate(1, 12, 1, 0.6) == "4"  # R3 は、残すときの状態の 4（そのほか）


def test_the_sticks_set_the_speed_with_a_dead_zone():
    assert jog.stick_speed(0, 10.0) == 0.0 and jog.stick_speed(8000, 10.0) == 0.0  # あそびの内
    assert jog.stick_speed(32767, 10.0) == 10.0 and jog.stick_speed(-32767, 10.0) == -10.0
    half = round(32767 * (jog.PAD_DEAD + (1 - jog.PAD_DEAD) / 2))
    assert abs(jog.stick_speed(half, 10.0) - 2.5) < 0.01  # あそびから先の半分で、速さは 1/4
    pad = jog.Pad(stream=None)
    pad.translate(2, jog.PAD_AHEAD_AXIS, -32767, 0.0)  # 左スティックを上へいっぱい（向き 0）
    assert pad.velocity() == (10.0, 0.0, 0.0)
    pad.translate(2, jog.PAD_AHEAD_AXIS, 0, 0.0)
    pad.translate(2, jog.PAD_SIDE_AXIS, 32767, 0.0)  # 右へいっぱい
    assert pad.velocity() == (0.0, -10.0, 0.0)
    pad.translate(2, jog.PAD_SIDE_AXIS, 0, 0.0)
    pad.translate(2, jog.PAD_RISE_AXIS, -32767, 0.0)  # 右スティックを上へいっぱい
    assert pad.velocity() == (0.0, 0.0, jog.PAD_TOP_RISE_MM_S)
    pad.translate(2, jog.PAD_RISE_AXIS, 0, 0.0)
    pad.view = 2  # 腕の向かいに立つ：上へ倒すと、腕へ近づく
    pad.translate(2, jog.PAD_AHEAD_AXIS, -32767, 0.0)
    assert pad.velocity() == (-10.0, 0.0, 0.0)


def test_a_stick_session_moves_by_speed_times_time_and_settles(monkeypatch):
    """スティックを倒した 3 回分（速さ × PAD_STEP_S ずつ）進み、離したら合わせ直して、残す行のずらしに
    出る。"""
    import pick_tube
    import probe_rack
    import teach_holes
    from repeatability import _scene

    model, data = _scene()
    place = pick_tube.rack_plan((211.3, -199.5), -90.0, pick_tube.RACK_SHIFT_MM, model, data)
    start = probe_rack.ProbeArm(place, pick_tube.RACK_SHIFT_MM, None, model, data,
                                plate=PLATE).raw_at(np.array([-40.0, 0.0]), PLATE + 48.0)[1]

    class StandIn:
        def __init__(self, torque, gains=None):
            self.goal, self.packet, self.port = {sid: start[sid] for sid in (1, 2, 3, 4, 5)}, None, None
            self.writes = 0

        def read(self):
            return {**self.goal, 6: 2130}

        def write(self, goal):
            self.goal, self.writes = {sid: int(goal[sid]) for sid in (1, 2, 3, 4, 5)}, self.writes + 1

        def go(self, goal, seconds=0.3, settle=0.2):
            self.write(goal)
            return self.read()

        def close(self, restore=None):
            pass

    class FakePad:
        keys = iter(["m", "2", "~", "~", "~", ".", "m", "2", "q"])

        def key(self):
            return next(self.keys)

        def velocity(self):
            return (5.0, 0.0, 0.0)

    rows = []
    monkeypatch.setattr(probe_rack, "TouchProbe", StandIn)
    monkeypatch.setattr(jog.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(jog, "save_row", lambda row: rows.append(row) or Path("jog_tube.csv"))
    monkeypatch.setattr(teach_holes, "_snap", lambda snap: "")
    rack = {"holes": [[175.4, -200.6], [211.3, -199.5]], "plate_in_arm_mm": PLATE, "path": "rack.json"}
    jog.jog(place, pick_tube.RACK_SHIFT_MM, rack, pad=FakePad())
    assert len(rows) == 2
    moved = rows[1]["offset_forward"] - rows[0]["offset_forward"]
    assert abs(moved - 3 * 5.0 * jog.PAD_STEP_S) < 0.11  # 前へ 1.5 mm（記録は 0.1 mm 刻み）
    assert rows[1]["offset_left"] == rows[0]["offset_left"]


def test_holding_a_cross_key_repeats_one_step_at_a_time(monkeypatch):
    """押し続けると、呼ばれるたびに同じキーを返す（jog は 1 歩動き終わってから次を読む）。離すと止まる。"""
    import os
    import struct

    monkeypatch.setattr(jog, "PAD_REPEAT_S", 0.01)
    monkeypatch.setattr(jog, "PAD_REPEAT_EVERY_S", 0.01)
    read_end, write_end = os.pipe()
    pad = jog.Pad(os.fdopen(read_end, "rb", buffering=0))
    os.write(write_end, struct.pack("IhBB", 0, -32767, 2, 7))  # 十字キーの上を押した
    assert [pad.key() for _ in range(3)] == ["w", "w", "w"]
    os.write(write_end, struct.pack("IhBB", 0, 0, 2, 7) + struct.pack("IhBB", 0, 1, 1, 3))  # 離して、□
    assert pad.key() == "q"
    os.close(write_end)


def test_a_stick_left_near_the_middle_does_not_count_as_moving():
    """離したスティックが、あそびの縁に少し残っても（0.2 mm/s より遅い）、動かしているとはみなさない。"""
    pad = jog.Pad(stream=None)
    pad.translate(2, jog.PAD_AHEAD_AXIS, -round(32767 * 0.28), 0.0)  # あそびの少し外：とても遅い
    assert 0 < abs(pad.velocity()[0]) < jog.PAD_MIN_MM_S and not pad.deflected()
    pad.translate(2, jog.PAD_AHEAD_AXIS, -round(32767 * 0.5), 0.0)
    assert pad.deflected()


def test_a_controller_unplugged_mid_session_ends_the_jog():
    import os

    read_end, write_end = os.pipe()
    pad = jog.Pad(os.fdopen(read_end, "rb", buffering=0))
    os.close(write_end)  # 外れた（読むと 0 バイト）
    assert pad.key() == "q"


def test_commands_carry_gravity_and_the_friction_of_the_direction_each_joint_last_moved():
    """指令には、重さの先回りの補正と、最後に動いた向きの摩擦の半分が入る（本番の流れと同じ式、32/P 倍）。
    止まった関節は来た向きの分を残し、向きが変われば符号が変わる。"""
    import jog
    from repeatability import FRICTION_BASE, FRICTION_GAIN, GRAVITY_GAIN, gravity_torque

    gains = {1: 16, 2: 64, 3: 64, 4: 32}
    # 2026-11-09、4 番の真上でチューブを持った姿勢
    pose = {1: 2582, 2: 2612, 3: 2220, 4: 1731, 5: 1122, 6: 2100}

    def expected(target, sid, direction):
        torque = gravity_torque(target, sid)
        half = (FRICTION_BASE + FRICTION_GAIN * abs(torque)) / 2
        return target[sid] + round((-GRAVITY_GAIN * torque + direction * half) * 32 / gains.get(sid, 32))

    heading: dict[int, int] = {}
    still = jog.compensated(pose, pose, heading, gains)
    assert all(still[sid] == expected(pose, sid, 0) for sid in (1, 2, 3, 4, 5))  # まだ動いていない
    raised = {**pose, 2: pose[2] + 10}
    up = jog.compensated(raised, pose, heading, gains)
    assert heading == {2: 1} and up[2] == expected(raised, 2, 1)
    held = jog.compensated(raised, raised, heading, gains)
    assert held[2] == expected(raised, 2, 1)  # 止まっても、来た向きの分は残す
    lowered = {**raised, 2: raised[2] - 10}
    down = jog.compensated(lowered, raised, heading, gains)
    assert heading[2] == -1 and down[2] == expected(lowered, 2, -1)


def test_the_jog_does_not_leave_the_area_around_the_planned_hole_but_can_come_back():
    """計画の穴の位置から JOG_REACH_MM より外へは出ない。外にいるときも、戻る向きには動ける。"""
    import jog

    edge = jog.JOG_REACH_MM
    assert not jog.leaves_reach(np.array([10.0, -5.0]), np.array([9.0, -5.0]))
    assert jog.leaves_reach(np.array([edge + 1.0, 0.0]), np.array([edge, 0.0]))
    assert not jog.leaves_reach(np.array([18.0, -69.0]), np.array([18.0, -70.0]))  # 外から戻る


def test_the_taught_position_is_the_latest_release_depth_mark_for_the_hole_and_the_twist(tmp_path):
    """残した正解は、同じ穴を同じひねりで「放す深さで真上」として残した、いちばん新しい行。前の日の記録
    からも探すが、決めた時刻より前の行と、別の置き方の棚で残した行は使わない。"""
    import csv as _csv
    from datetime import datetime as _dt

    import jog

    deep, day = jog.LABELS["2"], "2026-11-12T10:00:0"
    rows = [{"kind": "mark", "hole": "4", "label": deep, "roll": "-87.2", "measured_at": day + "1"},
            {"kind": "mark", "hole": "4", "label": jog.LABELS["1"], "roll": "-87.2",
             "measured_at": day + "2"},
            {"kind": "mark", "hole": "4", "label": deep, "roll": "92.8", "measured_at": day + "3"},
            {"kind": "drop", "hole": "4", "label": "", "roll": "-87.2", "measured_at": day + "4"},
            {"kind": "mark", "hole": "4", "label": deep, "roll": "-86.0", "measured_at": day + "5"},
            {"kind": "mark", "hole": "5", "label": deep, "roll": "-87.2", "measured_at": day + "6"}]
    for row in rows:
        row["rack"] = "rack_a.json"
    older = [{"kind": "mark", "hole": "7", "label": deep, "roll": "-87.2", "rack": "rack_a.json",
              "measured_at": "2026-11-11T09:00:00"},
             {"kind": "mark", "hole": "8", "label": deep, "roll": "-87.2", "rack": "rack_a.json",
              "measured_at": "2026-11-09T22:43:11"}]  # 8 番は、爪を直す前の記録
    for name, content in ((f"jog_tube_{_dt.now():%Y%m%d}.csv", rows), ("jog_tube_20261111.csv", older)):
        with (tmp_path / name).open("w", newline="", encoding="utf-8") as handle:
            writer = _csv.DictWriter(handle, fieldnames=jog.FIELDS)
            writer.writeheader()
            writer.writerows(content)
    assert jog.taught_row(4, -87.2, tmp_path)["measured_at"] == day + "5"
    assert jog.taught_row(6, -87.2, tmp_path) is None
    # 前の日の記録からも探す
    assert jog.taught_row(7, -87.2, tmp_path)["measured_at"] == "2026-11-11T09:00:00"
    assert jog.taught_row(8, -87.2, tmp_path) is None  # 決めた時刻より前
    assert jog.taught_row(4, -87.2, tmp_path, rack="rack_b.json") is None  # 別の置き方の棚


def test_going_back_to_the_taught_position_rises_out_of_the_hole_moves_across_then_lowers():
    """穴の中にいれば先に上げ、上の板より GO_ABOVE_MM 上の高さで横に動き、最後に正解の深さへ下ろす。1 回に
    進む量は、決めた速さ × PAD_STEP_S を超えない。"""
    import jog

    plate, goal, goal_tip = 55.0, np.array([5.0, -8.0]), 50.0
    path = jog.go_path(np.array([0.0, 0.0]), plate - 5.0, goal, goal_tip, plate)
    tips = [tip for _, tip in path]
    first_across = next(k for k, (offset, _) in enumerate(path) if np.linalg.norm(offset) > 0)
    assert all(abs(tip - (plate + jog.GO_ABOVE_MM)) < 1e-9 for tip in tips[first_across:first_across + 3])
    assert all(np.linalg.norm(offset) == 0 for offset, _ in path[:first_across])  # 上げる間は横に動かない
    assert np.allclose(path[-1][0], goal) and abs(path[-1][1] - goal_tip) < 1e-9
    previous = (np.array([0.0, 0.0]), plate - 5.0)
    for offset, tip in path:
        assert np.linalg.norm(offset - previous[0]) <= jog.GO_MM_S * jog.PAD_STEP_S + 1e-9
        assert abs(tip - previous[1]) <= jog.GO_RISE_MM_S * jog.PAD_STEP_S + 1e-9
        previous = (offset, tip)
