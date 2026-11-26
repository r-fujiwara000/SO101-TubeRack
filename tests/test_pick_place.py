"""つかむ動作の指令列が、速度の上限と補正の決まりを守っていることを、実機なしで確かめる。"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "so101" / "so101_new_calib.xml"

pytestmark = pytest.mark.skipif(
    not MODEL.exists(), reason="公式モデルが未取得（scripts/fetch_model.sh で取得する）"
)


def _runner():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("pick_place_run", ROOT / "scripts" / "pick_place_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("compensate, directional", [(False, False), (True, False), (True, True)])
def test_every_step_stays_under_the_speed_limit(compensate, directional):
    """どの指令列でも、1刻みの移動が速度の上限を超えない。

    向きの補正は、関節が折り返す所で符号が反転する。一度に反転させると指令が跳び、
    上限 400 カウント/秒を超えていた（2026-09-28、検査が止めた）。
    """
    ppr = _runner()
    points = ppr.dense_path(compensate, directional)
    limit = ppr.SMOOTH_SPEED * ppr.DT
    for a, b in zip(points[:-1], points[1:], strict=True):
        for sid in a:
            assert abs(b[sid] - a[sid]) <= limit, f"ID={sid} が 1 刻みで {abs(b[sid] - a[sid])} カウント動く"


def test_direction_aware_correction_adds_half_the_friction_at_the_grasp():
    """つかむ点では、向きの補正が「重力の分 ＋ 摩擦の半分」になっている。

    肩は上がってきて（生値が増える向き）つかむ点に着くので、手前で止まる分を足す。
    """
    ppr = _runner()
    wanted, stops = ppr.dense_wanted()
    grasp = dict(stops)
    index = next(i for i, label in stops if label == "閉じる")
    assert grasp[index] == "閉じる"
    gravity = ppr.dense_path(True, False)[index]
    directional = ppr.dense_path(True, True)[index]
    torque = ppr.gravity_torque(wanted[index], 2)
    half = (ppr.FRICTION_BASE + ppr.FRICTION_GAIN * abs(torque)) / 2
    assert directional[2] - gravity[2] == pytest.approx(half, abs=1.0)


def test_uncompensated_path_is_the_wanted_path():
    """補正なしの指令列は、狙いの姿勢の列そのもの。書き換えてもキャッシュを汚さない。"""
    ppr = _runner()
    wanted, _ = ppr.dense_wanted()
    points = ppr.dense_path(False)
    assert points == wanted
    points[0][2] += 999
    assert ppr.dense_wanted()[0][0][2] != points[0][2]


def test_learned_trim_can_be_limited_to_one_day(tmp_path, monkeypatch):
    # 別の日に学んだ上乗せを固定して使うため、日付を指定したらその日の記録だけから学ぶ
    runner = _runner()
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    header = "measured_at,variant,index,label,joint,wanted,commanded,arrived,tip_error_mm\n"
    (raw / "pick_place_t_smooth_20261006_directional.csv").write_text(
        header + "2026-10-06,directional,74,閉じる,2,2500,2500,2504,0.9\n", encoding="utf-8")
    (raw / "pick_place_t_smooth_20261007_directional.csv").write_text(
        header + "2026-10-07,directional,74,閉じる,2,2500,2500,2510,2.0\n", encoding="utf-8")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    assert runner.learned_trim(1, "t", "20261006")[74][2] == pytest.approx(-4.0)
    assert runner.learned_trim(1, "t")[74][2] == pytest.approx(-7.0)


def test_stream_speeds_let_each_step_arrive_just_in_time():
    # 点ごとの速さは、次の点を送るまでの間にちょうど着く速さ。速すぎると着いて止まり、進んでは止まるになる
    runner = _runner()
    points = [{1: 2000, 2: 2500}, {1: 2012, 2: 2500}, {1: 2015, 2: 2497}]
    speeds = runner.stream_speeds(points, dt=0.06, margin=1.0, floor=20, ceiling=400)
    assert speeds[0] == {1: 20, 2: 20}  # 最初の点は動かないので下限
    assert speeds[1] == {1: 200, 2: 20}  # 12 カウント ÷ 0.06 秒
    assert speeds[2] == {1: 50, 2: 50}


def test_stream_speeds_on_the_real_path_never_exceed_the_limit_or_fall_behind():
    runner = _runner()
    dense = runner.dense_path(compensate=True, directional=True)
    speeds = runner.stream_speeds(dense)
    for k in range(1, len(dense)):
        for sid in dense[k]:
            step = abs(dense[k][sid] - dense[k - 1][sid])
            assert runner.STREAM_FLOOR <= speeds[k][sid] <= runner.SMOOTH_SPEED
            assert speeds[k][sid] * runner.DT >= step  # 間に合う速さになっている


def test_split_path_keeps_every_original_point_and_the_dwell_time():
    # 点の間を割っても、元の点は parts 倍の番号にそのまま残り、止まっている時間は変わらない
    runner = _runner()
    points = [{1: 0}, {1: 6}, {1: 6}, {1: 6}, {1: 0}]
    split = runner.split_path(points, 3)
    assert len(split) == 3 * (len(points) - 1) + 1
    assert all(split[3 * i] == p for i, p in enumerate(points))
    assert split[1:3] == [{1: 2}, {1: 4}]
    assert split[3:10] == [{1: 6}] * 7  # 元の 3 点ぶんの止まり（2 区間 × 3 + 1）


def test_scurve_starts_and_ends_slowly_and_never_outruns_the_linear_speed(monkeypatch):
    # なめらかにつなぐ形は、両端で速さ 0 に近く、1 刻みの進みが一定の速さの形を超えない（速度の上限を守る）
    runner = _runner()
    monkeypatch.setattr(runner, "PROFILE", "scurve")
    for steps in (2, 6, 40):
        s = runner.time_scaling(steps, dt=0.06, ramp=0.3)
        moves = [b - a for a, b in zip([0.0] + s[:-1], s, strict=True)]
        assert s[-1] == 1.0 and all(m >= 0 for m in moves)
        assert max(moves) <= 1 / steps + 1e-9
        if steps >= 6:  # 2 刻みの短い区間は、両端に点が 1 つしか取れない
            assert moves[0] < 0.5 / steps and moves[-1] < 0.5 / steps


def test_linear_profile_is_unchanged(monkeypatch):
    runner = _runner()
    monkeypatch.setattr(runner, "PROFILE", "linear")
    assert runner.time_scaling(4) == [0.25, 0.5, 0.75, 1.0]


def test_compensation_scales_inversely_with_the_gains_written_while_streaming():
    runner = _runner()
    assert runner.comp_scale({1: 16, 2: 64, 3: 64, 4: 32}) == {1: 2.0, 2: 0.5, 3: 0.5}
    assert set(runner.GAINS) <= set(runner.MEASURED_JOINTS)
    assert all(1 <= gain <= 64 for gain in runner.GAINS.values())  # set_gain.py が試験で許す範囲


def test_grip_check_goes_straight_down_and_back(monkeypatch):
    runner = _runner()
    monkeypatch.setattr(runner, "GRIP_CHECK", 15.0)
    legs = runner.waypoints()
    assert [label for label, _, _ in legs] == ["待機", "下ろす", "閉じる", "開く", "待機"]
    assert len({(x, y) for _, (x, y, _), _ in legs}) == 1  # 前後・左右には動かない
    assert legs[2][1][2] - runner.TABLE_Z == 15.0 and legs[2][2] == runner.GRIP_CHECK_CLOSE


def test_grip_lift_holds_at_the_top_before_putting_it_back(monkeypatch):
    runner = _runner()
    monkeypatch.setattr(runner, "GRIP_CHECK", 15.0)
    monkeypatch.setattr(runner, "GRIP_LIFT", True)
    runner.dense_wanted.cache_clear()
    try:
        labels = [label for label, _, _ in runner.waypoints()]
        assert labels == ["待機", "下ろす", "閉じる", "持ち上げる", "保つ", "下ろす", "開く", "待機"]
        points, stops = runner.dense_wanted()
        assert [label for _, label in stops] == ["閉じる", "保つ", "開く", "待機"]
        top = dict((label, index) for index, label in stops)["保つ"]
        hold = round(runner.HOLD_S / runner.DT)
        assert all(points[k] == points[top] for k in range(top - hold, top + 1))  # 上で HOLD_S 秒止まる
        assert points[top + 5] != points[top]  # そのあと下ろす
    finally:
        runner.dense_wanted.cache_clear()


def test_standby_and_via_change_only_where_the_arm_waits_and_how_it_carries(monkeypatch):
    runner = _runner()
    usual = runner.waypoints()
    monkeypatch.setattr(runner, "STANDBY", (runner.PAN_AXIS_X + 120.0, -100.0))
    monkeypatch.setattr(runner, "VIA", (runner.PAN_AXIS_X + 150.0, 0.0, 80.0))
    legs = runner.waypoints()
    labels = [label for label, _, _ in legs]
    assert labels.index("中継") == labels.index("持ち上げる") + 1  # 持ち上げた直後に通る
    assert legs[0][1][:2] == legs[-1][1][:2] == (runner.PAN_AXIS_X + 120.0, -100.0)  # 待機は最初と最後
    assert legs[labels.index("中継")][1][2] - runner.TABLE_Z == 80.0
    between = [leg for leg in legs if leg[0] not in ("待機", "中継")]
    assert between == [leg for leg in usual if leg[0] != "待機"]  # ほかの点は変わらない


def test_travel_legs_can_be_made_faster_without_touching_the_grasp(monkeypatch):
    runner = _runner()
    monkeypatch.setattr(runner, "VIA", (runner.PAN_AXIS_X + 170.0, -60.0, 70.0))
    runner.dense_wanted.cache_clear()
    try:
        slow, slow_stops = runner.dense_wanted()
        monkeypatch.setattr(runner, "TRAVEL_SPEED", 1.5)
        runner.dense_wanted.cache_clear()
        fast, fast_stops = runner.dense_wanted()
    finally:
        runner.dense_wanted.cache_clear()
    assert len(fast) < 0.9 * len(slow)
    at_slow, at_fast = ({label: index for index, label in stops} for stops in (slow_stops, fast_stops))
    # 閉じ切ってから開き切るまでのうち、運ぶ区間だけが短くなる。止まる姿勢は変わらない
    assert at_fast["開く"] - at_fast["閉じる"] < at_slow["開く"] - at_slow["閉じる"]
    assert slow[at_slow["閉じる"]] == fast[at_fast["閉じる"]]
    assert slow[at_slow["開く"]] == fast[at_fast["開く"]] and slow[-1] == fast[-1]
    # つかむ所へ下ろす区間（閉じ切る直前まで）の点の数は同じ：つかむ前後は速くしない
    lowering = [next(i for i, point in enumerate(path) if point == path[at["閉じる"]]) - at["閉じる"]
                for path, at in ((slow, at_slow), (fast, at_fast))]
    assert lowering[0] == lowering[1]
    for before, after in zip(fast[:-1], fast[1:], strict=True):  # 速くした区間でも、1 刻みは上限の 1.5 倍まで
        assert all(abs(after[sid] - before[sid]) <= runner.MAX_STEP[sid] * 1.5 + 1 for sid in before)


def test_poses_can_be_shown_on_the_way_and_the_arm_comes_back_through_the_via(monkeypatch):
    runner = _runner()
    monkeypatch.setattr(runner, "VIA", (runner.PAN_AXIS_X + 145.0, -122.0, 70.0))
    upright = (runner.PAN_AXIS_X + 200.0, -170.0, 100.0, 90.0, -90.0, 1.0)
    # 起こして、そのまま下げる
    monkeypatch.setattr(runner, "SHOW", [upright, (*upright[:2], 80.0, *upright[3:])])
    monkeypatch.setattr(runner, "ROLL_DEG", 30.0)
    labels = [label for label, _, _ in runner.waypoints()]
    at = labels.index("見せる1")
    assert labels[at - 1:at + 4] == ["中継", "見せる1", "見せる2", "中継", "運ぶ"]
    tilt, twist = runner.pitches(), runner.rolls()
    assert tilt[at:at + 2] == [90.0, 90.0] and twist[at:at + 2] == [-90.0, -90.0]
    assert tilt[at - 1] == tilt[at + 2] == runner.PITCH_PICK and twist[at - 1] == twist[at + 2] == 30.0
    heights = [target[2] - runner.TABLE_Z for _, target, _ in runner.waypoints()[at:at + 2]]
    assert heights == [100.0, 80.0]
    held = [grip for _, _, grip in runner.waypoints()[at - 1:at + 3]]
    assert held == [runner.GRIP_CLOSE] * 4  # 持ったまま
    monkeypatch.setattr(runner, "VIA", None)  # 中継の点がなければ、持ち上げた所から直接行く
    labels = [label for label, _, _ in runner.waypoints()]
    assert labels[labels.index("見せる1") - 1] == "持ち上げる"


def test_the_whole_motion_can_be_made_faster_but_the_waits_stay(monkeypatch):
    runner = _runner()
    runner.dense_wanted.cache_clear()
    try:
        slow, slow_stops = runner.dense_wanted()
        monkeypatch.setattr(runner, "SPEED_FACTOR", 2.0)
        runner.dense_wanted.cache_clear()
        fast, fast_stops = runner.dense_wanted()
    finally:
        runner.dense_wanted.cache_clear()
    assert 0.45 * len(slow) < len(fast) < 0.75 * len(slow)  # 動く所は半分、待つ所はそのまま
    for path, stops in ((slow, slow_stops), (fast, fast_stops)):
        closed = dict((label, index) for index, label in stops)["閉じる"]
        waited = sum(1 for point in path[:closed + 1] if point == path[closed])
        assert waited >= round(runner.DWELL_S / runner.DT)  # 閉じ切るのを待つ長さは同じ
    for before, after in zip(fast[:-1], fast[1:], strict=True):
        assert all(abs(after[sid] - before[sid]) <= runner.MAX_STEP[sid] * 2.0 + 1 for sid in before)
    assert slow[-1] == fast[-1]


def test_legs_that_turn_a_held_object_are_not_sped_up_past_the_careful_limit(monkeypatch):
    runner = _runner()
    upright = (runner.PAN_AXIS_X + 200.0, -170.0, 140.0, 90.0, -90.0, 1.0)
    monkeypatch.setattr(runner, "SHOW", [upright])
    monkeypatch.setattr(runner, "PICK", (runner.PAN_AXIS_X + 117.0, -182.0))
    monkeypatch.setattr(runner, "PLACE", (runner.PAN_AXIS_X + 117.0, -182.0))
    counts = {}
    try:
        for speed in (1.5, 4.0):
            monkeypatch.setattr(runner, "SPEED_FACTOR", speed)
            runner.dense_wanted.cache_clear()
            points, stops = runner.dense_wanted()
            at = {label: index for index, label in stops}
            counts[speed] = (at["見せる1"] - at["閉じる"], len(points))
    finally:
        runner.dense_wanted.cache_clear()
    # 全体を 4 倍にすると点は減るが、起こす区間（閉じ切ってから縦で止まるまで）は 1.5 倍のときとほぼ同じ
    assert counts[4.0][1] < 0.8 * counts[1.5][1]
    assert counts[4.0][0] > 0.75 * counts[1.5][0]


def test_the_place_side_can_be_high_slow_and_release_only_a_little(monkeypatch):
    """棚に差し込むとき：高い所から、ゆっくり下ろし、少しだけ開いて、横へ離れてから上へ抜く。"""
    runner = _runner()
    usual = runner.waypoints()
    monkeypatch.setattr(runner, "CLEAR_PLACE_MM", 148.0)
    monkeypatch.setattr(runner, "OPEN_PLACE", 2300)
    monkeypatch.setattr(runner, "AWAY", (0.0, 8.0))
    legs = runner.waypoints()
    labels = [label for label, _, _ in legs]
    at = {label: k for k, label in enumerate(labels) if k > labels.index("運ぶ") or label == "運ぶ"}
    assert labels[labels.index("開く") + 1] == "離れる"
    assert [legs[at[name]][1][2] - runner.TABLE_Z for name in ("運ぶ", "退避")] == [148.0, 148.0]
    assert legs[labels.index("持ち上げる")][1] == usual[labels.index("持ち上げる")][1]  # つかむ側は変わらない
    away = legs[at["離れる"]][1]
    assert away[1] - legs[at["開く"]][1][1] == 8.0 and away[2] == legs[at["開く"]][1][2]  # 同じ高さで横へ
    assert legs[at["退避"]][1][:2] == away[:2]  # 離れた所から真上へ
    assert all(grip == 2300 for _, _, grip in legs[at["開く"]:])
    monkeypatch.setattr(runner, "PLACE_SPEED", 0.5)
    runner.dense_wanted.cache_clear()
    try:
        slow, stops_slow = runner.dense_wanted()
        monkeypatch.setattr(runner, "PLACE_SPEED", None)
        runner.dense_wanted.cache_clear()
        usual_speed, stops_usual = runner.dense_wanted()
    finally:
        runner.dense_wanted.cache_clear()
    gap = [dict((label, i) for i, label in stops)["開く"] - dict((label, i) for i, label in stops)["閉じる"]
           for stops in (stops_slow, stops_usual)]
    assert gap[0] > gap[1]  # 差し込む区間だけ、点が多い（遅い）


def test_the_motion_can_stop_at_a_step_and_continue_from_it_later(monkeypatch):
    """穴の手前で止まって見てから、続きを流す。止まった手順と、続きの最初の手順は同じ姿勢。"""
    runner = _runner()
    upright = (runner.PAN_AXIS_X + 255.0, -60.0, 160.0, 90.0, 90.0, 0.0)
    monkeypatch.setattr(runner, "SHOW", [upright, (runner.PAN_AXIS_X + 200.0, -200.0, *upright[2:])])
    monkeypatch.setattr(runner, "ROLL_PLACE", 90.0)
    monkeypatch.setattr(runner, "PITCH_PLACE", 90.0)
    whole = runner.waypoints()
    monkeypatch.setattr(runner, "UNTIL", "見せる2")
    first, first_tilt = runner.waypoints(), runner.pitches()
    monkeypatch.setattr(runner, "UNTIL", None)
    monkeypatch.setattr(runner, "FROM", "見せる2")
    rest, rest_tilt, rest_roll = runner.waypoints(), runner.pitches(), runner.rolls()
    assert [label for label, _, _ in first][-1] == "見せる2" and first[-1] == rest[0]
    assert first + rest[1:] == whole
    assert first_tilt[-1] == rest_tilt[0] == 90.0
    assert rest_roll[:-1] == [90.0] * (len(rest) - 1) and rest_roll[-1] == runner.ROLL_DEG  # 待機で戻す
    assert [label for label, _, _ in rest][:3] == ["見せる2", "運ぶ", "下ろす"]


def test_the_arm_can_end_at_a_different_standby_point(monkeypatch):
    runner = _runner()
    monkeypatch.setattr(runner, "STANDBY", (runner.PAN_AXIS_X + 115.0, -80.0))
    usual = runner.waypoints()
    assert usual[0][1] == usual[-1][1]  # 指定がなければ、始めと同じ所へ戻る
    monkeypatch.setattr(runner, "STANDBY_END", (runner.PAN_AXIS_X + 120.0, 120.0))
    legs = runner.waypoints()
    assert legs[:-1] == usual[:-1]
    assert legs[-1][1][:2] == (runner.PAN_AXIS_X + 120.0, 120.0) and legs[-1][1][2] == usual[-1][1][2]


def test_roll_is_sent_to_the_wrist_and_nowhere_else(monkeypatch):
    runner = _runner()
    flat = runner.to_raw((0.0, -10.0, 35.0, 65.0), runner.GRIP_OPEN)
    monkeypatch.setattr(runner, "ROLL_DEG", 90.0)
    turned = runner.to_raw((0.0, -10.0, 35.0, 65.0), runner.GRIP_OPEN)
    assert turned[5] - flat[5] == 1024  # 90° は 1024 カウント
    assert all(turned[sid] == flat[sid] for sid in flat if sid != 5)


def test_the_wrist_is_twisted_only_while_carrying_to_the_place_side(monkeypatch):
    runner = _runner()
    assert set(runner.rolls()) == {runner.ROLL_DEG}  # 指定がなければ、ひねりは最初から最後まで同じ
    monkeypatch.setattr(runner, "ROLL_DEG", 30.0)
    monkeypatch.setattr(runner, "ROLL_PLACE", -60.0)
    monkeypatch.setattr(runner, "VIA", (runner.PAN_AXIS_X + 150.0, 0.0, 80.0))
    labels = [label for label, _, _ in runner.waypoints()]
    twist = runner.rolls()
    place_side = [labels[k] for k, value in enumerate(twist) if value == -60.0]
    assert place_side == ["運ぶ", "下ろす", "開く", "退避"]
    assert twist[labels.index("中継")] == twist[0] == twist[-1] == 30.0
    runner.dense_wanted.cache_clear()
    try:
        points, stops = runner.dense_wanted()
        wrist = [point[5] for point in points]
        at = {label: index for index, label in stops}
        assert wrist[at["閉じる"]] == round(runner.CENTER[5] + 30.0 / runner.STEP)
        assert wrist[at["開く"]] == round(runner.CENTER[5] - 60.0 / runner.STEP)
        assert wrist[-1] == wrist[0]  # 待機へ戻る間に、ひねりも戻る
        # 途中で跳ばない（1 刻みの上限の中で、少しずつひねる）
        assert max(abs(b - a) for a, b in zip(wrist[:-1], wrist[1:], strict=True)) <= runner.MAX_STEP[5]
    finally:
        runner.dense_wanted.cache_clear()


def test_tilt_is_applied_only_on_the_side_it_was_asked_for(monkeypatch):
    runner = _runner()
    monkeypatch.setattr(runner, "PITCH_PLACE", 10.0)
    monkeypatch.setattr(runner, "PLACE_MM", 28.0)
    legs, tilt = runner.waypoints(), runner.pitches()
    labels = [label for label, _, _ in legs]
    assert len(tilt) == len(legs)
    assert [labels[k] for k, value in enumerate(tilt) if value == 10.0] == ["運ぶ", "下ろす", "開く", "退避"]
    heights = [round(target[2] - runner.TABLE_Z) for _, target, _ in legs]
    assert heights[labels.index("閉じる")] == round(runner.GRASP_MM)  # つかむ高さは変わらない
    assert heights[labels.index("開く")] == 28


def test_push_keeps_the_gripper_closed_and_moves_level(monkeypatch):
    runner = _runner()
    monkeypatch.setattr(runner, "STANDBY", (runner.PAN_AXIS_X + 115.0, -80.0))
    monkeypatch.setattr(runner, "PUSH", (runner.PAN_AXIS_X + 126.0, 114.0, runner.PAN_AXIS_X + 79.0, 105.0))
    legs = runner.waypoints()
    labels = [label for label, _, _ in legs]
    assert labels == ["待機", "押す場所の上", "下ろす", "押す", "上げる", "待機"]
    assert {grip for _, _, grip in legs} == {runner.GRIP_CLOSE}  # 開かない
    down, pushed = legs[labels.index("下ろす")][1], legs[labels.index("押す")][1]
    assert down[2] == pushed[2] and down[:2] != pushed[:2]  # 同じ高さのまま横へ動く
    assert set(runner.pitches()) == {runner.PITCH_PICK}


def test_smooth_path_starts_and_stops_gently_and_all_joints_arrive_together():
    sys.path.insert(0, str(ROOT / "scripts"))
    import safe_move

    start = {1: 2000, 2: 2300, 3: 2300, 4: 2900, 5: 2105, 6: 2020}
    goal = {1: 2600, 2: 2350, 5: 2500}
    points = safe_move.smooth_path(start, goal)
    assert points[-1] == {**start, **goal}
    path = [start, *points]
    steps = [max(abs(b[sid] - a[sid]) for sid in start) for a, b in zip(path[:-1], path[1:], strict=True)]
    assert max(steps) <= safe_move.STREAM_MAX_STEP  # どの刻みも上限を超えない
    assert steps[0] <= 2 and steps[-1] <= 2 and max(steps) >= 5  # 出だしと終わりはゆっくり、途中は速い
    # 同時に着く：どの時点でも、各関節の進み具合がほぼ同じ
    for point in points[len(points) // 3::len(points) // 3]:
        shares = [(point[sid] - start[sid]) / (goal[sid] - start[sid]) for sid in goal]
        assert max(shares) - min(shares) < 0.05


def test_the_taught_point_is_the_lowest_point_of_the_fixed_jaw():
    """工具を真下に向けると、固定側の爪の先は、先端の目印の約 6.3 mm 下、横は 1.5 mm 以内に来る。"""
    import camera_align
    import teach_point

    for roll in (0.0, 90.0):
        raw, _ = camera_align.pose_raw(200.0, -30.0, 60.0, roll, 0.0)
        forward, left, height = teach_point.jaw_tip(raw)
        assert math.hypot(forward - 200.0 * math.cos(math.radians(-30.0)),
                          left - 200.0 * math.sin(math.radians(-30.0))) < 1.5
        assert 5.5 < 60.0 - height < 7.0


def test_the_grip_closes_quickly_to_near_the_tube_then_slowly_whatever_the_speed(monkeypatch):
    """寄せるまでは普段の速さ、そこからはゆっくり閉じる。全体を 3 倍にしても、ゆっくりの区間は速くしない。"""
    runner = _runner()
    monkeypatch.setattr(runner, "CLOSE_NEAR", 2350)
    monkeypatch.setattr(runner, "CLOSE_RATE", 150.0)
    labels = [label for label, _, _ in runner.waypoints()]
    assert labels[labels.index("下ろす") + 1:labels.index("下ろす") + 3] == ["寄せる", "閉じる"]
    durations = {}
    for speed in (1.0, 3.0):
        monkeypatch.setattr(runner, "SPEED_FACTOR", speed)
        runner.dense_wanted.cache_clear()
        try:
            points, stops = runner.dense_wanted()
        finally:
            runner.dense_wanted.cache_clear()
        grip = [p[6] for p in points]
        near = grip.index(2350)
        closed = grip.index(runner.GRIP_CLOSE)
        durations[speed] = (closed - near) * runner.DT
        steps = [abs(b - a) for a, b in zip(grip[near:closed], grip[near + 1:closed + 1], strict=True)]
        assert max(steps) <= 150.0 * runner.DT + 1  # ゆっくりの区間は、毎秒 150 カウントを超えない
        assert "寄せる" not in dict((label, i) for i, label in stops)  # 寄せた所では止まって待たない
    assert abs(durations[1.0] - durations[3.0]) < 0.1  # 速さの倍率に関係なく同じ


# ---- 止まらずに通る点・関節をつなぐ区間・放す前の読み（2026-11-12）----
SEAT_RACK = ROOT / "data" / "raw" / "rack_20261104_2038.json"


def _seat_runner(high: float = 220.0, hole: int = 4, flyby: bool = True):
    """pick_tube.py --seat と同じ組み方の動き：皿の 1 本をつかみ、真上へ 70 mm →（関節をつなぎ、旋回を遅らせて
    起こしながら）穴の真上 high mm → 真下へ、先が上の板の SEAT_DEPTH_MM 下まで → 放す。棚は 2026-11-04 の
    置き方の hole 番目（0 始まり）。つかむチューブは 2026-11-12 14:28 の回の値。flyby が False なら、通過点を
    使わず、どの経由点でも止まる。"""
    import json

    runner = _runner()  # scripts を読み込み先に足す（下の import より先に）
    import pick_tube as pt
    from arm import PAN_AXIS_X
    from repeatability import _scene

    model, data = _scene()
    rack = {**json.loads(SEAT_RACK.read_text(encoding="utf-8")), "filled": []}
    place = pt.rack_plan(tuple(rack["holes"][hole]), pt.RACK_STAND_ROLL_DEG, 20.0, model, data)
    runner.PROFILE = "scurve"
    runner.PICK, runner.PLACE = (PAN_AXIS_X + 162.7, 116.2), (PAN_AXIS_X + place["forward"], place["left"])
    runner.STANDBY, runner.STANDBY_MM = (PAN_AXIS_X + 130.0, -68.0), 70.0
    runner.ROLL_DEG, runner.ROLL_PLACE = -121.6, place["roll"]
    runner.PITCH_PICK, runner.PITCH_PLACE = 0.0, place["pitch"]
    runner.GRASP_MM, runner.CLEAR_MM, runner.CLEAR_PLACE_MM = 19.6, pt.SEAT_LIFT_MM, place["above"]
    runner.PLACE_MM = pt.RACK_TOP_MM - pt.SEAT_DEPTH_MM + pt._grip_from_tip(20.0)
    runner.SHOW = [(PAN_AXIS_X + place["forward"], place["left"], high, place["pitch"], place["roll"], 0.0)]
    runner.GRIP_CLOSE, runner.OPEN_PLACE, runner.PLACE_SPEED = 2020, pt.RACK_OPEN, pt.RACK_INSERT_SPEED
    runner.SPEED_FACTOR, runner.CAREFUL_SPEED, runner.SMOOTH_SPEED = 3.0, 3.0, 1200
    runner.FLYBY = frozenset({"持ち上げる", "見せる1", "運ぶ"} if flyby else ())
    runner.JOINT_LEGS = frozenset({"見せる1"})
    runner.PAN_DELAY, runner.PLACE_HOLD_S, runner.UNTIL = pt.SEAT_PAN_DELAY, pt.SEAT_HOLD_S, "開く"
    runner.EXTRA = ({**pt.rack_obstacles(rack)[0], "clear": pt.SEAT_BOARD_CLEAR_MM},)
    runner.HELD_SHIFT = 20.0
    runner.dense_wanted.cache_clear()
    return runner


def _slowest_at_joins(runner) -> list[int]:
    """閉じてから、下ろし終わって止まって読む（放す前）までの間の、区間の切れ目ごとの、前後 5 刻みの中で
    いちばん遅い刻みの動き（腕の関節の 1 刻みの移動の最大[カウント]）。止まる経由点では 0〜1 になる。"""
    wanted, stops = runner.dense_wanted()
    labels = runner.dense_labels()
    closed = next(i for i, name in stops if name == "閉じる")
    held = next(i for i, name in stops if name == "放す前") - max(1, round(runner.PLACE_HOLD_S / runner.DT))
    step = [max(abs(wanted[i + 1][sid] - wanted[i][sid]) for sid in (1, 2, 3, 4, 5))
            for i in range(len(wanted) - 1)]
    joins = [i for i in range(closed + 1, held - 1) if labels[i] != labels[i + 1]]
    return [min(step[max(closed, j - 5):min(held, j + 6)]) for j in joins]


def test_flyby_points_are_passed_without_stopping():
    """つかんでから底の手前まで、区間の切れ目（持ち上げた所・穴の真上・運ぶ所）で腕は止まらない。通過点を
    使わなければ、どの切れ目でも止まる（今までの動き方）。"""
    flowing = _slowest_at_joins(_seat_runner())
    stopping = _slowest_at_joins(_seat_runner(flyby=False))
    assert len(flowing) == 3 and min(flowing) >= 2  # 持ち上げる・見せる1・運ぶの切れ目で止まらない
    assert len(stopping) == 3 and max(stopping) <= 1  # 通過点を使わなければ、どの切れ目でも止まる


def test_after_the_overlap_the_descent_into_the_hole_is_straight_down():
    """通過点で重ねたあとの「下ろす」区間は、もとの区間と同じ真下の線をたどり、放す高さで止まる。"""
    import mujoco
    import numpy as np

    runner = _seat_runner()
    from arm import TABLE_Z
    from safe_move import raw_to_angles

    wanted, stops = runner.dense_wanted()
    labels = runner.dense_labels()
    closed = next(i for i, name in stops if name == "閉じる")
    model, data = runner._scene()
    tips = []
    for index in [i for i, name in enumerate(labels) if name == "下ろす" and i > closed]:
        for joint, angle in raw_to_angles(wanted[index]).items():
            data.qpos[model.joint(joint).qposadr] = math.radians(angle)
        mujoco.mj_forward(model, data)
        tips.append(data.site("gripperframe").xpos * 1000)
    tips = np.array(tips)
    assert len(tips) > 10
    assert np.linalg.norm(tips[:, :2] - tips[-1, :2], axis=1).max() < 0.5
    assert tips[-1, 2] - TABLE_Z == pytest.approx(runner.PLACE_MM, abs=1.0)
    assert np.all(np.diff(tips[:, 2]) <= 0.01)  # 上がらずに下りる


def test_a_joint_leg_keeps_every_joint_between_its_ends_and_the_pan_waits(monkeypatch):
    """関節をつなぐ区間の姿勢は、どの関節も両端の値の間にあり、旋回だけは PAN_DELAY までは動かない。"""
    runner = _runner()
    monkeypatch.setattr(runner, "PAN_DELAY", 0.35)
    a = {1: 1700, 2: 2470, 3: 2018, 4: 3066, 5: 721, 6: 2020}
    b = {1: 2573, 2: 2298, 3: 2244, 4: 1982, 5: 1058, 6: 2020}
    poses = [runner._joint_pose(a, b, k / 100) for k in range(101)]
    for pose in poses:
        for sid in a:
            assert min(a[sid], b[sid]) <= pose[sid] <= max(a[sid], b[sid])
    assert all(pose[1] == a[1] for pose, k in zip(poses, range(101), strict=True) if k <= 35)
    assert poses[-1] == b and poses[50][2] == round(a[2] + (b[2] - a[2]) * 0.5)


def test_flyby_and_joint_legs_keep_every_step_under_the_speed_limit():
    """通過点で 2 つの区間を重ねても、旋回を遅らせて速く回しても、指令の 1 刻みは速さの上限を超えない
    （重力と摩擦の先回りを足した指令で見る）。"""
    runner = _seat_runner()
    points = runner.dense_path(True, True)
    limit = runner.SMOOTH_SPEED * runner.DT
    for a, b in zip(points[:-1], points[1:], strict=True):
        for sid in a:
            assert abs(b[sid] - a[sid]) <= limit, f"ID={sid} が 1 刻みで {abs(b[sid] - a[sid])} カウント動く"


def test_flyby_is_refused_where_the_arm_has_to_stop(monkeypatch):
    """開け閉めする点、2 回出る名前、最初と最後の点、止まって待つ点は、止まらずに通る点にできない。"""
    runner = _runner()
    legs = runner.waypoints()
    for label, words in (("閉じる", "開け閉め"), ("下ろす", "2 回"), ("待機", "2 回")):
        monkeypatch.setattr(runner, "FLYBY", frozenset({label}))
        assert any(words in problem for problem in runner._blend_problems(legs)), label
    # 次の区間で爪を開く点（置く側の「下ろす」）を重ねると、止まりきる前に開き始める
    monkeypatch.setattr(runner, "FROM", "持ち上げる")
    monkeypatch.setattr(runner, "FLYBY", frozenset({"下ろす"}))
    assert any("次でグリッパを開け閉め" in problem for problem in runner._blend_problems(runner.waypoints()))
    monkeypatch.setattr(runner, "FROM", None)
    monkeypatch.setattr(runner, "FLYBY", frozenset({"持ち上げる"}))
    monkeypatch.setattr(runner, "LIFT_HOLD_S", 0.5)
    assert any("止まって待つ" in problem for problem in runner._blend_problems(legs))
    runner.dense_wanted.cache_clear()
    with pytest.raises(ValueError):
        runner.dense_wanted()
    runner.dense_wanted.cache_clear()


def test_the_reading_before_release_is_taken_still_holding_the_tube():
    """下ろし終わったら、開く前に止まって読む（放す前）。そのときグリッパはまだ閉じていて、腕は止まっている。"""
    runner = _seat_runner()
    wanted, stops = runner.dense_wanted()
    names = [name for _, name in stops]
    assert names[:3] == ["閉じる", "放す前", "開く"] and set(names[3:]) <= {"開く"}  # 開いて待つ所と、最後
    held = dict((name, i) for i, name in stops)["放す前"]
    count = round(runner.PLACE_HOLD_S / runner.DT)
    assert wanted[held][6] == runner.GRIP_CLOSE
    assert all(wanted[i] == wanted[held] for i in range(held - count + 1, held + 1))


def test_the_check_on_the_sent_points_refuses_a_held_tube_crossing_low_over_the_rack():
    """穴の真上を先端 220 mm にすれば、送る点のどこでも腕と持ったチューブは物から離れている。160 mm だと、
    起こしながら棚の上へ入る所で、持ったチューブが棚の板に寄るので止める（経由点の間の検査では見えない）。"""
    assert _seat_runner(high=220.0).dense_problems() == []
    found = _seat_runner(high=160.0).dense_problems()
    assert found and "持ったチューブが棚の板" in found[0]


def test_the_check_on_the_sent_points_sees_the_arm_near_an_extra_obstacle():
    """EXTRA に置いた物に、送る点の途中で腕が近づけば止める（つかむ所の上、まだチューブを持たずに下りてくる
    所の 40 mm 上に、小さな箱を置いた）。"""
    runner = _seat_runner()
    from arm import PAN_AXIS_X

    x, left = runner.PICK
    box = {"name": "置いた箱", "type": "box", "size": (10.0, 10.0, 10.0),
           "pos": (x - PAN_AXIS_X, left, runner.CLEAR_MM + 40.0), "clear": 50.0}
    runner.EXTRA = (*runner.EXTRA, box)
    found = runner.dense_problems()
    assert found and "腕が置いた箱" in found[0]


# ---- 固定した待機から始める（--start-pose、2026-11-16）
START = {1: 2429, 2: 2196, 3: 2336, 4: 3056, 5: 853, 6: 2700}  # data/raw/start_pose_20261116.json
OFFSETS = {1: 30, 2: -30, 3: 30, 4: 30, 5: -30}


def _fixed_start(runner, start=START):
    """pick_tube の棚の回と同じく、皿の側（STANDBY_BACK）の経由点から始まる経路にし、今までの列を返してから、
    固定した待機から始めるようにする。"""
    from arm import PAN_AXIS_X

    runner.STANDBY = (PAN_AXIS_X + 120.0, 120.0)
    runner.dense_wanted.cache_clear()
    old, old_stops = runner.dense_wanted()
    old_labels = runner.dense_labels()
    runner.START_POSE = dict(start)
    runner.dense_wanted.cache_clear()
    return old, old_stops, old_labels


def test_a_fixed_start_adds_a_joint_leg_in_front_and_leaves_the_old_targets_unchanged():
    """狙い 0 は固定した待機の 6 値そのもの。そこから旧狙い 0 の手前まで関節をつなぐ点が前に付き、
    後ろは今までの列と 1 点も変わらない（補正前の狙い）。
    止まって読む点の番号は、前に付いた点の数だけずれる。"""
    runner = _seat_runner()
    old, old_stops, old_labels = _fixed_start(runner)
    new, new_stops = runner.dense_wanted()
    labels = runner.dense_labels()
    k = len(new) - len(old)
    assert new[0] == START and labels[0] == "開始"
    assert new[k:] == old and labels[k:] == old_labels
    assert set(labels[1:k]) == {"皿の側へ"} and new_stops == [(i + k, name) for i, name in old_stops]
    leg = [*new[:k], old[0]]
    steps = [max(abs(b[sid] - a[sid]) for sid in a) for a, b in zip(leg[:-1], leg[1:], strict=True)]
    for a, b in zip(leg[:-1], leg[1:], strict=True):
        for sid in a:
            assert abs(b[sid] - a[sid]) <= runner.MAX_STEP[sid] * runner.SPEED_FACTOR
            assert min(START[sid], old[0][sid]) <= b[sid] <= max(START[sid], old[0][sid])
    assert steps[-1] < max(steps) / 2  # 旧狙い 0 へは減速して入り、そこで止まってから今までの経路が始まる


def test_target_0_of_a_fixed_start_does_not_depend_on_the_tube():
    firsts = []
    for roll in (-121.6, -80.0):
        runner = _seat_runner()
        runner.ROLL_DEG = roll
        _fixed_start(runner)
        firsts.append(runner.dense_wanted()[0][0])
    assert firsts[0] == firsts[1] == START


@pytest.mark.parametrize("current", [
    # 11-16 に --empty で戻したあとの待機（ひねり +89.7°）と、--hover で来た待機（ひねり 0°）
    {1: 2352, 2: 2216, 3: 2326, 4: 3056, 5: 3126, 6: 2696},
    {1: 2397, 2: 2258, 3: 2281, 4: 3049, 5: 2105, 6: 2700},
])
def test_the_prep_enters_the_start_from_the_same_side_and_hands_over_a_settled_correction(current):
    """準備は、どこから来ても手前の点を通り、開始の姿勢へ同じ向きから入る。最後は摩擦の補正が落ち着くまで止まり、
    その状態から始めた本体の最初の指令は、準備の最後の指令と同じ（指令が跳ばない）。"""
    runner = _seat_runner()
    wanted = runner.prep_targets(current, START, OFFSETS)
    assert wanted[0] == current and wanted[-1] == START
    before = {sid: START[sid] + OFFSETS.get(sid, 0) for sid in START}
    for point in wanted[wanted.index(before):]:
        for sid, offset in OFFSETS.items():
            assert (point[sid] - START[sid]) * offset >= 0  # 手前の点の側から入る
    held, state = runner.settle(wanted, True)
    corrected, end_state = runner.correct_points(held, True)
    assert corrected[-1] == corrected[-2] and end_state == state
    _fixed_start(runner)
    first, _ = runner.correct_points(runner.dense_wanted()[0], True, state)
    assert first[0] == corrected[-1]


def test_the_start_pose_file_puts_the_tip_at_the_standby_with_the_wrist_at_minus_110():
    import json

    runner = _runner()
    from arm import PAN_AXIS_X, TABLE_Z
    from safe_move import raw_to_angles

    data = json.loads((ROOT / "data" / "raw" / "start_pose_20261116.json").read_text(encoding="utf-8"))
    raw = {int(k): v for k, v in data["raw"].items()}
    assert raw == START and {int(k): v for k, v in data["approach_offsets"].items()} == OFFSETS
    tip = runner.tip_mm(raw)
    assert tip[0] - PAN_AXIS_X == pytest.approx(130.0, abs=0.5) and tip[1] == pytest.approx(-68.0, abs=0.5)
    assert tip[2] - TABLE_Z == pytest.approx(70.0, abs=1.0)
    assert raw_to_angles(raw)["wrist_roll"] == pytest.approx(-110.0, abs=0.1)


