"""安全検査そのものが働くことを確かめる（実機なしで通る）。

危ない動作を渡したときに、ちゃんと拒否するかを見る。
これが通らなくなったら、安全装置が壊れている。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "so101" / "so101_new_calib.xml"

pytestmark = pytest.mark.skipif(
    not MODEL.exists(), reason="公式モデルが未取得（scripts/fetch_model.sh で取得する）"
)


def _safe_move():
    spec = importlib.util.spec_from_file_location("safe_move", ROOT / "scripts" / "safe_move.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HOME = {1: 1978, 2: 2477, 3: 1496, 4: 3000, 5: 2155, 6: 2113}


def test_safe_move_accepts_small_move_in_home_pose():
    """待機姿勢の近くで肘を少し動かすのは、通る。"""
    sm = _safe_move()
    goal = dict(HOME)
    goal[3] = HOME[3] + 100
    ok, problems, lowest = sm.check_path(HOME, goal)
    assert ok, problems
    assert lowest > sm.FLOOR_MM


def test_safe_move_rejects_target_outside_measured_range():
    """実測した可動範囲の外は、拒否する。"""
    sm = _safe_move()
    ok, problems, _ = sm.check_path(HOME, {**HOME, 3: 200})
    assert not ok
    assert any("安全範囲" in p for p in problems)


def test_safe_move_rejects_path_that_reaches_the_table():
    """先端が机に近づく経路は、終点が範囲内でも拒否する。"""
    sm = _safe_move()
    # 肘を伸ばすと、終点の関節角は範囲内でも、先端が机に近づく
    goal = {**HOME, 3: 2800}
    ok, problems, lowest = sm.check_path(HOME, goal)
    assert not ok, f"最低高さ {lowest:.0f} mm なのに通ってしまった"
    assert any("机から" in p or "干渉" in p for p in problems)


# 格納してトルクを切ったあと、沈んでグリッパの顎が机に着いた姿勢（2026-09-28 に実測）
RESTING = {1: 1983, 2: 2675, 3: 2192, 4: 3077, 5: 2103, 6: 2823}


def test_safe_move_allows_escape_when_already_touching():
    """すでに机に当たっている姿勢からは、高さが上がる動作だけ許す。"""
    sm = _safe_move()
    ok_up, problems_up, _ = sm.check_path(RESTING, {3: 1592})    # 肘を起こす＝持ち上がる
    ok_down, _, _ = sm.check_path(RESTING, {3: 2250})            # さらに押し込む
    ok_dip, _, _ = sm.check_path(RESTING, {2: 2800})             # 途中で先端が下がる経路
    assert ok_up, f"脱出動作が拒否された: {problems_up}"
    assert not ok_down, "押し込む動作が許可された"
    assert not ok_dip, "途中で先端が下がる経路が許可された"


def test_rejects_poses_that_reach_behind_the_base():
    """台の後ろに決めた距離より深く腕が出る姿勢は拒否する。モデルは後ろに何があるかを知らない。"""
    import mujoco

    sm = _safe_move()
    model = sm.build_model()
    data = mujoco.MjData(model)
    # 可動域いっぱいに後ろへ伸ばした姿勢。旋回軸から 393 mm 後ろまで届き、線（311 mm）を越える
    behind = {1: 1990, 2: 1404, 3: 1038, 4: 2110, 5: 2105, 6: 2700}
    _, hits = sm.inspect(model, data, behind)
    assert any("台の後ろ" in h for h in hits), hits
    # 前に伸ばす姿勢（つかむ動作の待機）は通る
    front = {1: 1990, 2: 2447, 3: 2048, 4: 3033, 5: 2105, 6: 2700}
    _, hits = sm.inspect(model, data, front)
    assert not hits, hits


def test_floor_argument_actually_changes_the_check():
    """--floor が検査に効いていること（受け取るだけで無視しない）。"""
    sm = _safe_move()
    goal = {**HOME, 3: 2340}  # 先端は机から 20 mm まで下がるが、触れはしない姿勢
    strict_ok, _, lowest = sm.check_path(HOME, goal, floor=sm.FLOOR_MM)
    loose_ok, _, _ = sm.check_path(HOME, goal, floor=5.0)
    assert lowest < sm.FLOOR_MM, f"この姿勢では下限を割らない（最低 {lowest:.0f} mm）"
    assert not strict_ok, "既定の下限で通ってしまった"
    assert loose_ok, "下限を下げても通らなかった"


# 待機の場所（2026-10-27 23:02 に読んだ姿勢）。カメラの柱から 42 mm、カメラから 30 cm
STANDBY = {1: 2444, 2: 2180, 3: 2348, 4: 3058, 5: 3063, 6: 2298}
# 右前を向いて（旋回 +52°）真上に立てた姿勢。この向きでは、腕の背中が、台の後ろの左の角の柱を向く
UPRIGHT_BACK_TO_POST = {1: 2675, 2: 2318, 3: 1172, 4: 2017, 5: 3063, 6: 2298}


def test_rejects_leaning_back_into_the_camera_post():
    """柱を背にして立てた所から、肩を後ろへ倒すと、上腕の背中がカメラの柱に当たる。その動きは拒否する。"""
    sm = _safe_move()
    # 肩を後ろへ 36°（モデルでは柱に 32 mm 食い込む）
    ok, problems, _ = sm.check_path(UPRIGHT_BACK_TO_POST, {2: 1908})
    assert not ok
    assert any("カメラの柱まで" in p for p in problems), problems


def test_allows_moving_away_from_an_obstacle_already_too_close():
    """始めから余裕（clear）より近い物からは、離れる動きは通し、近づく動きは止める。"""
    sm = _safe_move()
    near = {**UPRIGHT_BACK_TO_POST, 2: 2181}  # 肩を後ろへ 12°。モデルでは柱から 14 mm（余裕は 20 mm）
    ok_away, problems_away, _ = sm.check_path(near, {2: UPRIGHT_BACK_TO_POST[2]})
    ok_closer, problems_closer, _ = sm.check_path(near, {2: 2160})  # 柱から 3 mm まで寄る
    assert ok_away, problems_away
    assert not ok_closer
    assert any("カメラの柱まで" in p for p in problems_closer), problems_closer


def test_extra_obstacles_from_the_caller_are_checked_too():
    """呼ぶ側が足した物（棚の板やチューブと同じ書き方）も、腕のまわりの物と同じように検査する。"""
    sm = _safe_move()
    turned = {**STANDBY, 1: 1747}  # 待機の場所から、旋回だけ左へ 61°（皿の上を回る）
    pole = {"name": "試しの柱", "type": "cylinder", "size": (15.0, 100.0), "pos": (150.0, 0.0, 100.0),
            "clear": 20.0}  # 爪の通り道に立てた、高さ 200 mm の柱
    ok_plain, problems_plain, _ = sm.check_path(STANDBY, turned)
    ok, problems, _ = sm.check_path(STANDBY, turned, extra=[pole])
    assert ok_plain, problems_plain
    assert not ok
    assert any("試しの柱まで" in p for p in problems), problems


def test_standby_keeps_its_distance_from_the_camera_and_the_post():
    """待機の場所は、腕のまわりの物から、それぞれの余裕より離れている（ここが通らないと、何も動かせない）。"""
    import mujoco

    sm = _safe_move()
    model = sm.scene()
    data = mujoco.MjData(model)
    sm.inspect(model, data, STANDBY)
    for item, gap in zip(sm.OBSTACLES, sm.clearances(model, data, cap_mm=1000.0), strict=True):
        assert gap > item["clear"], f"{item['name']}まで {gap:.0f} mm"


def test_surface_distance_follows_the_shape_and_the_turn_of_each_obstacle():
    """点から物の表面までの距離：向きを変えた箱、縦の円柱、カプセル。中に入った点は負（持ったチューブを球の
    並びにして、棚の板やほかのチューブとの間を見るのに使う）。"""
    import numpy as np

    sm = _safe_move()
    box = {"type": "box", "size": (100.0, 20.0, 10.0), "pos": (0.0, 0.0, 10.0), "yaw": 90.0}
    # 90° 回したので、長い向き（100 mm）は左右（腕の座標の左）に向く
    points = [(0.0, 0.0, 50.0), (0.0, 0.0, 15.0), (0.0, 130.0, 10.0), (50.0, 0.0, 10.0)]
    gaps = sm.surface_distance(points, box)
    assert gaps == pytest.approx([30.0, -5.0, 30.0, 30.0])
    tube = {"type": "cylinder", "size": (10.0, 50.0), "pos": (100.0, 0.0, 50.0)}
    gaps = sm.surface_distance(np.array([[130.0, 0.0, 50.0], [100.0, 0.0, 120.0], [130.0, 0.0, 140.0]]), tube)
    assert gaps == pytest.approx([20.0, 20.0, float(np.hypot(20.0, 40.0))])
    lying = {"type": "capsule", "size": (15.0,), "fromto": (0.0, 0.0, 0.0, 100.0, 0.0, 0.0)}
    gaps = sm.surface_distance([(50.0, 0.0, 40.0), (130.0, 0.0, 0.0), (50.0, 0.0, 5.0)], lying)
    assert gaps == pytest.approx([25.0, 15.0, -10.0])
