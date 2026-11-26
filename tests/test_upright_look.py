"""立てて撮る行き来（scripts/upright_look.py）の道を、モデルの検査で確かめる（実機なしで通る）。

棚の記録は、2026-10-27 の置き方（data/raw/rack_20261027_2323.json）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "so101" / "so101_new_calib.xml").exists(),
    reason="公式モデルが未取得（scripts/fetch_model.sh で取得する）",
)

STANDBY = {1: 2444, 2: 2180, 3: 2348, 4: 3058, 5: 3063, 6: 2298}  # 2026-10-27 23:02 に読んだ待機の姿勢
RACK = json.loads((ROOT / "data" / "raw" / "rack_20261027_2323.json").read_text(encoding="utf-8"))
# この置き方で、チューブを縦に持って届く 14 穴（0 始まり。1, 6, 7, 11, 12, 16〜19, 21〜25 番）
REACHABLE = [0, 5, 6, 10, 11, 15, 16, 17, 18, 20, 21, 22, 23, 24]


def test_route_passes_both_ways_even_with_a_tube_stuck_in_every_reachable_hole():
    """行きも帰りも、届く穴の全部に、落ちきらずに止まったチューブが立っていても、検査に通る。"""
    import pick_tube
    import safe_move
    import upright_look

    extra = pick_tube.rack_obstacles({**RACK, "filled": REACHABLE})
    points = upright_look.route(STANDBY)
    for start, goal in zip(points, points[1:], strict=False):
        ok, problems, _ = safe_move.check_path(start, goal, extra=extra)
        assert ok, problems
        ok, problems, _ = safe_move.check_path(goal, start, extra=extra)
        assert ok, problems


def test_standing_up_straight_from_standby_is_refused_when_a_tube_stands_in_the_rack():
    """待機の場所からまっすぐ立てると、起こし始めに爪が棚の上を低く通る。12 番にチューブがあれば止まる。"""
    import pick_tube
    import safe_move
    import upright_look

    extra = pick_tube.rack_obstacles({**RACK, "filled": [11]})
    ok, problems, _ = safe_move.check_path(STANDBY, upright_look.route(STANDBY)[-1], extra=extra)
    assert not ok
    assert any("12 番の穴のチューブまで" in p for p in problems), problems


def test_route_moves_only_the_four_arm_joints():
    """手首のひねりとグリッパは、出発した姿勢のまま。"""
    import upright_look

    points = upright_look.route(STANDBY)
    assert points[0] == STANDBY
    assert all(point[5] == STANDBY[5] and point[6] == STANDBY[6] for point in points)


def test_refuses_to_start_away_from_the_standby():
    """道は待機の場所から出る前提で決めたので、ほかの所からは始めない。"""
    import mujoco
    import safe_move
    import upright_look

    model = safe_move.scene()
    data = mujoco.MjData(model)
    assert upright_look.start_problem(STANDBY, model, data) is None
    facing_forward = {**STANDBY, 1: 2083}  # 旋回だけ正面へ（先端は待機の場所から 8 cm ほど）
    assert "待機の場所から始めてください" in upright_look.start_problem(facing_forward, model, data)


# 今の待機（2026-11-09 に、棚の板の角から離すため (115, −80) から (130, −68) へ移した場所。11-16 23:40 に
# 読んだ値）と、今の棚の置き方（11-12）
STANDBY_NOW = {1: 2356, 2: 2215, 3: 2326, 4: 3056, 5: 3126, 6: 2694}
RACK_NOW = json.loads((ROOT / "data" / "raw" / "rack_20261112_1201.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("grip", [2700, 2298])  # 待機で開いた爪と、棚に放したあとの爪
@pytest.mark.parametrize("roll", [1081, 2105, 3129])  # 手首のひねり −90°、0°、+90°（試しのあとは毎回違う）
def test_route_passes_whatever_the_wrist_roll(roll, grip):
    """棚へ放したあとは、手首のひねりが穴ごとに違う。どのひねりで始めても、行きも帰りも検査に通る。

    今の待機の場所と棚の置き方で、10 番の穴にチューブが立っているとして見る。2026-11-17 に検査のモデルへ
    爪の開きを入れると（safe_move.jaw_deg）、10-27 の待機と棚では、ひねり −90°・爪 2298 で、待機の所の
    動く爪が棚の板の角まで 9 mm（要 10 mm）になって通らなくなった。今の待機では 13.8 mm ある。
    今の置き方で、待機に近い 17・22 番にもチューブが立っていると、30 mm の決まりに当たる（16〜29 mm）。"""
    import pick_tube
    import safe_move
    import upright_look

    extra = pick_tube.rack_obstacles({**RACK_NOW, "filled": [9]})
    points = upright_look.route({**STANDBY_NOW, 5: roll, 6: grip})
    for start, goal in zip(points, points[1:], strict=False):
        assert safe_move.check_path(start, goal, extra=extra)[0]
        assert safe_move.check_path(goal, start, extra=extra)[0]


class StandIn:
    """実機の代わり。読んだ姿勢を返し、流した目標と写真を撮った順番を覚える。"""

    def __init__(self, start, photo):
        self.pose, self.photo, self.events = dict(start), photo, []

    def read_raw(self):
        return dict(self.pose)

    def stream_to(self, goal, **_):
        self.events.append(("move", dict(goal)))
        self.pose = dict(goal)

    def measuring_frame(self):
        self.events.append(("photo", None))
        if isinstance(self.photo, BaseException):  # SystemExit は Exception の仲間ではない
            raise self.photo
        return self.photo


def _stand_in(monkeypatch, start, photo):
    import camera_lock
    import safe_move
    import upright_look

    arm = StandIn(start, photo)
    monkeypatch.setattr(safe_move, "hold_all", lambda: {})
    monkeypatch.setattr(safe_move, "read_raw", arm.read_raw)
    monkeypatch.setattr(safe_move, "stream_to", arm.stream_to)
    monkeypatch.setattr(camera_lock, "measuring_frame", arm.measuring_frame)
    monkeypatch.setattr(upright_look, "SETTLE_S", 0.0)
    return arm


def test_round_trip_stands_up_takes_one_photo_and_comes_back(monkeypatch):
    """立てる 3 区間 → 写真 1 枚 → 同じ道を逆に 3 区間で、出発した姿勢に戻る。撮った写真を返す。"""
    import upright_look

    arm = _stand_in(monkeypatch, STANDBY, photo="写真")
    points = upright_look.route(STANDBY)
    assert upright_look.round_trip([]) == "写真"
    assert arm.events == ([("move", p) for p in points[1:]] + [("photo", None)]
                          + [("move", p) for p in reversed(points[:-1])])


def test_round_trip_comes_back_even_when_the_photo_fails(monkeypatch):
    """写真を撮れなくても、立てたまま止まらず、出発した姿勢まで戻る（戻り値は None）。"""
    import upright_look

    arm = _stand_in(monkeypatch, STANDBY, photo=SystemExit("カメラの設定を、固定の値にできません"))
    assert upright_look.round_trip([]) is None
    assert arm.pose == STANDBY
    assert sum(kind == "move" for kind, _ in arm.events) == 6


def test_round_trip_does_not_move_when_not_at_the_standby(monkeypatch):
    """待機の場所にいなければ、1 区間も動かさずに止まる。"""
    import upright_look

    arm = _stand_in(monkeypatch, {**STANDBY, 1: 2083}, photo="写真")
    with pytest.raises(SystemExit, match="待機の場所から始めてください"):
        upright_look.round_trip([])
    assert arm.events == []
