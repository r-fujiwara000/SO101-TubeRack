"""チューブを見つけてつかむ計画の、計算の部分を確かめる（実機もカメラも使わない）。"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import camera_calib as calib  # noqa: E402
import pick_tube  # noqa: E402

PX_PER_MM = 1.74


ALIGNED_ROLL, JAW_OFF = pick_tube.aligned_roll, pick_tube.jaw_off


@pytest.fixture(autouse=True)
def no_arm_model(monkeypatch):
    """腕のモデルを渡さないテストでは、ひねりの合わせ直しと、爪のずれの計算をしない。"""
    monkeypatch.setattr(pick_tube, "aligned_roll", lambda forward, left, roll, *rest: roll)
    monkeypatch.setattr(pick_tube, "jaw_off", lambda *args: 0.0)
    pick_tube._ROLL_TURN.clear()  # 手首の回る向きは 1 回だけ計算して覚える。テストごとに作り物の腕が違う


def picture(centre: tuple[float, float], cap_angle_deg: float) -> np.ndarray:
    """黒い面に、半透明の胴と青い蓋を描いた作り物の画像。cap_angle_deg は、蓋の向き（画像の x から y へ）。"""
    hsv = np.zeros((720, 1280, 3), np.uint8)
    hsv[:] = (100, 110, 90)  # 黒い皿の底（少し青みのある暗い色）
    direction = np.array([math.cos(math.radians(cap_angle_deg)), math.sin(math.radians(cap_angle_deg))])
    across = np.array([-direction[1], direction[0]])

    def box(start_mm: float, end_mm: float, width_mm: float, colour: tuple[int, int, int]) -> None:
        a, b = (np.array(centre) + direction * mm * PX_PER_MM for mm in (start_mm, end_mm))
        half = across * width_mm / 2 * PX_PER_MM
        corners = np.array([a - half, a + half, b + half, b - half]).round().astype(np.int32)
        cv2.fillConvexPoly(hsv, corners, colour)

    box(-57.5, 44.5, 29.0, (102, 80, 230))  # 胴
    box(44.5, 57.5, 35.0, (104, 250, 245))  # 蓋
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def test_two_touching_tubes_and_a_label_are_still_told_apart():
    """蓋が別のチューブの胴に触れていても 2 本に分かれる。白い書き込み欄が上を向いていても見つかる。"""
    first = cv2.cvtColor(picture((500.0, 300.0), 0.0), cv2.COLOR_BGR2HSV)
    # 2 本目：1 本目の胴の真下から、蓋を上にして立てかけた形（蓋が 1 本目の胴に触れる）
    second = cv2.cvtColor(picture((480.0, 300.0 + (14.5 + 57.5 + 1.0) * PX_PER_MM), -90.0), cv2.COLOR_BGR2HSV)
    drawn = second[..., 2] != 90
    first[drawn] = second[drawn]
    cv2.rectangle(first, (455, 292), (520, 308), (0, 0, 255), -1)  # 1 本目に、白い書き込み欄
    tubes = pick_tube.find_tubes(cv2.cvtColor(first, cv2.COLOR_HSV2BGR), PX_PER_MM)
    angles = sorted(round(math.degrees(math.atan2(t.axis_px[1], t.axis_px[0]))) for t in tubes)
    assert len(tubes) == 2
    assert abs(angles[0] + 90) <= 3 and abs(angles[1]) <= 3


@pytest.mark.parametrize("angle", [0.0, 60.0, 135.0, -100.0])
def test_a_drawn_tube_is_found_with_its_cap_direction(angle):
    tubes = pick_tube.find_tubes(picture((640.0, 300.0), angle), PX_PER_MM)
    assert len(tubes) == 1
    tube = tubes[0]
    # 中心は、蓋の中心（描いた絵では軸に沿って 51 mm）から CAP_TO_CENTRE_MM 手前
    along = (51.0 - pick_tube.CAP_TO_CENTRE_MM) * PX_PER_MM
    wanted = (640.0 + along * math.cos(math.radians(angle)), 300.0 + along * math.sin(math.radians(angle)))
    assert math.hypot(tube.centre_px[0] - wanted[0], tube.centre_px[1] - wanted[1]) < 4.0
    found = math.degrees(math.atan2(tube.axis_px[1], tube.axis_px[0]))
    assert abs((found - angle + 180.0) % 360.0 - 180.0) < 3.0


def test_things_of_the_wrong_size_are_not_tubes():
    image = picture((640.0, 300.0), 20.0)
    small = cv2.resize(image, None, fx=0.5, fy=0.5)  # 半分の大きさに写ったもの
    canvas = np.zeros_like(image)
    canvas[:] = image[5, 5]
    canvas[100:460, 200:840] = small
    assert pick_tube.find_tubes(canvas, PX_PER_MM) == []


def test_a_tube_lying_on_the_wooden_table_is_not_counted():
    hsv = cv2.cvtColor(picture((640.0, 300.0), 30.0), cv2.COLOR_BGR2HSV)
    hsv[(hsv[..., 2] == 90)] = (15, 60, 130)  # 皿の底の色を、木の机の色に塗り替える
    on_wood = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert pick_tube.find_tubes(on_wood, PX_PER_MM) == []
    assert len(pick_tube.find_tubes(on_wood, PX_PER_MM, on_tray=False)) == 1


def _paint(hsv: np.ndarray, centre, angle_deg: float, along_mm, across_mm, colour, only_on=None) -> None:
    """描いた絵に、軸に沿った長方形を塗る（along_mm、across_mm は、centre からの範囲 [mm]）。
    only_on の明るさの画素（皿の底など）にだけ塗る。"""
    along = np.array([math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))])
    across = np.array([-along[1], along[0]])
    corners = [np.array(centre) + (a * along + c * across) * PX_PER_MM
               for a, c in ((along_mm[0], across_mm[0]), (along_mm[1], across_mm[0]),
                            (along_mm[1], across_mm[1]), (along_mm[0], across_mm[1]))]
    layer = np.zeros(hsv.shape[:2], np.uint8)
    cv2.fillConvexPoly(layer, np.array(corners).round().astype(np.int32), 1)
    if only_on is not None:
        layer &= (hsv[..., 2] == only_on).astype(np.uint8)
    hsv[layer > 0] = colour


def test_a_body_darker_than_a_fixed_threshold_with_its_label_at_one_side_is_found():
    """胴の明るさの決め打ちに頼らない。2026-10-30 の朝、白い書き込み欄が横を向いて、胴が前のやり方の決め打ち
    （明るさ 185）より暗く写り、向きを決められなかった。胴を 170 で描き、白い欄を片側の縁に寄せても
    見つかる。"""
    hsv = cv2.cvtColor(picture((640.0, 300.0), 30.0), cv2.COLOR_BGR2HSV)
    hsv[hsv[..., 2] == 230] = (102, 80, 170)  # 描いた胴を暗くする
    _paint(hsv, (640.0, 300.0), 30.0, (-40.0, 20.0), (8.0, 14.5), (0, 0, 255))  # 片側の縁までの白い欄
    missed: list = []
    tubes = pick_tube.find_tubes(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), PX_PER_MM, missed=missed)
    assert missed == [] and len(tubes) == 1
    assert abs(math.degrees(math.atan2(tubes[0].axis_px[1], tubes[0].axis_px[0])) - 30.0) < 1.0
    along = (51.0 - pick_tube.CAP_TO_CENTRE_MM) * PX_PER_MM
    wanted = (640.0 + along * math.cos(math.radians(30.0)), 300.0 + along * math.sin(math.radians(30.0)))
    assert math.dist(tubes[0].centre_px, wanted) < 3.0


def test_a_long_white_part_touching_the_cap_is_not_taken_for_the_body():
    """胴の幅（左右の縁の間 28 mm）に合わない白い物は、蓋に接していて胴より長くても、向きを引っぱらない。
    爪の白い部品で前のやり方が間違えた実際の写真は、test_real_gripper_beside_the_caps_never_gives_a_wrong_direction
    で確かめる（この描いた絵では、前のやり方も、蓋の形で向きを確かめ直すので間違えない）。"""
    hsv = cv2.cvtColor(picture((640.0, 300.0), 0.0), cv2.COLOR_BGR2HSV)
    cap = (640.0 + 51.0 * PX_PER_MM, 300.0)  # 蓋の中心。胴は左（180°）へ伸びる
    _paint(hsv, cap, -50.0, (6.0, 125.0), (-20.0, 20.0), (0, 0, 245), only_on=90)  # 蓋に接して斜め上へ
    missed: list = []
    tubes = pick_tube.find_tubes(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), PX_PER_MM, missed=missed)
    assert missed == [] and len(tubes) == 1
    assert abs(math.degrees(math.atan2(tubes[0].axis_px[1], tubes[0].axis_px[0]))) < 1.0


def test_blue_that_is_not_shaped_like_a_cap_stops_instead_of_being_ignored():
    """はさみの持ち手の輪のような、蓋の形でない青は、チューブとは数えない。ただし黙って捨てずに missed に
    入れて、呼ぶ側を止める（腕に一部が隠れた蓋も、蓋の形でない青に写りうるため）。"""
    hsv = np.zeros((720, 1280, 3), np.uint8)
    hsv[:] = (100, 110, 90)  # 何も置いていない皿
    cv2.circle(hsv, (640, 360), round(20.0 * PX_PER_MM), (104, 250, 245), round(6.0 * PX_PER_MM))
    missed: list = []
    assert pick_tube.find_tubes(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), PX_PER_MM, missed=missed) == []
    assert len(missed) == 1


# 実際の写真から、皿とチューブの所だけを切り抜いたもの（2026-10-13〜10-30。部屋は写っていない）。
# 縮尺は、2026-10-30 のカメラの合わせでの、皿に寝たチューブの軸の高さの値
CROPS = Path(__file__).resolve().parent / "data" / "tube_crops"
CROP_PX_PER_MM = 1.6651


def _to_tip_deg(tube) -> float:
    return math.degrees(math.atan2(-tube.axis_px[1], -tube.axis_px[0]))


def _gap_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def test_real_gripper_beside_the_caps_never_gives_a_wrong_direction():
    """2026-10-13 15:47 の写真。爪の白い部品が 2 本の蓋のそばに写り、前のやり方は、片方の向きを約 60° 違えて、
    正しい答えとして返した。決められない蓋は missed に回し、返すなら正しい向き（爪がどいた 11 秒後の写真で、
    動いていない同じ 2 本を読んだ向き）。"""
    missed: list = []
    image = cv2.imread(str(CROPS / "gripper_beside_caps.png"))
    tubes = pick_tube.find_tubes(image, CROP_PX_PER_MM, missed=missed)
    assert len(tubes) + len(missed) == 2  # どの蓋も、黙って消えない
    later = {(76.0, 206.0): -77.56, (133.0, 222.0): -82.37}
    for tube in tubes:
        cap = min(later, key=lambda spot: math.dist(spot, tube.cap_px))
        assert _gap_deg(_to_tip_deg(tube), later[cap]) < 3.0


@pytest.mark.parametrize(("name", "expected"), [
    # 2026-10-30 朝。白い欄が横を向き、前のやり方では向きを決められなかった
    ("label_sideways_morning", [((71.7, 204.1), -82.94, 2)]),
    # 2026-10-13。前のやり方は、片側に寄った白い欄に引っぱられて、右上の 1 本を -173.0° と読んだ（7° のずれ）
    ("old_finder_off_7deg", [((237.9, 119.8), -166.02, 2), ((86.2, 134.1), 48.61, 2)]),
    # 2026-10-15。蓋同士がくっついて 1 つの青に写る
    ("caps_touching", [((135.6, 201.9), -93.12, 2), ((77.6, 202.4), -100.03, 2)]),
    # 2026-10-13。胴同士が触れ、右の 1 本は、外側の縁だけで決まる
    # （際どい。同じ並びの別の写真では決まらなかった）
    ("bodies_touching_one_side", [((75.8, 205.3), -77.52, 2), ((135.7, 220.2), -82.39, 1)]),
])
def test_real_tubes_keep_the_answers_given_when_the_finder_was_replaced(name, expected):
    """入れ替えたとき（2026-10-30）の答えから変わらないこと。正しさの確かめではない（正しさは、正解の分かる
    置き方の写真で別に測る）。知らずに答えが変わったら、ここで気づく。"""
    missed: list = []
    tubes = pick_tube.find_tubes(cv2.imread(str(CROPS / f"{name}.png")), CROP_PX_PER_MM, missed=missed)
    assert missed == [] and len(tubes) == len(expected)
    for cap, direction, sides in expected:
        tube = min(tubes, key=lambda t: math.dist(t.cap_px, cap))
        assert math.dist(tube.cap_px, cap) < 1.0
        assert _gap_deg(_to_tip_deg(tube), direction) < 0.3 and tube.sides == sides


def test_pixels_and_tube_direction_are_turned_into_arm_coordinates(monkeypatch):
    import camera_align

    monkeypatch.setattr(pick_tube, "CAMERA", camera_align.looking_down((186.0, 9.0), 540.0))
    centre = camera_align.IMAGE_CENTRE
    assert pick_tube.to_arm(centre) == pytest.approx((186.0, 9.0))
    on_table = pick_tube.to_arm((centre[0] + 100, centre[1]), height_mm=0.0)
    higher = pick_tube.to_arm((centre[0] + 100, centre[1]), height_mm=100.0)
    assert on_table[1] - 9.0 > higher[1] - 9.0 > 0  # 高い物ほど、同じ画素でも真下に近い
    # 画像の下（腕の前）へ蓋を向けたチューブは、腕の座標で前向き（0°）になる
    tube = pick_tube.Tube((700.0, 300.0), (0.0, 1.0), (700.0, 380.0), 2)
    assert math.degrees(pick_tube.in_arm(tube)["yaw"]) == pytest.approx(0.0, abs=0.1)
    # カメラが 90° 回って付いていても、腕の座標での向きは位置合わせの結果から決まる
    turned = camera_align.looking_down((186.0, 9.0), 540.0)
    spin, _ = cv2.Rodrigues(np.array([0.0, 0.0, math.pi / 2]))
    rotation, _ = cv2.Rodrigues(np.array(turned["rvec"]))
    position = camera_align.camera_position(turned)
    rvec, _ = cv2.Rodrigues(spin @ rotation)
    turned = {**turned, "rvec": rvec.ravel().tolist(), "tvec": (-(spin @ rotation) @ position).tolist()}
    monkeypatch.setattr(pick_tube, "CAMERA", turned)
    assert abs(abs(math.degrees(pick_tube.in_arm(tube)["yaw"])) - 90.0) < 0.1


def test_tilt_and_height_follow_the_distance():
    assert pick_tube.tilt_for(150) == 0.0 and pick_tube.tilt_for(230) == 0.0
    assert pick_tube.tilt_for(250) == 5 + pick_tube.TILT_MARGIN
    assert pick_tube.tilt_for(300) < pick_tube.tilt_for(350)
    with pytest.raises(ValueError):
        pick_tube.tilt_for(500)
    assert pick_tube.grasp_height(100) == 13.0 and pick_tube.grasp_height(140) == 13.0
    assert 13.0 < pick_tube.grasp_height(170) < 20.0
    assert pick_tube.grasp_height(204) == 20.0


def test_command_lifts_and_puts_back_at_the_same_spot():
    chosen = {"forward": 120.0, "left": 30.0, "roll": -40, "tilt": 0.0, "height": 13.0}
    args = pick_tube.command(chosen, run=False)
    assert args[args.index("--pick") + 1:args.index("--pick") + 3] == ["120.0", "30.0"]
    assert args[args.index("--place") + 1:args.index("--place") + 3] == ["120.0", "30.0"]
    assert "--run" not in args and "--hover" not in args
    assert pick_tube.command(chosen, run=True, hover=True)[-2:] == ["--hover", "--run"]


def test_verdict_reads_the_gripper_after_closing_and_after_lifting():
    def rows(closed, lifted):
        return [{"label": "閉じる", "joint": "6", "arrived": str(closed)},
                {"label": "持ち上げる", "joint": "6", "arrived": str(lifted)},
                {"label": "閉じる", "joint": "2", "arrived": "2500"}]

    assert pick_tube.verdict(rows(2118, 2117)).startswith("つかんで持ち上げました")
    assert pick_tube.verdict(rows(2136, 2023)).startswith("持ち上げる途中で抜けました")
    assert pick_tube.verdict(rows(2023, 2023)).startswith("つかめていません")
    assert pick_tube.verdict([]).startswith("判定できません")


def test_each_attempt_adds_one_row_to_the_days_table(tmp_path, monkeypatch):
    monkeypatch.setattr(pick_tube, "ROOT", tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    first = pick_tube.log({"tubes_found": 1, "distance": 179.26, "height": 17.34, "roll": 70,
                           "result": "つかんで持ち上げました"})
    second = pick_tube.log({"tubes_found": 0, "result": "見つからない"})
    assert first == second
    lines = first.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and lines[0].split(",") == list(pick_tube.LOG_FIELDS)
    assert ",179.3," in lines[1] and ",17.3," in lines[1] and lines[2].endswith("見つからない")


def test_jaws_need_room_and_a_pushed_tube_is_noticed():
    tube = {"forward": 150.0, "left": 0.0, "yaw": 0.0}  # 腕の前を向いたチューブ。蓋の向きに対して左は、腕の左
    assert not pick_tube.jaws_blocked(tube, 0.0, +1, [])
    near = {"forward": 150.0, "left": 60.0, "yaw": 0.0}  # 左へ 60 mm の所に、平行にもう 1 本
    assert pick_tube.jaws_blocked(tube, 0.0, +1, [near])  # 動く爪が左から来ると、爪が当たる
    assert not pick_tube.jaws_blocked(tube, 0.0, -1, [near])  # 右から来れば、固定の爪は 2 本の間に入る
    assert not pick_tube.pushes_neighbour(tube, -1, [near])  # 左へ 14 mm 押されても、まだ届かない
    touching = {"forward": 150.0, "left": 34.0, "yaw": 0.0}  # 左に、ほぼ触れている 1 本
    assert pick_tube.jaws_blocked(tube, 0.0, -1, [touching])  # 固定の爪が入らない
    # 蓋の側の半分だけが、左に並んでいる 1 本。真ん中の爪の帯からは外れるが、左へ押すと当たる
    at_the_end = {"forward": 250.0, "left": 45.0, "yaw": 0.0}
    assert not pick_tube.jaws_blocked(tube, 0.0, -1, [at_the_end])
    assert pick_tube.pushes_neighbour(tube, -1, [at_the_end])
    assert not pick_tube.pushes_neighbour(tube, +1, [at_the_end])


def test_the_grasp_point_is_never_moved_toward_the_tip():
    assert pick_tube.GRASP_SHIFTS_MM[0] == 0.0  # まず真ん中
    assert all(shift >= 0.0 for shift in pick_tube.GRASP_SHIFTS_MM)  # ずらすのは蓋の側だけ


def test_push_plan_moves_the_tube_away_from_its_neighbour(monkeypatch):
    # 手首の角度を解く所だけ差し替える（モデルを使わない）
    fixed = [{"roll": 90, "forward": 0.0, "left": 0.0}]
    monkeypatch.setattr(pick_tube, "grasp_options", lambda *a, **k: fixed)
    tube = {"forward": 150.0, "left": 0.0, "yaw": 0.0}
    neighbour = {"forward": 150.0, "left": 70.0, "yaw": 0.0}  # 左に、すき間 37 mm で平行な 1 本
    chosen = pick_tube.plan_push(tube, [neighbour], 35.0, None, None)
    # 指は 2 本の間（左）に下ろし、右へ押して離す。指が進むのは、触れてから 35 mm
    assert chosen["start"][1] == pytest.approx(pick_tube.PUSH_START_MM)
    assert chosen["end"][1] == pytest.approx(-(35.0 - pick_tube.PUSH_CONTACT_MM))
    args = pick_tube.push_command(chosen, run=False)
    assert "--push" in args and "--lift-hold" not in args and "--run" not in args
    # すき間が指より狭いと、間には下ろせない。反対から押すと隣に当たる。どちらもだめなら押さない
    tight = {"forward": 150.0, "left": 50.0, "yaw": 0.0}
    assert pick_tube.plan_push(tube, [tight], 35.0, None, None) is None


def both_sides(forward, left, yaw, model, data):
    """手首の角度を解く所の代わり。チューブの両側に、先端の狙いを 1 つずつ返す。"""
    normal = (-math.sin(yaw), math.cos(yaw))
    return [{"roll": 90 * side, "forward": forward + side * pick_tube.OFFSET_MM * normal[0],
             "left": left + side * pick_tube.OFFSET_MM * normal[1]} for side in (1, -1)]


def test_a_tube_lying_tight_against_another_is_taken_by_wedging_between_them(monkeypatch):
    monkeypatch.setattr(pick_tube, "grasp_options", both_sides)
    tube = {"forward": 150.0, "left": 0.0, "yaw": 0.0}
    alone = pick_tube.plan(tube, [], None, None)
    assert alone["trouble"] == 0 and abs(abs(alone["left"]) - pick_tube.OFFSET_MM) < 1e-6
    tight = {"forward": 150.0, "left": 31.0, "yaw": math.pi}  # 左に、逆向きでぴったり並んだ 1 本
    wedged = pick_tube.plan(tube, [tight], None, None)
    assert wedged["trouble"] == 2
    assert wedged["left"] == pytest.approx(15.5) and wedged["forward"] == pytest.approx(150.0)  # 2 本の真ん中
    # 両側をはさまれていると、動く爪の入る場所がないので、つかめない
    other_side = {"forward": 150.0, "left": -31.0, "yaw": 0.0}
    assert pick_tube.plan(tube, [tight, other_side], None, None) is None
    # 直角に当たっているだけの相手とは、割って入らない
    crossing = {"forward": 150.0, "left": 60.0, "yaw": math.pi / 2}
    assert pick_tube.wedge_point(tube, 0.0, -1, [crossing]) is None


def held(yaw_deg: float = 90.0, side: int = 1) -> dict:
    """皿の上（前 150、左 100）でつかんだチューブの計画。先端は、軸から固定の爪の側へ 28 mm。"""
    yaw = math.radians(yaw_deg)
    normal = (-math.sin(yaw), math.cos(yaw))
    return {"tube_forward": 150.0, "tube_left": 100.0, "tube_yaw_deg": yaw_deg, "shift": 0.0, "side": side,
            "forward": 150.0 - side * pick_tube.OFFSET_MM * normal[0],
            "left": 100.0 - side * pick_tube.OFFSET_MM * normal[1], "roll": 0, "tilt": 0.0, "height": 16.0}


def simple_wrist(turns: float):
    """作り物の腕：爪の回る軸は、先端の方角に、手首のひねり（向きは turns）を足した向き。"""
    def hinge(forward, left, roll, model, data):
        angle = math.atan2(left, forward) + turns * math.radians(roll) + math.radians(90.0)
        return np.array([math.cos(angle), math.sin(angle)])
    return hinge


def test_tubes_are_laid_outside_the_tray_side_by_side_from_the_near_end(monkeypatch):
    monkeypatch.setattr(pick_tube, "reachable", lambda *args: True)
    monkeypatch.setattr(pick_tube, "hinge", simple_wrist(-1.0))
    monkeypatch.setattr(pick_tube, "aligned_roll", ALIGNED_ROLL)
    low = pick_tube.TABLE_RIGHT_MM + pick_tube.OUT_EDGE_MM
    high = pick_tube.TRAY_RIGHT_MM - pick_tube.OUT_EDGE_MM
    outside: list[dict] = []
    for yaw in (90.0, 20.0, -140.0):  # 皿の上での向きがばらばらの 3 本を、順に出す
        chosen = held(yaw_deg=yaw)
        place = pick_tube.out_spot(chosen, outside, None, None)
        assert place is not None and abs(place["roll"]) <= 160
        tube = place["tube"]
        assert abs(math.cos(tube["yaw"])) < 1e-6  # 机の端と直角（蓋は、皿の側か机の端の側）
        for end in pick_tube._ends(tube):
            assert low <= end[1] <= high  # 皿の壁と机の端の間
        for other in outside:
            assert pick_tube._apart(tube, other) >= pick_tube.OUT_GAP_MM
            assert tube["forward"] > other["forward"]  # 手前から奥へ
        # 先端は、チューブの軸から固定の爪の側へ HELD_OFFSET_MM
        assert abs(place["forward"] - tube["forward"]) == pytest.approx(pick_tube.HELD_OFFSET_MM)
        assert not pick_tube.jaws_blocked(tube, 0.0, chosen["side"], outside)
        outside.append(tube)


@pytest.mark.parametrize("turns", [1.0, -1.0])
def test_the_twist_turns_the_jaws_to_the_wanted_direction(monkeypatch, turns):
    """放す所での爪の回る軸が、置きたいチューブの向きに合う。蓋の側も、つかんだときと同じに保つ。"""
    wrist = simple_wrist(turns)
    monkeypatch.setattr(pick_tube, "reachable", lambda *args: True)
    monkeypatch.setattr(pick_tube, "hinge", wrist)
    monkeypatch.setattr(pick_tube, "aligned_roll", ALIGNED_ROLL)
    for yaw in (90.0, 20.0, -140.0):
        chosen = held(yaw_deg=yaw)
        bearing = math.degrees(math.atan2(chosen["left"], chosen["forward"]))
        chosen["roll"] = round(turns * (yaw - 90.0 - bearing))
        grasped = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
        along = wrist(chosen["forward"], chosen["left"], chosen["roll"], None, None) @ grasped
        assert abs(along) > 0.99  # つかむときは、爪の軸がチューブと平行
        place = pick_tube.out_spot(chosen, [], None, None)
        lying = np.array([math.cos(place["tube"]["yaw"]), math.sin(place["tube"]["yaw"])])
        after = wrist(place["forward"], place["left"], place["roll"], None, None) @ lying
        assert after * along > 0.999  # 1° 刻みに丸めた分だけ外れる


def test_the_grasp_twist_is_set_where_the_tip_really_goes(monkeypatch):
    """ひねりを先端がチューブの真上にあるとして決めると、爪がチューブから数度ずれる。合わせ直すと平行になる。"""
    wrist = simple_wrist(1.0)
    monkeypatch.setattr(pick_tube, "hinge", wrist)
    monkeypatch.setattr(pick_tube, "aligned_roll", ALIGNED_ROLL)
    monkeypatch.setattr(pick_tube, "jaw_off", JAW_OFF)

    def at_the_centre(forward, left, yaw, model, data):
        """直す前の決め方：チューブの真上に先端があるとして、爪が平行になるひねり。先端は軸から横へずれる。"""
        roll = math.degrees(yaw - math.atan2(left, forward)) - 90.0
        normal = np.array([-math.sin(yaw), math.cos(yaw)])
        return [{"roll": roll, "forward": forward - side * pick_tube.OFFSET_MM * normal[0],
                 "left": left - side * pick_tube.OFFSET_MM * normal[1]} for side in (1, -1)]

    monkeypatch.setattr(pick_tube, "grasp_options", at_the_centre)
    tube = {"forward": 170.0, "left": 0.0, "yaw": 0.0}  # 腕の正面で、奥を向いて寝ている。先端は真横へずれる
    monkeypatch.setattr(pick_tube, "ROLL_AT_CENTRE", True)
    before = pick_tube.plan(tube, [], None, None)
    sideways = math.degrees(math.atan2(pick_tube.OFFSET_MM, 170.0))  # 先端が横へずれた分の、腕の旋回
    assert before["jaw_off_deg"] == pytest.approx(sideways, abs=0.1)
    monkeypatch.setattr(pick_tube, "ROLL_AT_CENTRE", False)
    after = pick_tube.plan(tube, [], None, None)
    assert after["jaw_off_deg"] < 0.1
    assert abs(after["roll"] - before["roll"]) == pytest.approx(before["jaw_off_deg"], abs=0.2)
    assert (after["forward"], after["left"]) == (before["forward"], before["left"])  # 先端の位置は同じ


def test_no_release_spot_when_the_arm_cannot_lift_there(monkeypatch):
    monkeypatch.setattr(pick_tube, "reachable", lambda *args: False)
    monkeypatch.setattr(pick_tube, "hinge", simple_wrist(-1.0))
    assert pick_tube.out_spot(held(), [], None, None) is None


def test_a_drop_spot_is_drawn_at_random_without_asking_whether_it_is_easy_to_pick(monkeypatch):
    import random

    monkeypatch.setattr(pick_tube, "reachable", lambda *args: True)
    monkeypatch.setattr(pick_tube, "hinge", simple_wrist(1.0))
    monkeypatch.setattr(pick_tube, "aligned_roll", ALIGNED_ROLL)
    outside = {**held(yaw_deg=90.0), "tube_forward": 80.0, "tube_left": -180.0, "forward": 98.0,
               "left": -180.0}  # 皿の外に寝ているチューブをつかんだところ
    drops = [pick_tube.random_drop(outside, random.Random(seed), None, None) for seed in range(40)]
    assert all(drop is not None for drop in drops)
    for drop in drops:
        assert pick_tube.DROP_FORWARD_MM[0] <= drop["forward"] <= pick_tube.DROP_FORWARD_MM[1]
        assert pick_tube.DROP_LEFT_MM[0] <= drop["left"] <= pick_tube.DROP_LEFT_MM[1]
        reach = math.hypot(drop["forward"], drop["left"])
        assert pick_tube.DROP_REACH_MM[0] <= reach <= pick_tube.DROP_REACH_MM[1]
        assert abs(drop["roll"]) <= pick_tube.ROLL_LIMIT_DEG
        assert drop["height"] == pick_tube.OUT_CLEAR_MM  # 運ぶ高さから、そのまま放す
    # 向きは、どの方角にも出る（蓋の向きを 90° ごとの 4 つに分けて、全部に入る）
    assert {int((drop["yaw_deg"] + 180.0) // 90.0) % 4 for drop in drops} == {0, 1, 2, 3}
    # 同じ種なら、同じ場所
    again = pick_tube.random_drop(outside, random.Random(3), None, None)
    assert again == drops[3]
    # 届く所がなければ、決まらない
    monkeypatch.setattr(pick_tube, "reachable", lambda *args: False)
    assert pick_tube.random_drop(outside, random.Random(0), None, None) is None


def test_command_drops_from_the_carrying_height_when_the_spot_has_a_height():
    chosen = held()
    args = pick_tube.command(chosen, run=False, place={"forward": 150.0, "left": 80.0, "roll": 30.0,
                                                       "height": pick_tube.OUT_CLEAR_MM},
                             standby=pick_tube.STANDBY_BACK)
    assert args[args.index("--place-height") + 1] == args[args.index("--clear") + 1]
    waiting = [str(value) for value in pick_tube.STANDBY_BACK]
    assert args[args.index("--standby") + 1:args.index("--standby") + 3] == waiting
    assert "--place-height" not in pick_tube.command(chosen, run=False)


def test_a_tube_whose_body_is_dark_next_to_the_cap_is_still_found():
    """透けた胴の、蓋に近い所が皿と同じ暗さに写っても、先のほうの胴に形を当てはめて向きを決める。"""
    hsv = cv2.cvtColor(picture((500.0, 300.0), 30.0), cv2.COLOR_BGR2HSV)
    direction = np.array([math.cos(math.radians(30.0)), math.sin(math.radians(30.0))])
    across = np.array([-direction[1], direction[0]])
    near, far = (np.array([500.0, 300.0]) + direction * mm * PX_PER_MM for mm in (16.0, 44.5))
    half = across * 15.0 * PX_PER_MM
    dark = np.array([near - half, near + half, far + half, far - half]).round().astype(np.int32)
    cv2.fillConvexPoly(hsv, dark, (100, 110, 90))  # 蓋のそばの胴 28 mm を、皿の色で塗りつぶす
    missed: list = []
    tubes = pick_tube.find_tubes(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), PX_PER_MM, missed=missed)
    assert len(tubes) == 1 and missed == []
    assert abs(math.degrees(math.atan2(tubes[0].axis_px[1], tubes[0].axis_px[0])) - 30.0) < 4.0


def test_command_carries_over_the_tray_wall_when_a_release_spot_is_given():
    chosen = held()
    args = pick_tube.command(chosen, run=False, place={"forward": 100.0, "left": -125.0, "roll": -72})
    assert args[args.index("--place") + 1:args.index("--place") + 3] == ["100.0", "-125.0"]
    assert args[args.index("--via") + 1:args.index("--via") + 4] == [str(v) for v in pick_tube.OUT_VIA]
    assert args[args.index("--clear") + 1] == str(pick_tube.OUT_CLEAR_MM)
    assert args[args.index("--roll-place") + 1] == "-72"
    assert "--via" not in pick_tube.command(chosen, run=False)


def test_a_table_with_older_columns_is_not_appended_to(tmp_path, monkeypatch):
    monkeypatch.setattr(pick_tube, "ROOT", tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    first = pick_tube.log({"tubes_found": 1, "result": "つかんで持ち上げました"})
    first.write_text("measured_at,tubes_found,result\n2026-10-12T19:08:00,1,つかんで持ち上げました\n",
                     encoding="utf-8")  # 列が足される前の表
    second = pick_tube.log({"tubes_found": 2, "place_forward": 100.0, "result": "つかんで持ち上げました"})
    assert second != first and second.name.endswith("_b.csv")
    assert len(first.read_text(encoding="utf-8").splitlines()) == 2
    assert second.read_text(encoding="utf-8").splitlines()[0].split(",") == list(pick_tube.LOG_FIELDS)
    second.write_text("measured_at,result\n", encoding="utf-8")  # _b も、列の違う表だったら、その次へ
    third = pick_tube.log({"tubes_found": 1, "result": "つかんで持ち上げました"})
    assert third.name.endswith("_c.csv")


def together(*tubes: tuple[tuple[float, float], float]) -> np.ndarray:
    """作り物のチューブを 1 枚に重ねた画像。置き方は、1 本目の中心からの位置 [mm] と蓋の向き [deg]。"""
    hsv = None
    for (along_mm, down_mm), angle in tubes:
        one = cv2.cvtColor(picture((500.0 + along_mm * PX_PER_MM, 300.0 + down_mm * PX_PER_MM), angle),
                           cv2.COLOR_BGR2HSV)
        if hsv is None:
            hsv = one
        else:
            drawn = one[..., 2] != 90
            hsv[drawn] = one[drawn]
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def cap_angles(tubes: list) -> list[float]:
    return sorted(math.degrees(math.atan2(tube.axis_px[1], tube.axis_px[0])) for tube in tubes)


def test_two_tubes_side_by_side_with_caps_touching_are_both_found():
    """蓋同士がくっついて 1 つに写っても、チューブの形を当てはめて 2 本に分ける。"""
    missed: list = []
    # 同じ向きで真横に。軸に沿って 20 mm ずれている
    tubes = pick_tube.find_tubes(together(((0.0, 0.0), 0.0), ((-20.0, 31.0), 0.0)), PX_PER_MM, missed=missed)
    assert len(tubes) == 2 and missed == []
    assert all(abs(angle) < 4.0 for angle in cap_angles(tubes))  # どちらも蓋は右向き
    assert abs(abs(tubes[0].cap_px[1] - tubes[1].cap_px[1]) - 31.0 * PX_PER_MM) < 6.0


def test_caps_touching_with_tubes_spread_apart_get_their_own_directions():
    """蓋が触れていても、胴は平行とは限らない（実物では 7° ほど開いていた）。向きは 1 本ずつ決める。"""
    missed: list = []
    # 2 本目は、蓋の角が 1 本目の蓋に触れ、胴は 35° 開いて離れていく
    tubes = pick_tube.find_tubes(together(((0.0, 0.0), 0.0), ((8.2, 60.3), -35.0)), PX_PER_MM, missed=missed)
    assert len(tubes) == 2 and missed == []
    low, high = cap_angles(tubes)
    assert abs(low + 35.0) < 4.0 and abs(high) < 4.0


def test_a_cap_without_a_body_is_reported_instead_of_guessed():
    """蓋 2 つ分の青に胴が 1 本ぶんしかなければ、もう 1 つは「向きを決められない物」として返す。"""
    hsv = cv2.cvtColor(together(((0.0, 0.0), 0.0)), cv2.COLOR_BGR2HSV)
    left, right = (round(500.0 + mm * PX_PER_MM) for mm in (44.5, 57.5))
    top, bottom = (round(300.0 + mm * PX_PER_MM) for mm in (17.5, 52.5))
    hsv[top:bottom, left:right] = (104, 250, 245)  # 1 本目の蓋の真横に、蓋だけ
    missed: list = []
    tubes = pick_tube.find_tubes(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), PX_PER_MM, missed=missed)
    assert len(tubes) == 1 and len(missed) == 1
    assert abs(cap_angles(tubes)[0]) < 4.0
    assert missed[0][1] > 300.0 + 17.5 * PX_PER_MM  # 見失ったのは、下に足した蓋のほう


@pytest.mark.parametrize("spot", [(*pick_tube.STANDBY, pick_tube.STANDBY_HEIGHT),
                                  (*pick_tube.STANDBY_BACK, pick_tube.STANDBY_HEIGHT), pick_tube.OUT_VIA])
def test_the_fixed_points_of_the_path_keep_clear_of_the_joint_limits_with_any_wrist_twist(spot):
    """待機の場所と、皿の壁を越える前に通る点では、手首をどうひねっても、関節が可動範囲の端から離れている。

    安全検査の範囲は、実機で測った範囲の 100 カウント内側。流す指令には重力と摩擦の補正が足されるので
    （手首の上下で 45 カウント足された例がある）、さらに 50 空ける。
    """
    import pick_place_run as runner
    from arm import PAN_AXIS_X, TABLE_Z, solve_ik
    from repeatability import _scene
    from safe_move import RANGES

    model, data = _scene()
    for roll in range(-160, 161, 20):
        runner.set_roll(model, data, roll)
        angles, error = solve_ik(model, data, [PAN_AXIS_X + spot[0], spot[1], TABLE_Z + spot[2]])
        raw = runner.to_raw(angles, runner.GRIP_OPEN, roll)
        assert error < 0.5
        for joint in (1, 2, 3, 4):
            low, high = RANGES[str(joint)]["min"] + 150, RANGES[str(joint)]["max"] - 150
            assert low <= raw[joint] <= high, (roll, joint, raw[joint])


def test_a_path_that_cuts_close_to_the_pan_axis_is_noticed():
    """皿の側の待機の場所から、外のチューブの上へまっすぐ行くと、腕の根元の近くを通る。外の側から行けば通らない。"""
    outside = (47.0, -184.0)
    assert pick_tube.cuts_near_axis([pick_tube.STANDBY_BACK, outside])
    assert not pick_tube.cuts_near_axis([pick_tube.STANDBY, outside, pick_tube.OUT_VIA[:2]])
    # 軸に近い所でつかむこと自体は、途中で近づくのとは別（両端は数えない）
    assert not pick_tube.cuts_near_axis([(100.0, 60.0), (150.0, 90.0)])


def test_the_wrist_twist_for_standing_a_tube_puts_the_cap_up():
    """工具を外へ水平に向けると、爪の回る軸は、ひねり -90° で上、+90° で下を向く（腕のモデルで確かめる）。"""
    import mujoco
    from arm import JOINTS, PAN_AXIS_X, TABLE_Z, solve_ik
    from repeatability import _scene

    model, data = _scene()
    up = {}
    for roll in (-90.0, 90.0):
        data.qpos[model.joint("wrist_roll").qposadr] = math.radians(roll)
        forward, left = pick_tube.STAND_SPOT
        target = [PAN_AXIS_X + forward, left, TABLE_Z + pick_tube.STAND_HEIGHTS[0]]
        angles, error = solve_ik(model, data, target, pitch_deg=90.0)
        for name, angle in zip(JOINTS, angles, strict=True):
            data.qpos[model.joint(name).qposadr] = math.radians(angle)
        mujoco.mj_forward(model, data)
        up[roll] = data.xmat[model.body("gripper").id].reshape(3, 3)[2, 1]
        assert error < 2.0
    assert up[-90.0] > 0.99 and up[90.0] < -0.99


def test_verdict_also_reads_the_gripper_while_the_tube_is_held_upright():
    def rows(closed, lifted, shown):
        return [{"label": label, "joint": "6", "arrived": str(value)}
                for label, value in (("閉じる", closed), ("持ち上げる", lifted), ("見せる1", 2131),
                                     ("見せる2", shown))]

    assert pick_tube.verdict(rows(2130, 2130, 2128)).startswith("つかんで起こしました")
    assert pick_tube.verdict(rows(2130, 2130, 2023)).startswith("起こす途中で抜けました")


F_PX, NADIR, HEIGHT = 950.0, (150.0, 0.0), 600.0  # 作り物のカメラ：焦点距離[画素]、真下の机の点、高さ[mm]
MARKER_SPOTS = {0: (430.0, -150.0), 2: (430.0, 150.0), 3: (-130.0, -150.0), 5: (-130.0, 150.0)}  # 目印の中心


def camera_at(shift=(0.0, 0.0, 0.0), turn_deg: float = 0.0) -> dict:
    """真下を向いた作り物のカメラ（机の座標。画像の右が机の x、画像の上が机の y）。shift と turn_deg で、
    カメラだけを動かす。"""
    down, _ = cv2.Rodrigues(np.array([math.pi, 0.0, 0.0]))
    yaw, _ = cv2.Rodrigues(np.array([0.0, 0.0, math.radians(turn_deg)]))
    rotation = down @ yaw
    rvec, _ = cv2.Rodrigues(rotation)
    centre = np.array([NADIR[0] + shift[0], NADIR[1] + shift[1], HEIGHT + shift[2]])
    return {"matrix": [[F_PX, 0.0, 640.0], [0.0, F_PX, 360.0], [0.0, 0.0, 1.0]], "distortion": [0.0] * 5,
            "rvec": rvec.ravel().tolist(), "tvec": (-rotation @ centre).tolist()}


def desk_scene(rack_at=(170.0, 0.0), turn_deg: float = 0.0, hidden=(), camera: dict | None = None,
               markers=(0, 2, 3, 5), marker_moved=None):
    """作り物のカメラで撮った机の写真：目印（ArUco）と、千鳥の穴の開いた棚の上の板（青、机から 55 mm）と、
    棚より大きく写る夜の黒い皿。戻り値は、写真、動かす前のカメラで目印の位置を記録したことにした記録
    （camera_pose_*.json の形）、25 穴の本当の位置（机の座標）。hidden の番号（0 始まり）の穴は描かない。
    marker_moved = (番号, (dx, dy)) で、その目印だけを机の上で動かして撮る（記録はそのまま）。"""
    camera = camera or camera_at()
    recorded = {**camera_at(), "markers_mm": {}}
    image = np.zeros((720, 1280, 3), np.uint8)

    def pixels(points, height: float = 0.0) -> np.ndarray:
        points = np.asarray(points, np.float64)
        return calib.to_pixel(np.column_stack([points, np.full(len(points), height)]), camera)

    def square(centre, side: float) -> np.ndarray:  # 左上、右上、右下、左下（目印の画像の角の順）
        x, y, half = centre[0], centre[1], side / 2
        return np.array([[x - half, y + half], [x + half, y + half],
                         [x + half, y - half], [x - half, y - half]])

    dictionary = cv2.aruco.getPredefinedDictionary(calib.DICTIONARY)
    tile_corners = np.float32([[-0.5, -0.5], [199.5, -0.5], [199.5, 199.5], [-0.5, 199.5]])
    for key, spot in MARKER_SPOTS.items():
        recorded["markers_mm"][str(key)] = square(spot, 40.0).tolist()
        if key not in markers:
            continue
        at = np.add(spot, marker_moved[1]) if marker_moved and marker_moved[0] == key else spot
        cv2.fillPoly(image, [np.round(pixels(square(at, 70.0)) * 16).astype(np.int32)], (255, 255, 255),
                     cv2.LINE_AA, 4)  # 目印のまわりの白
        warp = cv2.getPerspectiveTransform(tile_corners, pixels(square(at, 40.0)).astype(np.float32))
        tile = cv2.aruco.generateImageMarker(dictionary, key, 200).astype(np.float64)
        drawn = cv2.warpPerspective(tile, warp, (1280, 720), flags=cv2.INTER_LINEAR)[..., None]
        cover = cv2.warpPerspective(np.ones((200, 200)), warp, (1280, 720), flags=cv2.INTER_LINEAR)[..., None]
        image = np.round(image * (1.0 - cover) + drawn * cover).astype(np.uint8)
    turn = math.radians(turn_deg)
    rotate = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    outline = np.array([[100.0, 85.0], [-100.0, 85.0], [-100.0, -85.0], [100.0, -85.0]])  # 200 × 170 mm
    plate = np.array(rack_at) + outline @ rotate.T
    cv2.fillPoly(image, [np.round(pixels(plate, pick_tube.RACK_TOP_MM) * 16).astype(np.int32)], (255, 80, 0),
                 cv2.LINE_AA, 4)  # 棚の青（BGR）
    holes = pick_tube.rack_layout(np.array(rack_at), turn)
    radius = F_PX * pick_tube.RACK_HOLE_MM / 2 / (HEIGHT - pick_tube.RACK_TOP_MM)
    for k, (u, v) in enumerate(pixels(holes, pick_tube.RACK_TOP_MM)):
        if k not in hidden:
            cv2.circle(image, (round(u * 16), round(v * 16)), round(radius * 16), (40, 40, 40), -1,
                       cv2.LINE_AA, 4)
    # 夜の黒い皿：青みのある暗い色（彩度 150、明るさ 100）で、棚より大きく写る。棚と取り違えない
    cv2.rectangle(image, (870, 0), (1030, 719), (100, 62, 40), -1)
    return image, recorded, holes


@pytest.mark.parametrize("turn", [0.0, 180.0, 12.0])
def test_the_rack_is_read_and_numbered_on_the_desk_without_the_arm_calibration(monkeypatch, turn):
    """机の目印でカメラを求め直し、棚の穴を机の座標で見つけて番号を振る。腕に貼ったシールで合わせた古い
    カメラ（to_arm）は使わない。外形は同じでも、向きが 180° 違えば、半ピッチずれた列が入れ替わる。それも
    見分ける。見えない 2 つの穴も、並びから 0.2 mm 以内に出る（作り物の絵での測る精度。カメラ側に許す誤差
    CAMERA_SHARE_MM より十分小さい）。"""
    def old_camera(*args, **kwargs):
        raise AssertionError("棚の読みに、腕に貼ったシールで合わせたカメラを使った")

    monkeypatch.setattr(pick_tube, "to_arm", old_camera)
    image, recorded, holes = desk_scene(turn_deg=turn, hidden=(23, 24))
    found = pick_tube.locate_rack(image, pick_tube.desk_camera(image, recorded))
    assert found["seen_hole"] == list(range(1, 24))
    assert np.linalg.norm(np.array(found["holes_desk"]) - holes, axis=1).max() < 0.2
    assert max(found["hole_loo_mm"]) < found["hole_gate_mm"]


def test_the_half_turned_rack_is_told_apart_only_by_the_end_holes_of_the_shifted_rows():
    """180° 回して半ピッチずらした並びは、1 つおきの列の片方の端の穴（0 始まりで 5 と 15）以外と重なる。
    その 2 つが見えていれば向きが決まり、見えていなければ、どちらの向きでも同じ数の穴が合う。"""
    holes = pick_tube.rack_layout(np.array([170.0, 0.0]), math.radians(8.0))
    every = pick_tube.fit_rack(holes, np.array([170.0, 0.0]), math.radians(8.0))
    assert every["paired"] == 25 and every["other"]["paired"] == 23
    tied = pick_tube.fit_rack(np.delete(holes, [5, 15], axis=0), np.array([170.0, 0.0]), math.radians(8.0))
    assert tied["paired"] == tied["other"]["paired"] == 23


def test_a_rack_whose_turning_end_holes_are_hidden_is_not_numbered():
    """向きを決める端の穴が写っていなければ、番号を当て推量で振らずに止まる。"""
    image, recorded, _ = desk_scene(hidden=(5, 15))
    with pytest.raises(SystemExit, match="向き"):
        pick_tube.locate_rack(image, pick_tube.desk_camera(image, recorded))


def test_one_hole_seen_off_the_layout_stops_and_a_smaller_miss_cannot_move_a_target_beyond_the_camera_share():
    """1 つ抜きの残差がしきい値を超えた穴があれば止まる。しきい値より小さい見つけ違いの穴が 1 つ混ざっても、
    腕が狙う 25 穴の並びは、カメラ側に許す誤差（CAMERA_SHARE_MM）までしか動かない（しきい値の決め方の約束）。
    穴が少ないほど、1 つの穴の効きが大きく、しきい値は厳しくなる。"""
    holes = pick_tube.rack_layout(np.array([170.0, 0.0]), math.radians(8.0))
    index = list(range(25))
    _, _, gate = pick_tube.check_holes(holes, index)
    for k in index:
        nudged = holes.copy()
        nudged[k] += 0.99 * gate * np.array([0.6, 0.8])
        placed, _, _ = pick_tube.check_holes(nudged, index)  # 止まらない
        assert np.linalg.norm(placed - holes, axis=1).max() <= pick_tube.CAMERA_SHARE_MM
    nudged = holes.copy()
    nudged[0] += 1.05 * gate * np.array([0.6, 0.8])
    with pytest.raises(SystemExit, match="1 番の穴"):
        pick_tube.check_holes(nudged, index)
    few = [0, 2, 4, 6, 12, 18, 20, 24]
    assert pick_tube.check_holes(holes[few], few)[2] < gate


def test_the_camera_is_posed_from_the_desk_markers_and_markers_that_disagree_stop_it():
    """カメラが動いても、机の目印で求め直せる。目印が 1 枚欠けていたり、1 枚だけ動いていたりしたら止まる。"""
    moved = camera_at(shift=(3.0, -2.0, 1.0), turn_deg=0.5)
    image, recorded, _ = desk_scene(camera=moved)
    camera = pick_tube.desk_camera(image, recorded)
    assert max(camera["marker_offsets_mm"].values()) < 0.1
    probe = calib.to_pixel(np.array([[170.0, 0.0, pick_tube.RACK_TOP_MM]]), moved)
    assert np.abs(calib.to_table(probe, pick_tube.RACK_TOP_MM, camera) - [170.0, 0.0]).max() < 0.05
    image, recorded, _ = desk_scene(markers=(0, 2, 3))
    with pytest.raises(SystemExit, match="目印 5 番が見えません"):
        pick_tube.desk_camera(image, recorded)
    image, recorded, _ = desk_scene(marker_moved=(3, (1.5, 0.0)))
    with pytest.raises(SystemExit, match="互いに合いません"):
        pick_tube.desk_camera(image, recorded)


def test_a_run_checks_the_rack_against_its_reading_and_does_not_take_a_moved_camera_for_a_moved_rack(
        monkeypatch, tmp_path):
    """走らせる前の写真で棚を読み直し、保存した読みと比べる。カメラだけが動いた写真では止まらない
    （目印で求め直さずに読むと、数 mm 動いたように見える）。棚がカメラ側に許す誤差（CAMERA_SHARE_MM）より
    動いた写真と、目印が欠けて確かめられない写真では止まる。それより小さく動いたときは、動いた量を返す。"""
    image, recorded, _ = desk_scene()
    pose = tmp_path / "camera_pose.json"
    pose.write_text(json.dumps(recorded), encoding="utf-8")
    monkeypatch.setattr(pick_tube, "CAMERA_POSE_FILE", pose)
    saved = {**pick_tube.locate_rack(image, pick_tube.desk_camera(image)), "path": "rack_20261027_2000.json"}
    camera_moved, _, _ = desk_scene(camera=camera_at(shift=(3.0, -2.0, 1.0), turn_deg=0.5))
    assert pick_tube.rack_still(saved, camera_moved) < pick_tube.CAMERA_SHARE_MM
    as_recorded = pick_tube.locate_rack(camera_moved, recorded)  # 目印で求め直さない
    assert pick_tube.rack_shift(saved, as_recorded) > 1.0
    nudged, _, _ = desk_scene(rack_at=(170.0 + 0.5 * pick_tube.CAMERA_SHARE_MM, 0.0))
    assert abs(pick_tube.rack_still(saved, nudged) - 0.5 * pick_tube.CAMERA_SHARE_MM) < 0.1
    rack_moved, _, _ = desk_scene(rack_at=(170.0 + 1.25 * pick_tube.CAMERA_SHARE_MM, 0.0))
    with pytest.raises(SystemExit, match="動いています"):
        pick_tube.rack_still(saved, rack_moved)
    covered, _, _ = desk_scene(markers=(0, 2, 5))
    with pytest.raises(SystemExit, match="確かめられません"):
        pick_tube.rack_still(saved, covered)


def test_a_rack_record_read_the_old_way_is_not_used(monkeypatch, tmp_path):
    """机の座標で番号を振り、穴を 1 つずつ確かめる読み方より前の記録は、知らずに使わない。"""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    monkeypatch.setattr(pick_tube, "ROOT", tmp_path)
    (raw / "rack_20261026_2142.json").write_text(json.dumps({"holes": [], "filled": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="読み直して"):
        pick_tube.rack_state()
    now = {"holes": [], "filled": [], "hole_loo_mm": [], "desk_camera": pick_tube.CAMERA_POSE_FILE.name}
    (raw / "rack_20261027_2000.json").write_text(json.dumps(now), encoding="utf-8")
    assert pick_tube.rack_state()["path"].endswith("rack_20261027_2000.json")


def test_moves_outside_the_range_the_camera_fit_was_made_from_are_named():
    """カメラと腕を合わせた範囲（工具の先端の距離・高さ・向き）の外の点だけ、何がどれだけ外かを返す。"""
    span = {"radius_mm": [262.0, 393.0], "height_mm": [160.0, 225.0], "bearing_deg": [-51.0, 49.0]}
    inside = {"真ん中": (300.0, 0.0, 190.0), "端の近く": (255.0, -170.0, 157.0)}  # 余裕（5 mm、3°）の中
    assert pick_tube.outside_range(inside, span) == []
    notes = pick_tube.outside_range({"差し込み終わり": (206.7, -206.6, 87.5)}, span)
    assert len(notes) == 1 and "高さ 88" in notes[0] and "160〜225" in notes[0]


def test_the_rack_fit_of_2026_10_21_was_made_only_above_the_insertion_heights():
    """10-21 の合わせ（範囲が書かれていない古い形）は、もとの記録から範囲を数え直す。工具の先端
    160〜225 mm で、差し込む高さ（90〜135 mm）を含んでいない。"""
    span = pick_tube.fit_range("camera_arm_20261021_2310.json")
    assert span["height_mm"] == [160.0, 225.0] and span["radius_mm"][0] > 255.0
    assert pick_tube.fit_range("rack_20261026_2142.json") is None  # カメラと腕の合わせでないもの


def test_grasps_outside_the_measured_grasp_height_table_are_named():
    """つかむ高さの表は 140〜252 mm の 3 か所の実測。外では説明を返し、中では None。"""
    assert pick_tube.grasp_height_outside(200.0) is None
    assert "120 mm" in pick_tube.grasp_height_outside(120.0)
    assert "260 mm" in pick_tube.grasp_height_outside(260.0)


@pytest.mark.parametrize("brightness", [1.0, 0.5])
def test_the_hole_centre_comes_from_the_rim_even_with_patterns_inside_the_hole(brightness):
    """中心は上の板の縁だけから出す。穴の奥に黒い丸（下の板の穴）や、縁に接して板と同じ明るさの所（縁が
    見えない向き）が写っていても、中心の見当が 3 画素ずれていても、当てはめた中心は本当の中心から 0.1 画素
    （約 0.06 mm。カメラ側に許す誤差 CAMERA_SHARE_MM の 1.6 mm より十分小さい）、半径は 0.1 画素以内。
    円は、1 画素を 8 × 8 に分けて塗った割合で描く（縁の位置が正確に分かる）。
    露出が変わって全体が半分の明るさに写っても同じ（しきい値は上の板の明るさに対する割合。決め打ちの差 30
    では、半分の明るさで板と穴の差が 27 になり、縁を拾えなかった）。"""
    truth, radius = np.array([100.37, 99.62]), 26.0

    def share(centre, r, split=8):  # 各画素のうち、円の中に入る割合（画素 i は i − 0.5 から i + 0.5 まで）
        ys, xs = (np.mgrid[0:200 * split, 0:200 * split] + 0.5) / split - 0.5
        inside = (xs - centre[0]) ** 2 + (ys - centre[1]) ** 2 < r * r
        return inside.reshape(200, split, 200, split).mean(axis=(1, 3))[..., None]

    plate, hole, black = np.array([255.0, 163.0, 2.0]), np.array([200.0, 110.0, 0.0]), np.full(3, 20.0)
    image = plate + (hole - plate) * share(truth, radius)  # 上の板（緑 163）に、穴の中（暗い青）
    image += (black - image) * share(truth + (9, 12), 9)  # 下の板の穴（黒）。縁のすぐ内側まで来る
    image += (plate - image) * share(truth + (-17, -3), 10)  # 縁に接して、上の板と同じ明るさに写る所
    image = cv2.GaussianBlur((image * brightness).astype(np.float32), (0, 0), 0.8).round().astype(np.uint8)
    found = pick_tube.refine_hole(pick_tube.rim_image(image), truth + (2.5, -1.5), radius)
    assert np.linalg.norm(found["centre"] - truth) < 0.1 and abs(found["radius"] - radius) < 0.1
    assert found["used"].sum() < pick_tube.RIM_RAYS  # 縁の見えない向きは使っていない


def test_the_holes_the_first_search_missed_get_a_guess_from_the_staggered_layout():
    """番号の付いた 22 穴の画素から、残り 3 穴の見当が並びどおりに出る（写真の上で斜めに縮んでいても）。"""
    def at(k):
        i, j = divmod(k, 5)
        u, v = i - 2, (j - 2) + (0.25 if i % 2 == 0 else -0.25)
        return np.array([300.0 + 55.0 * u + 0.4 * v, 340.0 - 1.2 * u + 62.0 * v])

    found = {k: at(k) for k in range(25) if k not in (4, 5, 9)}
    guess = pick_tube.lattice_guess_px(found)
    assert all(np.linalg.norm(guess[k] - at(k)) < 1e-6 for k in range(25))


def test_a_rack_hole_next_to_a_filled_one_is_skipped_and_the_far_holes_go_first(monkeypatch):
    monkeypatch.setattr(pick_tube, "reachable_upright", lambda *args: True)
    def plan_at(hole, roll, shift, model, data, depth=None):
        return {"forward": hole[0], "left": hole[1], "approach": (hole[0] - 10.0, hole[1]),
                "height": 87.0, "above": 148.0, "roll": roll, "pitch": 90.0, "lean_deg": 0.0,
                "residual_mm": 0.0}

    monkeypatch.setattr(pick_tube, "rack_plan", plan_at)
    holes = [[100.0 + 36.0 * i, -150.0 - 36.0 * j] for i in range(5) for j in range(5)]
    state = {"holes": holes, "filled": []}
    first = pick_tube.rack_hole(state, -90.0, 20.0, None, None)
    assert math.hypot(*holes[first["index"]]) == max(math.hypot(*hole) for hole in holes)  # 遠い穴から
    state["filled"] = [first["index"]]
    second = pick_tube.rack_hole(state, -90.0, 20.0, None, None)
    gap = np.linalg.norm(np.array(holes[second["index"]]) - np.array(holes[first["index"]]))
    assert gap >= pick_tube.RACK_NEIGHBOUR_MM  # 隣（36 mm）は使わない


def test_the_rack_insertion_heights_follow_the_measured_rack_and_the_grasp_shift():
    """先が机から 4 mm の所まで差し込む。蓋の側へ 20 mm ずらして持てば、爪は上の板より上にある。"""
    grip = pick_tube.TUBE_LENGTH_MM - pick_tube.CAP_TO_CENTRE_MM - 6.5 + pick_tube.RACK_SHIFT_MM
    seated = pick_tube.RACK_SEATED_TIP_MM + grip
    assert seated - pick_tube.JAW_HALF_WIDTH_MM > pick_tube.RACK_TOP_MM + 15.0  # 爪の下の縁と、上の板との間
    above = pick_tube.RACK_TOP_MM + pick_tube.RACK_ABOVE_MM + grip
    assert above - grip > pick_tube.RACK_TOP_MM  # 待つ所では、チューブの先は上の板より上


def test_the_held_tube_is_brought_upright_and_its_axis_crosses_the_hole_at_the_plate():
    """工具を水平にしただけでは、モデルでチューブが 2.8° 傾く。傾きとひねりを直すと縦に合い、
    軸が上の板の高さで穴の中心を通る（前の逆運動学では 1.4〜1.8° 残った）。"""
    from repeatability import _scene

    model, data = _scene()
    hole = (186.0, -218.0)
    for roll in (90.0, -90.0):
        placed = pick_tube.rack_plan(hole, roll, 20.0, model, data)
        assert placed["lean_deg"] < 0.05 and placed["residual_mm"] < 0.05
        axis, held, _ = pick_tube._held_axis(placed["forward"], placed["left"], placed["height"],
                                             placed["roll"], placed["pitch"], model, data)
        up = axis if axis[2] > 0 else -axis
        crossing = held + up * ((pick_tube.RACK_TOP_MM - held[2]) / up[2])
        assert np.linalg.norm(crossing[:2] - np.array(hole)) < 0.5


def test_the_release_plan_lowers_the_tip_only_until_it_is_in_the_top_hole():
    """放すやり方（depth）では、下ろし終わりが、先を上の板から RACK_RELEASE_DEPTH_MM 下ろした高さになる
    （底まで差し込む計画より、その差だけ高い）。底まで差し込む計画と同じく、チューブは縦で、軸が上の板の
    高さで穴の中心を通る。"""
    from repeatability import _scene

    model, data = _scene()
    hole, grip = (186.0, -218.0), pick_tube._grip_from_tip(20.0)
    for roll in (90.0, -90.0):
        released = pick_tube.rack_plan(hole, roll, 20.0, model, data, pick_tube.RACK_RELEASE_DEPTH_MM)
        seated = pick_tube.rack_plan(hole, roll, 20.0, model, data)
        depth = pick_tube.RACK_RELEASE_DEPTH_MM
        assert released["height"] == pytest.approx(pick_tube.RACK_TOP_MM - depth + grip)
        assert released["height"] - seated["height"] == pytest.approx(
            pick_tube.RACK_TOP_MM - depth - pick_tube.RACK_SEATED_TIP_MM)
        assert released["lean_deg"] < 0.05 and released["residual_mm"] < 0.05
        axis, held, _ = pick_tube._held_axis(released["forward"], released["left"], released["height"],
                                             released["roll"], released["pitch"], model, data)
        up = axis if axis[2] > 0 else -axis
        crossing = held + up * ((pick_tube.RACK_TOP_MM - held[2]) / up[2])
        assert np.linalg.norm(crossing[:2] - np.array(hole)) < 0.5


def test_a_released_run_is_kept_as_one_row_with_the_hole_the_target_and_the_joints_at_release(tmp_path):
    """放した 1 回は、狙った穴（番号、並びの位置、縁から測った中心、腕の座標）、狙った先端の位置（補正は
    今は 0）、「開く」で止まった所の関節（狙い・指令・実測）を 1 行に残す。放す所まで行かなかった回は
    残さない。"""
    rack = {"path": "/x/rack_20261027_2323.json", "seen_hole": [1, 12],
            "seen_desk": [[1.0, 2.0], [-15.2, 77.5]], "holes_desk": [[float(k), 0.0] for k in range(25)],
            "holes": [[200.0 + k, -190.0] for k in range(25)]}
    place = {"index": 11, "forward": 206.7, "left": -206.0, "height": 133.5, "pitch": 90.9, "roll": 92.8,
             "lean_deg": 1.7}
    rows = [{"label": label, "joint": str(j), "wanted": str(2000 + j), "commanded": str(2010 + j),
             "arrived": str(2005 + j), "tip_error_mm": "0.8"}
            for label in ("閉じる", "持ち上げる", "開く") for j in range(1, 7)]
    row = pick_tube.trial_row("215141", rack, place, rows, 0.12, photo="215300_rack_trial.jpg",
                              stops_file="pick_place_picktube_smooth_20261028_directional.csv")
    assert row["hole"] == 12 and row["rack"] == "rack_20261027_2323.json"
    assert (row["seen_desk_x"], row["hole_desk_x"], row["hole_forward"]) == (-15.2, 11.0, 211.0)
    assert row["target_height"] == 133.5 and row["correction_forward"] == 0.0
    assert [row[f"arrived_{j}"] for j in range(1, 6)] == ["2006", "2007", "2008", "2009", "2010"]
    assert row["release_depth_mm"] == pick_tube.RACK_RELEASE_DEPTH_MM and row["rack_moved_mm"] == 0.12
    path = pick_tube.log_trial(row, tmp_path)
    saved = list(csv.DictReader(path.open(encoding="utf-8")))
    assert list(saved[0]) == list(pick_tube.TRIAL_FIELDS) and saved[0]["run"] == "215141"
    stopped = [r for r in rows if r["label"] != "開く"]
    assert pick_tube.trial_row("215141", rack, place, stopped, 0.12) is None


def test_the_held_cap_is_found_as_a_circle_of_the_cap_size_near_where_the_model_expects_it(monkeypatch):
    """青い板の上でも、蓋の大きさの円として見つけ、見込みと同じ高さの点として腕の座標に直す。"""
    import camera_align

    camera = camera_align.looking_down(under=(198.0, 1.0), height=563.0)
    monkeypatch.setattr(pick_tube, "CAMERA", camera)
    expected = np.array([200.0, -200.0, 193.0])
    true = expected + np.array([4.0, -3.0, 0.0])
    image = np.full((720, 1280, 3), (230, 120, 20), np.uint8)  # 棚の青
    centre = camera_align.project(np.array([true]), camera)[0]
    radius = pick_tube.TUBE_RADIUS_MM * camera["focal_px"] / (563.0 - 193.0)
    cv2.circle(image, (round(centre[0]), round(centre[1])), round(radius), (255, 170, 60), -1)
    found = pick_tube.find_cap_top(image, expected)
    assert found is not None and np.linalg.norm(np.subtract(found, true[:2])) < 1.0
    hole_sized = np.full((720, 1280, 3), (230, 120, 20), np.uint8)  # 穴（半径 14.5 mm、高さ 55 mm）は採らない
    hole = camera_align.project(np.array([[*expected[:2], 55.0]]), camera)[0]
    hole_radius = round(14.5 * camera["focal_px"] / (563.0 - 55.0))
    cv2.circle(hole_sized, (round(hole[0]), round(hole[1])), hole_radius, (40, 40, 40), -1)
    assert pick_tube.find_cap_top(hole_sized, expected) is None


def test_rack_motion_is_measured_finer_than_a_pixel_even_with_part_of_the_rack_hidden(monkeypatch):
    """棚の青い所を位相相関で合わせる。腕が同じ所を隠していても、写っている所で 1 画素より細かく出る。"""
    monkeypatch.setattr(pick_tube, "to_arm", lambda pixel, height=0.0: (pixel[1] * 0.5, -pixel[0] * 0.5))
    image = np.zeros((720, 1280, 3), np.uint8)
    cv2.rectangle(image, (200, 150), (520, 500), (255, 80, 0), -1)
    for k in range(25):
        cv2.circle(image, (240 + 60 * (k % 5), 190 + 70 * (k // 5)), 22, (40, 40, 40), -1)
    moved = cv2.warpAffine(image, np.float32([[1, 0, 1.5], [0, 1, -0.8]]), (1280, 720))
    for picture in (image, moved):
        cv2.rectangle(picture, (300, 120), (420, 330), (30, 30, 30), -1)  # 同じ所に腕
    assert pick_tube.rack_moved(image, image) < 0.01
    assert abs(pick_tube.rack_moved(image, moved) - math.hypot(1.5, 0.8) * 0.5) < 0.15


# 蓋の向き：2026-11-09 の回（−90° になった）と、11-04 の回（+90° だった）
@pytest.mark.parametrize("yaw_deg", [34.8, -37.6])
@pytest.mark.parametrize("stand", [-90.0, 90.0])
def test_a_rack_grasp_is_chosen_so_the_tube_stands_at_the_set_wrist_twist(monkeypatch, yaw_deg, stand):
    """棚へ運ぶときは、決めたひねり（stand）で立てられる持ち方だけを選ぶ。前は、2 通りの持ち方のうち腕に近い
    ほうを選んでいたので、皿の上のチューブの向きしだいで、ひねりが +90° と −90° に入れ替わった。"""
    from repeatability import _scene

    monkeypatch.setattr(pick_tube, "aligned_roll", ALIGNED_ROLL)
    monkeypatch.setattr(pick_tube, "jaw_off", JAW_OFF)
    model, data = _scene()
    tube = {"forward": 178.0, "left": 87.5, "yaw": math.radians(yaw_deg), "sides": 2}
    chosen = pick_tube.plan(tube, [], model, data, (pick_tube.RACK_SHIFT_MM,), stand)
    assert chosen is not None
    assert pick_tube.stand_roll(chosen, model, data) == stand


def test_a_taught_pose_replaces_the_release_point_and_gives_back_the_same_joints():
    """jog で教えた姿勢（関節の読み）から作った放す所は、工具の先端の位置・高さ・傾き・ひねりが
    その姿勢と同じで、計画の逆運動学で解き直すと、同じ関節の角度に戻る。"""
    import pick_place_run as runner
    from arm import PAN_AXIS_X, TABLE_Z, solve_ik
    from repeatability import _scene

    model, data = _scene()
    planned = pick_tube.rack_plan((186.0, -218.0), -90.0, 20.0, model, data, pick_tube.RACK_RELEASE_DEPTH_MM)
    roll, pitch = planned["roll"] - 5.5, planned["pitch"] + 1.0  # 教えるときに、ひねりと傾きを直したとする
    runner.set_roll(model, data, roll)
    target = [PAN_AXIS_X + planned["forward"] + 6.0, planned["left"] - 9.0, TABLE_Z + planned["height"] - 4.0]
    angles, _ = solve_ik(model, data, target, pitch_deg=pitch)
    raw = runner.to_raw(angles, 2104, roll)
    row = {**{f"raw{sid}": str(value) for sid, value in raw.items()}, "measured_at": "2026-11-09T22:43:11"}
    place = pick_tube.taught_place(planned, row, model, data)
    assert place["forward"] == pytest.approx(planned["forward"] + 6.0, abs=0.3)
    assert place["left"] == pytest.approx(planned["left"] - 9.0, abs=0.3)
    assert place["height"] == pytest.approx(planned["height"] - 4.0, abs=0.3)
    assert place["pitch"] == pytest.approx(pitch, abs=0.1) and place["roll"] == pytest.approx(roll, abs=0.1)
    assert place["above"] == planned["above"] and place["taught"] == row["measured_at"]
    runner.set_roll(model, data, place["roll"])
    goal = [PAN_AXIS_X + place["forward"], place["left"], TABLE_Z + place["height"]]
    again, error = solve_ik(model, data, goal, pitch_deg=place["pitch"])
    back = runner.to_raw(again, 2104, place["roll"])
    assert error < 0.01 and all(abs(back[sid] - raw[sid]) <= 1 for sid in (1, 2, 3, 4, 5))


def test_verdict_of_a_run_that_did_not_stop_after_lifting_reads_before_release():
    """止まらずに運んだ回（--seat）は、持ち上げた所では読まない。閉じたときと、底の手前で放す前の読みで
    決める。今までの回（持ち上げた所で読む）の判定は変わらない。"""
    def rows(closed, placed):
        return [{"label": "閉じる", "joint": "6", "arrived": str(closed)},
                {"label": "放す前", "joint": "6", "arrived": str(placed)},
                {"label": "開く", "joint": "6", "arrived": "2298"}]

    assert pick_tube.verdict(rows(2123, 2121)).startswith("つかんで運びました")
    assert pick_tube.verdict(rows(2126, 2030)).startswith("運ぶ途中で抜けました")
    assert pick_tube.verdict(rows(2023, 2023)).startswith("つかめていません")
    old = [{"label": "閉じる", "joint": "6", "arrived": "2118"},
           {"label": "持ち上げる", "joint": "6", "arrived": "2117"}]
    assert pick_tube.verdict(old).startswith("つかんで持ち上げました")
    assert pick_tube.verdict(old[:1]).startswith("判定できません")


def test_a_seated_run_is_kept_with_its_depth_the_correction_from_the_plan_and_the_reading_before_release():
    """底の手前で放した回は、放した深さ（SEAT_DEPTH_MM）と、最初の計算からの補正（教えた穴から当てた位置
    − 計画）と、放す前のグリッパの読みを残す（補正の列が 0 のままだった。2026-11-10 の見直しの 4）。"""
    rack = {"path": "/x/rack_20261112_1201.json", "seen_hole": [10], "seen_desk": [[3.0, 4.0]],
            "holes_desk": [[float(k), 0.0] for k in range(25)],
            "holes": [[200.0 + k, -190.0] for k in range(25)]}
    planned = {"forward": 250.0, "left": -235.0, "height": 87.5}
    place = {"index": 9, "forward": 241.7, "left": -215.5, "height": 90.5, "pitch": 89.6, "roll": -92.0,
             "lean_deg": 0.0}
    rows = [{"label": label, "joint": str(j), "wanted": "2000", "commanded": "2010", "arrived": "2005",
             "tip_error_mm": "0.8"} for label in ("閉じる", "放す前", "開く") for j in range(1, 7)]
    rows = [{**r, "arrived": "2121"} if (r["label"], r["joint"]) == ("放す前", "6") else r for r in rows]
    row = pick_tube.trial_row("142803", rack, place, rows, 0.1, depth=pick_tube.SEAT_DEPTH_MM,
                              planned=planned)
    assert row["release_depth_mm"] == pick_tube.SEAT_DEPTH_MM
    assert (row["correction_forward"], row["correction_left"], row["correction_height"]) == (-8.3, 19.5, 3.0)
    assert row["grip_placed"] == "2121" and row["grip_lifted"] == ""
    assert set(row) | {"measured_at"} == set(pick_tube.TRIAL_FIELDS)


def test_command_for_a_seated_run_passes_through_without_stopping_and_checks_the_held_tube():
    """--seat の計画：真上へ SEAT_LIFT_MM、持ち上げた所では止まらず（--lift-hold 0）、穴の真上の高い所
    （SEAT_ABOVE_MM）へ関節をつないで、旋回を遅らせて行き、真下へ下ろして、放す前に止まって読む。送る点
    そのもので、腕と棚の板、持ったチューブと机・棚の板・皿のほかのチューブを見る。"""
    import json

    chosen = {"forward": 162.7, "left": 116.2, "roll": -121.6, "tilt": 0.0, "height": 19.6, "shift": 20.0}
    board = {"name": "棚の板", "type": "box", "size": (100.0, 85.0, 27.5), "pos": (169.7, -190.7, 27.5),
             "yaw": -4.8, "clear": pick_tube.SEAT_BOARD_CLEAR_MM}
    other = {"name": "皿のチューブ", "type": "capsule", "size": (17.5,), "clear": 20.0,
             "fromto": (100.0, 50.0, 17.5, 200.0, 50.0, 17.5)}
    place = {"forward": 241.7, "left": -215.5, "roll": -92.0, "pitch": 89.6, "height": 90.5, "above": 148.5,
             "away": (7.4, -3.1), "approach": (241.7, -215.5), "seat_above": pick_tube.SEAT_ABOVE_MM,
             "seat_obstacles": [board], "lying": [other]}
    args = pick_tube.command(chosen, run=False, place=place, until="開く")

    def after(flag, count=1):
        k = args.index(flag)
        return args[k + 1:k + 1 + count]

    assert after("--clear") == [str(pick_tube.SEAT_LIFT_MM)] and after("--lift-hold") == ["0.0"]
    assert after("--flyby", 3) == ["持ち上げる", "見せる1", "運ぶ"] and after("--joint-leg") == ["見せる1"]
    assert after("--show", 6) == ["241.7", "-215.5", f"{pick_tube.SEAT_ABOVE_MM:.1f}", "89.6", "-92.0", "0"]
    assert after("--place-height") == ["90.5"] and after("--clear-place") == ["148.5"]
    assert after("--pan-delay") == [str(pick_tube.SEAT_PAN_DELAY)]
    assert after("--place-hold") == [str(pick_tube.SEAT_HOLD_S)] and after("--until") == ["開く"]
    assert json.loads(after("--obstacles")[0])[0]["clear"] == pick_tube.SEAT_BOARD_CLEAR_MM
    assert json.loads(after("--held-obstacles")[0])[0]["name"] == "皿のチューブ"
    assert after("--held-shift") == ["20.0"] and after("--travel") == [str(pick_tube.SEAT_TRAVEL)]
    assert after("--place-speed") == [str(pick_tube.SEAT_INSERT_SPEED)]


def test_a_released_run_is_kept_even_when_the_way_back_stops(tmp_path, monkeypatch):
    """放した 1 回は、戻り道（leave_rack）で止まっても、放した回として残す。写真は、腕が待機に戻れたとき
    だけ撮って付ける（棚の上に腕が残っていると、立ったかが写らない）。"""
    monkeypatch.setattr(pick_tube, "ROOT", tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    taken = []

    def snap():
        taken.append(1)
        return "170000_rack_trial.jpg"

    row = {"run": "163649", "hole": 10, "photo": ""}
    path = pick_tube.log_released(row, False, snap)
    assert taken == []
    path = pick_tube.log_released({**row, "run": "170000"}, True, snap)
    saved = list(csv.DictReader(path.open(encoding="utf-8")))
    assert [(r["run"], r["photo"]) for r in saved] == [("163649", ""), ("170000", "170000_rack_trial.jpg")]
    assert taken == [1]
