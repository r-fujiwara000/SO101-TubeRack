"""カメラの確かめの計算を、作り物のカメラで確かめる（実機も写真も使わない）。"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import camera_calib as calib  # noqa: E402

MATRIX = np.array([[1820.0, 0.0, 1275.0], [0.0, 1815.0, 742.0], [0.0, 0.0, 1.0]])
DISTORTION = np.array([0.08, -0.15, 0.001, -0.0008, 0.05])
SIZE = (2560, 1472)


def looking_down(height: float, tilt_deg: tuple[float, float] = (3.0, -2.0), yaw_deg: float = 4.0,
                 shift: tuple[float, float] = (-170.0, -110.0)) -> dict:
    """机の上 height[mm] から、少し傾いて見下ろすカメラ。"""
    rx, _ = cv2.Rodrigues(np.array([np.pi + np.radians(tilt_deg[0]), 0.0, 0.0]))
    ry, _ = cv2.Rodrigues(np.array([0.0, np.radians(tilt_deg[1]), 0.0]))
    rz, _ = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(yaw_deg)]))
    rotation = ry @ rx @ rz
    rvec, _ = cv2.Rodrigues(rotation)
    centre = np.array([-shift[0], -shift[1], height])
    return {"matrix": MATRIX.tolist(), "distortion": DISTORTION.tolist(),
            "rvec": rvec.ravel().tolist(), "tvec": (-rotation @ centre).tolist()}


def test_lens_is_recovered_from_boards_seen_at_different_tilts():
    rng = np.random.default_rng(0)
    sets = []
    while len(sets) < 14:
        camera = looking_down(rng.uniform(450, 650), tuple(rng.uniform(-20, 20, 2)), rng.uniform(-30, 30),
                              tuple(rng.uniform(-230, -100, 2)))
        corners = calib.to_pixel(calib.board_points(), camera)
        if corners.min() > 20 and (corners < np.array(SIZE) - 20).all():  # 画面に収まる置き方だけを使う
            sets.append(corners)
    matrix, distortion, rms = calib.calibrate_lens(sets, SIZE)
    assert rms < 0.01
    assert np.allclose(matrix, MATRIX, rtol=2e-3, atol=1.0)
    assert np.allclose(distortion[:2], DISTORTION[:2], atol=0.01)


def test_the_lens_does_not_depend_on_the_size_of_the_board():
    """A3 の格子（1 マス 30 mm）と、A4 に縮めて刷った同じ格子（21.2 mm）を混ぜて、全部 30 mm とみなしても、
    レンズの答えは同じ。板の大きさは、写真ごとの距離にしか効かない（大きさを s 倍すると、距離も s 倍に
    解ける）。"""
    rng = np.random.default_rng(1)
    sets = []
    while len(sets) < 14:
        square = 30.0 if len(sets) % 2 == 0 else 30.0 * 210.0 / 297.0
        camera = looking_down(rng.uniform(450, 650), tuple(rng.uniform(-20, 20, 2)), rng.uniform(-30, 30),
                              tuple(rng.uniform(-230, -100, 2)))
        corners = calib.to_pixel(calib.board_points(square), camera)
        if corners.min() > 20 and (corners < np.array(SIZE) - 20).all():
            sets.append(corners)
    matrix, distortion, rms = calib.calibrate_lens(sets, SIZE)  # 全部 30 mm とみなす
    assert rms < 0.01
    assert np.allclose(matrix, MATRIX, rtol=2e-3, atol=1.0)
    assert np.allclose(distortion[:2], DISTORTION[:2], atol=0.01)


def test_pose_from_a_flat_board_gives_back_the_camera_height_and_table_points():
    camera = looking_down(550.0)
    thickness = 5.0
    on_board = calib.board_points()
    on_board[:, 2] = thickness
    corners = calib.to_pixel(on_board, camera)
    rvec, tvec, residual = calib.camera_pose(corners, MATRIX, DISTORTION, thickness)
    solved = {**camera, "rvec": rvec.tolist(), "tvec": tvec.tolist()}
    assert residual < 0.01
    assert abs(calib.camera_height(solved) - 550.0) < 0.05
    back = calib.to_table(corners, thickness, solved)
    assert np.abs(back - on_board[:, :2]).max() < 0.01  # 画素 → 机の座標で、元の交点に戻る
    assert np.abs(calib.spacing_errors(back)).max() < 0.01


def test_a_measured_square_size_is_used_for_the_pose_and_the_spacing_check():
    """格子が 0.5 % 小さく刷られていても、実測の 1 マスを渡せば、カメラの高さと交点の間隔が合う。"""
    camera = looking_down(550.0)
    square = 29.85
    corners = calib.to_pixel(calib.board_points(square), camera)
    rvec, tvec, _ = calib.camera_pose(corners, MATRIX, DISTORTION, 0.0, square)
    solved = {**camera, "rvec": rvec.tolist(), "tvec": tvec.tolist()}
    assert abs(calib.camera_height(solved) - 550.0) < 0.05
    assert np.abs(calib.spacing_errors(calib.to_table(corners, 0.0, solved), square=square)).max() < 0.01
    rvec, tvec, _ = calib.camera_pose(corners, MATRIX, DISTORTION)  # 刷る前の 30 mm のままだと
    wrong = {**camera, "rvec": rvec.tolist(), "tvec": tvec.tolist()}
    assert abs(calib.camera_height(wrong) - 550.0 * 30.0 / square) < 0.05  # 高さを 0.5 % 高く読む


def test_a_photo_of_the_board_in_almost_the_same_place_is_not_kept_twice():
    camera = looking_down(550.0)
    first = calib.to_pixel(calib.board_points(), camera)
    nudged = calib.to_pixel(calib.board_points() + np.array([5.0, 0.0, 0.0]), camera)  # 5 mm だけずらした
    moved = calib.to_pixel(calib.board_points() + np.array([60.0, 0.0, 0.0]), camera)
    assert calib.is_new(first, [], 15.0)
    assert not calib.is_new(nudged, [first], 15.0)
    assert not calib.is_new(first[::-1], [first], 15.0)  # 180° 回った順で返ってきても、同じ置き方
    assert calib.is_new(moved, [first], 15.0)


def test_the_camera_is_found_again_from_the_desk_markers_after_it_moved():
    """カメラが少し傾いて動いても、机の目印 4 個の角だけで、新しい位置と向きを求め直せる。"""
    before = {**looking_down(600.0), "markers_mm": {}}
    for key, (x, y) in {0: (380.0, -20.0), 2: (380.0, 260.0), 3: (-60.0, -20.0), 5: (-60.0, 260.0)}.items():
        before["markers_mm"][str(key)] = [[x - 20, y + 20], [x + 20, y + 20],
                                          [x + 20, y - 20], [x - 20, y - 20]]
    after = looking_down(601.0, tilt_deg=(3.1, -2.0), yaw_deg=4.0, shift=(-171.0, -110.0))  # 0.1° と 1 mm
    seen = {int(key): calib.to_pixel(np.column_stack([np.array(c), np.zeros(4)]), after)
            for key, c in before["markers_mm"].items()}
    found = calib.repose(before, seen)
    probe = calib.to_pixel(np.array([[150.0, 100.0, 55.0]]), after)  # 棚の上の板の高さの点
    assert np.abs(calib.to_table(probe, 55.0, found) - [150.0, 100.0]).max() < 0.05
    assert abs(calib.camera_height(found) - 601.0) < 0.5 and found["reposed_markers"] == 4


def test_a_wrong_height_shifts_the_point_away_from_under_the_camera():
    camera = looking_down(550.0, tilt_deg=(0.0, 0.0), yaw_deg=0.0, shift=(0.0, 0.0))
    point = np.array([[200.0, 0.0, 15.0]])  # カメラの真下から 200 mm、机から 15 mm 上
    pixel = calib.to_pixel(point, camera)
    as_if_on_table = calib.to_table(pixel, 0.0, camera)[0]
    expected = 200.0 * 550.0 / (550.0 - 15.0)  # 机の面として読むと、外へずれる
    assert abs(as_if_on_table[0] - expected) < 0.01 and abs(as_if_on_table[1]) < 0.01
    assert np.abs(calib.to_table(pixel, 15.0, camera)[0] - point[0, :2]).max() < 0.01


def test_markers_are_found_in_a_drawn_image():
    dictionary = cv2.aruco.getPredefinedDictionary(calib.DICTIONARY)
    page = np.full((400, 700), 255, np.uint8)
    for k, marker_id in enumerate((0, 3)):
        page[100:300, 100 + 300 * k:300 + 300 * k] = cv2.aruco.generateImageMarker(dictionary, marker_id, 200)
    found = calib.find_markers(page)
    assert sorted(found) == [0, 3]
    assert np.abs(found[0][0] - np.array([100.0, 100.0])).max() < 1.5  # 最初の角は左上


def test_marker_corners_follow_a_shift_smaller_than_a_pixel():
    """目印を 0.4 画素ずらした画像では、角も 0.4 画素ほど動く（整数の画素に丸めない）。"""
    dictionary = cv2.aruco.getPredefinedDictionary(calib.DICTIONARY)
    page = np.full((300, 300), 255, np.uint8)
    page[50:250, 50:250] = cv2.aruco.generateImageMarker(dictionary, 2, 200)
    page = cv2.resize(cv2.GaussianBlur(page, (0, 0), 3.0), (75, 75),
                      interpolation=cv2.INTER_AREA)  # 目印は 1 辺 50 画素
    shifted = cv2.warpAffine(page, np.float32([[1, 0, 0.4], [0, 1, 0.0]]), (75, 75),
                             flags=cv2.INTER_LINEAR, borderValue=255)
    before, after = calib.find_markers(page)[2], calib.find_markers(shifted)[2]
    moved = after - before
    assert np.abs(moved[:, 0].mean() - 0.4) < 0.1 and np.abs(moved[:, 1].mean()) < 0.1  # 丸めると 0.25


def test_corners_are_read_from_a_picture_of_the_printed_board():
    """刷る格子（13 × 9 マス）を作り物のカメラで写した画像から、内側の交点 12 × 8 が読める。"""
    scale, margin = 4, 60.0  # 画素 / mm、格子のまわりの白
    squares = (calib.INNER[0] + 1, calib.INNER[1] + 1)
    sheet = np.full((int((squares[1] * calib.SQUARE_MM + 2 * margin) * scale),
                     int((squares[0] * calib.SQUARE_MM + 2 * margin) * scale)), 255, np.uint8)
    for row in range(squares[1]):
        for col in range(squares[0]):
            if (row + col) % 2 == 0:
                y0, x0 = (int((margin + k * calib.SQUARE_MM) * scale) for k in (row, col))
                side = int(calib.SQUARE_MM * scale)
                sheet[y0:y0 + side, x0:x0 + side] = 0
    camera = {**looking_down(520.0, shift=(-300.0, -200.0)), "distortion": [0.0] * 5}
    # 紙の四隅（mm、最初の内側の交点が原点）が画像のどこに写るかから、紙 → 画像の変換を作る
    low = -(margin + calib.SQUARE_MM)
    high_x, high_y = low + sheet.shape[1] / scale, low + sheet.shape[0] / scale
    paper = np.array([[low, low, 0.0], [high_x, low, 0.0], [high_x, high_y, 0.0], [low, high_y, 0.0]])
    source = np.array([[0, 0], [sheet.shape[1], 0], [sheet.shape[1], sheet.shape[0]], [0, sheet.shape[0]]],
                      np.float32)
    warp = cv2.getPerspectiveTransform(source, calib.to_pixel(paper, camera).astype(np.float32))
    picture = cv2.warpPerspective(sheet, warp, SIZE, borderValue=128)
    corners = calib.find_corners(picture)
    assert corners is not None and len(corners) == calib.INNER[0] * calib.INNER[1]
    wanted = calib.to_pixel(calib.board_points(), camera)
    error = min(np.abs(corners - wanted).max(), np.abs(corners[::-1] - wanted).max())  # 180° 回ることがある
    assert error < 1.0
    for flipped in (picture, cv2.flip(picture, 1)):  # 鏡に映した画像でも、読む向きは右回りにそろう
        grid = calib.find_corners(flipped).reshape(calib.INNER[1], calib.INNER[0], 2)
        along, down = grid[0, -1] - grid[0, 0], grid[-1, 0] - grid[0, 0]
        assert along[0] * down[1] - along[1] * down[0] > 0


def test_a_marker_that_moved_on_the_desk_lands_off_when_posed_from_the_others():
    """目印 1 枚ずつを、ほかの目印で求め直したカメラで机に置く。そろっていれば記録の位置に戻り、1 枚だけ
    1.5 mm 動かすと、その目印はちょうど 1.5 mm ずれて見える。1 枚抜いて 3 枚残らなければ求めない。"""
    camera = {**looking_down(600.0), "markers_mm": {}}
    spots = {0: (380.0, -20.0), 2: (380.0, 260.0), 3: (-60.0, -20.0), 5: (-60.0, 260.0)}
    for key, (x, y) in spots.items():
        camera["markers_mm"][str(key)] = [[x - 20, y + 20], [x + 20, y + 20],
                                          [x + 20, y - 20], [x - 20, y - 20]]

    def seen(moved=(0.0, 0.0)):
        out = {}
        for key, corners in camera["markers_mm"].items():
            shift = moved if key == "3" else (0.0, 0.0)
            on_desk = np.column_stack([np.array(corners) + shift, np.zeros(4)])
            out[int(key)] = calib.to_pixel(on_desk, camera)
        return out

    assert max(calib.marker_agreement(camera, seen()).values()) < 1e-3
    offsets = calib.marker_agreement(camera, seen((1.5, 0.0)))
    assert abs(offsets[3] - 1.5) < 1e-3
    three = {key: corners for key, corners in seen().items() if key != 5}
    with pytest.raises(ValueError):
        calib.marker_agreement(camera, three)
