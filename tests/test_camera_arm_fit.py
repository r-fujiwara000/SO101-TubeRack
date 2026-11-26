"""カメラを腕のモデルの座標に合わせる計算（scripts/camera_arm_fit.py）を、作り物のカメラで確かめる。"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import camera_arm_fit as fit  # noqa: E402

MATRIX = np.array([[946.0, 0.0, 624.0], [0.0, 947.0, 331.0], [0.0, 0.0, 1.0]])
DISTORTION = np.array([0.037, -0.13, 0.0, 0.002, 0.0])


def pose(angles_deg, position) -> tuple[np.ndarray, np.ndarray]:
    """カメラの向き（回転ベクトル）と並進。position はカメラの位置。"""
    rotation, _ = cv2.Rodrigues(np.radians(np.asarray(angles_deg, float)))
    return cv2.Rodrigues(rotation)[0].ravel(), -rotation @ np.asarray(position, float)


def test_the_camera_pose_is_found_from_points_and_predicts_a_left_out_point():
    truth = pose((178.0, 1.0, -2.0), (170.0, -15.0, 580.0))
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(150, 320, 20), rng.uniform(-230, 240, 20),
                              rng.uniform(190, 260, 20)])
    pixels, _ = cv2.projectPoints(points, truth[0], truth[1], MATRIX, DISTORTION)
    start = pose((180.0, 0.0, 0.0), (190.0, 0.0, 560.0))
    rvec, tvec, residual = fit.fit_pose(points, pixels.reshape(-1, 2), MATRIX, DISTORTION, start)
    assert residual.max() < 1e-3 and np.allclose(tvec, truth[1], atol=0.01)
    assert fit.leave_one_out(points, pixels.reshape(-1, 2), MATRIX, DISTORTION, (rvec, tvec)).max() < 1e-3


def test_a_point_on_the_desk_is_carried_into_the_arm_frame():
    """同じ写真の、机の座標でのカメラと、腕の座標でのカメラから、机の点を腕の座標に直せる。"""
    arm = pose((178.0, 1.0, -2.0), (170.0, -15.0, 580.0))
    desk_to_arm_true = (cv2.Rodrigues(np.radians([0.5, -0.3, 2.0]))[0], np.array([-40.0, 25.0, -21.0]))
    # 机の座標で見たカメラ：腕の座標のカメラの位置と向きを、机の座標に移したもの
    rotation_arm, _ = cv2.Rodrigues(arm[0])
    rotation_desk = rotation_arm @ desk_to_arm_true[0]
    shift_desk = rotation_arm @ desk_to_arm_true[1] + arm[1]
    desk = (cv2.Rodrigues(rotation_desk)[0].ravel(), shift_desk)
    rotation, shift = fit.desk_to_arm(arm, desk)
    point = np.array([120.0, -180.0, 55.0])
    assert np.allclose(rotation @ point + shift, desk_to_arm_true[0] @ point + desk_to_arm_true[1], atol=1e-6)


def test_the_fit_records_the_range_of_tool_positions_it_was_made_from():
    """当てはめに使った止まる所の、工具の先端の距離・高さ・向きの範囲を残す（範囲の外で使うと外挿になる）。"""
    rows = [{"target_forward": "300.0", "target_left": "0.0", "height": "165"},
            {"target_forward": "0.0", "target_left": "-280.0", "height": "225"},
            {"target_forward": "200.0", "target_left": "200.0", "height": "195"}]
    span = fit.coverage(rows)
    assert span["radius_mm"] == [280.0, 300.0] and span["height_mm"] == [165.0, 225.0]
    assert span["bearing_deg"] == [-90.0, 45.0]


def test_stops_kept_back_for_checking_are_not_used_to_fit():
    """確かめ用（check）と戻る所（revisit）は当てはめに入れない。use の列のない古い記録は、全部を使う。"""
    rows = [{"use": "fit"}, {"use": "check"}, {"use": "tilt"}, {"use": "revisit"}, {}]
    fit_rows, checks = fit.split_rows(rows)
    assert fit_rows == [{"use": "fit"}, {"use": "tilt"}, {}] and checks == [{"use": "check"}]


def test_points_kept_back_are_judged_with_the_fitted_camera():
    """当てはめたカメラで、確かめ用の点がどれだけ外れて写るか。合っていれば 0、2 mm 動かせば外れる。"""
    truth = pose((179.0, 2.0, -1.0), (180.0, -10.0, 575.0))
    rng = np.random.default_rng(3)
    points = np.column_stack([rng.uniform(150, 350, 6), rng.uniform(-200, 200, 6), rng.uniform(90, 230, 6)])
    pixels, _ = cv2.projectPoints(points, truth[0], truth[1], MATRIX, DISTORTION)
    assert fit.held_out_error(points, pixels.reshape(-1, 2), MATRIX, DISTORTION, truth).max() < 1e-6
    moved = fit.held_out_error(points + [2.0, 0.0, 0.0], pixels.reshape(-1, 2), MATRIX, DISTORTION, truth)
    assert moved.min() > 1.0
