"""カメラと腕の位置合わせの計算を、作り物のカメラとシールで確かめる（実機もカメラも使わない）。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import camera_align as align  # noqa: E402


def tilted_camera() -> dict:
    """真下向きから少し傾き、少し回り、位置もずれたカメラ。"""
    start = align.looking_down()
    rotation, _ = cv2.Rodrigues(np.array(start["rvec"]))
    extra, _ = cv2.Rodrigues(np.radians([3.0, -2.0, 5.0]))
    rotation = extra @ rotation
    position = np.array([232.0, -41.0, 518.0])
    rvec, _ = cv2.Rodrigues(rotation)
    return {**start, "rvec": rvec.ravel().tolist(), "tvec": (-rotation @ position).tolist()}


def poses(count: int, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """部品の原点と向き。工具をほぼ下に向け、向きを回し、いくつかは傾ける。"""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(count):
        origin = np.array([rng.uniform(100, 260), rng.uniform(-150, 150), rng.uniform(90, 160)])
        tilt = math.radians(30.0 if k % 4 == 0 else 0.0)
        turn, _ = cv2.Rodrigues(np.array([0.0, 0.0, rng.uniform(-2.5, 2.5)]))
        lean, _ = cv2.Rodrigues(np.array([0.0, tilt, 0.0]))
        out.append((origin, turn @ lean))
    return out


def test_pixels_go_to_the_table_and_back():
    camera = tilted_camera()
    points = np.array([[150.0, 80.0, 0.0], [240.0, -120.0, 18.0], [90.0, 10.0, 120.0]])
    for point, pixel in zip(points, align.project(points, camera), strict=True):
        back = align.to_table(tuple(pixel), point[2], camera)
        assert math.hypot(back[0] - point[0], back[1] - point[1]) < 1e-6
    assert np.allclose(align.camera_position(camera), [232.0, -41.0, 518.0])
    under = align.looking_down((190.0, 0.0), 540.0)
    assert np.allclose(align.to_table(align.IMAGE_CENTRE, 0.0, under), (190.0, 0.0))
    right, down = align.to_table((740.0, 360.0), 0.0, under), align.to_table((640.0, 460.0), 0.0, under)
    assert right[1] > 0 and abs(right[0] - 190.0) < 1e-6  # 画像の右は、腕の左
    assert down[0] > 190.0 and abs(down[1]) < 1e-6  # 画像の下は、腕の前


def test_camera_and_sticker_place_are_recovered_from_noisy_sightings():
    camera, offset = tilted_camera(), np.array([12.0, -21.0, 34.0])
    frames = poses(18)
    points = np.array([origin + turn @ offset for origin, turn in frames])
    pixels = align.project(points, camera) + np.random.default_rng(1).normal(0.0, 0.3, (len(frames), 2))
    result = align.solve(frames, pixels)
    assert result["rms_px"] < 0.8
    assert np.abs(np.array(result["offset_mm"]) - offset).max() < 2.0
    assert np.abs(align.camera_position(result) - align.camera_position(camera)).max() < 4.0
    # 使うのは、画素から机の上の点への換算。そこでの誤差を見る
    for target in ([150.0, 100.0, 18.0], [230.0, -60.0, 18.0]):
        seen = align.project(np.array([target]), camera)[0]
        there = align.to_table(tuple(seen), target[2], result)
        assert math.hypot(there[0] - target[0], there[1] - target[1]) < 1.0


def test_the_body_that_carries_the_sticker_is_told_from_the_other():
    camera, offset = tilted_camera(), np.array([5.0, 18.0, 30.0])
    rng = np.random.default_rng(2)
    observed = []
    for origin, turn in poses(16, seed=3):
        # もう一方の部品は、ひねりの分だけ回っている
        twist, _ = cv2.Rodrigues(np.array([0.0, 0.0, rng.uniform(-1.2, 1.2)]))
        above = origin + np.array([0.0, 0.0, 30.0])
        frames = {"gripper": (origin, turn), "wrist": (above, turn @ twist)}
        pixel = align.project(np.array([origin + turn @ offset]), camera)[0]
        observed.append({"pixel": pixel.tolist(), "frames": frames})
    result = align.solve_either_body(observed)
    assert result["body"] == "gripper" and result["rms_px"] < 0.5


def test_the_sticker_is_found_and_other_green_shapes_are_not():
    image = np.full((720, 1280, 3), (60, 60, 60), np.uint8)
    cv2.circle(image, (500, 300), 8, (40, 70, 250), -1)  # 赤いシール（直径 約 8 mm）
    cv2.rectangle(image, (800, 100), (900, 104), (40, 70, 250), -1)  # 細長い赤（配線など）
    cv2.rectangle(image, (694, 14), (702, 33), (40, 70, 250), -1)  # 小さな四角い赤（腕の台の部品など）
    cv2.circle(image, (300, 500), 40, (40, 70, 250), -1)  # 大きすぎる赤
    found = align.find_sticker(image, "red")
    assert found is not None and math.hypot(found[0] - 500, found[1] - 300) < 1.0
    assert align.find_sticker(np.full((720, 1280, 3), (60, 60, 60), np.uint8), "red") is None
    green = np.full((720, 1280, 3), (60, 60, 60), np.uint8)
    cv2.circle(green, (500, 300), 8, (60, 200, 60), -1)
    assert align.find_sticker(green, "green") is not None and align.find_sticker(green, "red") is None


def test_the_focal_length_is_recovered_when_the_sticker_heights_spread():
    """シールの高さがばらついていれば、焦点距離もカメラの高さと分けて求まる。固定したままだと、ずれる。"""
    camera, offset = {**tilted_camera(), "focal_px": 1060.0}, np.array([0.0, 0.0, 57.0])
    rng = np.random.default_rng(4)
    frames = []
    for k in range(24):
        origin = np.array([rng.uniform(100, 300), rng.uniform(-240, 100), 40.0 + 120.0 * (k % 3) / 2])
        lean = math.radians(30.0 if k % 4 == 0 else 0.0)
        turn, _ = cv2.Rodrigues(np.array([0.0, lean, rng.uniform(-2, 2)]))
        frames.append((origin, turn))
    points = np.array([origin + turn @ offset for origin, turn in frames])
    pixels = align.project(points, camera) + rng.normal(0.0, 0.3, (len(frames), 2))
    fitted = align.solve(frames, pixels, focal=True)
    assert abs(fitted["focal_px"] - 1060.0) < 15.0 and fitted["rms_px"] < 0.8
    fixed = align.solve(frames, pixels)  # 908 のまま
    assert fixed["rms_px"] > 3 * fitted["rms_px"]


def test_poses_and_paths_low_over_the_rack_are_refused(monkeypatch, tmp_path):
    """棚の上の板（外形に余裕 15 mm）の上で、爪の先が板から 30 mm 以内になる姿勢や経路は使わない。"""
    rack = (np.array([189.0, -185.0]), np.array([1.0, 0.0]))
    assert align.too_low_over_rack((189.0, -185.0, 80.0), rack)  # 板から 25 mm
    assert not align.too_low_over_rack((189.0, -185.0, 90.0), rack)
    assert not align.too_low_over_rack((189.0, -60.0, 40.0), rack)  # 棚の外（皿の上）
    assert align.too_low_over_rack((189.0 + 112.0, -185.0, 60.0), rack)  # 外形から 12 mm 外も、余裕の内
    assert not align.too_low_over_rack((189.0, -185.0, 10.0), None)  # 棚を読んでいなければ、見ない
    monkeypatch.setattr(align, "ROOT", tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "rack_20261015_0100.json").write_text(
        '{"centre": [189.0, -185.0], "angle_deg": 90.0, "filled": []}')
    centre, along = align.rack_frame()
    assert np.allclose(centre, [189.0, -185.0]) and np.allclose(along, [0.0, 1.0], atol=1e-9)
    (tmp_path / "data" / "raw" / "rack_20261015_0200.json").write_text(
        '{"centre": [189.0, -185.0], "angle_deg": 0.0, "filled": [4]}')
    try:
        align.rack_frame()
    except SystemExit as stop:
        assert "立っている" in str(stop)
    else:
        raise AssertionError("チューブが立っている棚で、止まらなかった")
