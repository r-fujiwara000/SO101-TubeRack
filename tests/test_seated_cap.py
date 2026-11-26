"""手で立てたチューブの蓋の読みのまとめ方を、作った数で確かめる（写真と実機は使わない）。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import seated_cap  # noqa: E402


def test_rigid_finds_the_turn_and_shift() -> None:
    before = np.array([[0.0, 0.0], [36.0, 0.0], [0.0, 32.0], [36.0, 32.0], [18.0, 64.0]])
    angle = math.radians(0.4)
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    found_turn, found_shift = seated_cap.rigid(before, before @ turn.T + [0.3, -0.2])
    assert found_turn == pytest.approx(turn, abs=1e-9)
    assert found_shift == pytest.approx([0.3, -0.2], abs=1e-9)


def test_solve_separates_the_sticker_from_each_hole() -> None:
    sticker = np.array([0.8, -0.5])  # 目印の向きの座標
    axes = {2: np.array([1.0, 0.2]), 21: np.array([-0.4, 1.5])}
    rows = []
    for hole, axis in axes.items():
        for degrees in (10.0, 190.0, 95.0):
            angle = math.radians(degrees)
            turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
            off = axis + turn @ sticker
            rows.append({"hole": hole, "marker_deg": degrees, "off_x": off[0], "off_y": off[1]})
    rows.append({"hole": 13, "marker_deg": 0.0, "off_x": 5.0, "off_y": 5.0})  # 1 枚だけの穴は使わない
    found = seated_cap.solve(rows)
    assert found["holes"] == [2, 21]
    assert found["sticker"] == pytest.approx(sticker, abs=1e-9)
    assert found["axis"][0] == pytest.approx(axes[2], abs=1e-9)
    assert found["axis"][1] == pytest.approx(axes[21], abs=1e-9)
    assert found["left"].max() < 1e-9


def test_at_height_shrinks_toward_the_camera_foot() -> None:
    row = {"eye_x": 0.0, "eye_y": 0.0, "eye_z": 600.0, "cap_top_mm": 121.0, "cap_x": 200.0, "cap_y": 0.0,
           "hole_x": 199.0, "hole_y": 0.0, "across_mm": 20.0, "down_mm": 19.0}
    lower = seated_cap.at_height(row, 111.0)  # 10 mm 低い面に置くと、カメラの真下から遠ざかり、辺は伸びる
    ratio = (600.0 - 111.0) / (600.0 - 121.0)
    assert lower["off_x"] == pytest.approx(200.0 * ratio - 199.0)
    assert lower["across_mm"] == pytest.approx(20.0 * ratio)
