"""穴の円と中心を写真に描く仕組み（scripts/show_holes.py）の座標の直し方を、実機なしで確かめる。"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import show_holes  # noqa: E402


def test_a_pixel_lands_in_the_middle_of_its_square_after_zooming():
    """最近傍で 3 倍に広げた絵で、元の 1 画素の四角の真ん中に、その画素の座標が来る。"""
    image = np.zeros((20, 30), np.uint8)
    image[7, 12] = 255  # 行 7、列 12 → 座標 (12, 7)
    origin = (5, 2)
    big = cv2.resize(image[origin[1]:, origin[0]:], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    rows, cols = np.nonzero(big)
    assert (cols.mean(), rows.mean()) == show_holes.to_zoom((12.0, 7.0), origin, 3)


def test_the_circles_are_drawn_where_they_were_found_with_the_numbers_the_reading_gave():
    """見つけた円の中心に赤い十字、まわりに緑の円、そばに棚の読みが振った番号（黄色）が描かれる。"""
    found = {"seen_px": [[100.0, 60.0], [160.0, 60.0]], "seen_r_px": [20.0, 20.0], "seen_hole": [2, 3]}
    out = show_holes.draw(np.zeros((120, 220, 3), np.uint8), found)
    assert out[60, 100, 2] > 200 and out[60, 100, 1] < 50  # 中心は赤
    assert out[60, 120, 1] > 100 and out[40, 100, 1] > 100  # 半径 20 の所は緑
    label = out[30:50, 110:130]  # 1 つ目の円の右上（番号 2）
    assert ((label[..., 1] > 200) & (label[..., 2] > 200) & (label[..., 0] < 50)).any()
