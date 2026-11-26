"""ボタンで撮る画面で、写真を残すか残さないかの判断を、描いた格子で確かめる（カメラは使わない）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import camera_view  # noqa: E402


def board_image(square: int = 40, margin: int = 60) -> np.ndarray:
    """刷った格子と同じ 13 × 9 マス（内側の交点 12 × 8）を、白い縁つきで描いた画像。"""
    cols, rows = 13, 9
    image = np.full((rows * square + 2 * margin, cols * square + 2 * margin, 3), 255, np.uint8)
    for row in range(rows):
        for col in range(cols):
            if (row + col) % 2 == 0:
                y, x = margin + row * square, margin + col * square
                image[y:y + square, x:x + square] = 0
    return image


def test_a_photo_is_kept_only_when_the_whole_board_is_in_it(tmp_path):
    folder = tmp_path / "lens"
    saver = camera_view.Saver(folder, locked=lambda: True, relock=lambda: None)
    whole = board_image()
    assert saver.take(whole)["kept"] and saver.count == 1
    cut = whole[:-120]  # 下のマスが画面の下の端からはみ出した写真（2026-10-19 の 20 枚と同じ形）
    result = saver.take(cut)
    assert not result["kept"] and saver.count == 1
    assert sorted(path.name for path in folder.iterdir()) == ["board_01.png"]
    again = camera_view.Saver(folder, locked=lambda: True, relock=lambda: None)
    assert again.count == 1  # 続きから撮ると、番号が続く


def test_nothing_is_kept_while_the_camera_lock_is_off(tmp_path):
    relocked = []
    saver = camera_view.Saver(tmp_path, locked=lambda: False, relock=lambda: relocked.append(True))
    result = saver.take(board_image())
    assert not result["kept"] and relocked == [True] and saver.count == 0
