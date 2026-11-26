"""触らずに撮った写真の揺れのまとめ（scripts/rack_repeat_summary.py）を、作った数で確かめる。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rack_repeat_summary  # noqa: E402


def rows_for(moves: list[float]) -> list[dict]:
    """写真ごとに、3 番の穴だけが前へ moves[k] mm ずれた記録。ほかの穴は動かない。"""
    rows = []
    for shot, move in enumerate(moves, start=1):
        for hole in range(1, 26):
            base = np.array([10.0 * hole, -5.0 * hole])
            seen = base + (np.array([move, 0.0]) if hole == 3 else 0.0)
            rows.append({"shot": shot, "hole": hole, "lattice_forward": seen[0], "lattice_left": seen[1]})
    return rows


def test_only_the_hole_that_moved_has_spread_and_the_largest_pair_move_is_its_full_range():
    points = rack_repeat_summary.positions(rows_for([0.0, 0.1, 0.2]), "lattice_forward", "lattice_left")
    got = rack_repeat_summary.spread(points)
    assert got["sd_max"] == pytest.approx(0.1)  # 0, 0.1, 0.2 の標準偏差
    assert got["sd_median"] == pytest.approx(0.0)
    assert got["farthest"] == pytest.approx(0.1)  # 平均 0.1 から
    assert rack_repeat_summary.pair_moves(points) == pytest.approx([0.1, 0.2, 0.1])


def test_a_hole_missing_in_one_photo_does_not_hide_the_others():
    rows = [row for row in rows_for([0.0, 0.1, 0.2]) if not (row["shot"] == 2 and row["hole"] == 7)]
    points = rack_repeat_summary.positions(rows, "lattice_forward", "lattice_left")
    assert np.isnan(points[1, 6]).all()
    assert rack_repeat_summary.spread(points)["sd_max"] == pytest.approx(0.1)
