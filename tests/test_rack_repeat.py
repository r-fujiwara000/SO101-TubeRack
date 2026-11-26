"""続けて撮った写真から穴の中心を残す仕組み（scripts/rack_repeat.py）の行の作り方を、実機なしで確かめる。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rack_repeat  # noqa: E402


def test_each_found_hole_becomes_one_row_with_its_own_lattice_position():
    """見つけた穴ごとに 1 行。並びの位置は、その穴の番号（1〜25）の位置を取る。"""
    holes = [[float(k), -float(k)] for k in range(25)]
    placed = {"seen_hole": [3, 25], "seen_px": [[10.0, 20.0], [30.0, 40.0]], "seen_r_px": [25.1, 25.2],
              "rim_points": [60, 50], "rim_rms_px": [0.2, 0.3], "seen_desk": [[1.0, 2.0], [3.0, 4.0]],
              "seen_arm": [[150.0, -180.0], [160.0, -170.0]], "holes": holes, "centre": [155.0, -175.0],
              "angle_deg": 1.5, "pitch_mm": 35.97, "column_mm": 32.0, "rms_mm": 0.11}
    rows = rack_repeat.rows_from(placed, 4, "2026-10-26T21:30:00", "213000_repeat04.png")
    assert [row["hole"] for row in rows] == [3, 25]
    assert (rows[0]["lattice_forward"], rows[0]["lattice_left"]) == (2.0, -2.0)
    assert (rows[1]["lattice_forward"], rows[1]["lattice_left"]) == (24.0, -24.0)
    assert rows[1]["px_x"] == 30.0 and rows[1]["arm_left"] == -170.0 and rows[0]["shot"] == 4
    assert set(rows[0]) == set(rack_repeat.FIELDS)
