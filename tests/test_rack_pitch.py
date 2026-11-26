"""棚の穴の間隔の当てはめを、作り物の千鳥の並びで確かめる（写真もカメラも使わない）。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rack_pitch  # noqa: E402


def staggered(pitch: float, column: float, angle_deg: float, centre=(150.0, -190.0)) -> np.ndarray:
    """pick_tube.rack_layout と同じ並べ方で、間隔だけ変えた 25 穴。"""
    along = np.array([math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))])
    across = np.array([-along[1], along[0]])
    holes = []
    for i in range(5):
        shift = (0.25 if i % 2 == 0 else -0.25) * pitch
        for j in range(5):
            holes.append(np.array(centre) + across * (i - 2) * column + along * ((j - 2) * pitch + shift))
    return np.array(holes)


def test_the_one_left_out_residual_and_the_reach_agree_with_refitting():
    """1 つ抜きの残差は、その穴を抜いて当てはめ直した並びの予測と、見えた中心との差に等しい。届く割合は、
    その穴だけを 1 mm 動かしたときに、25 穴の並びのどれかが動く量の最大に等しい（式で 1 回で出しても
    同じ）。"""
    holes = staggered(35.97, 31.94, 177.8, centre=(174.0, -193.0))
    index = [k for k in range(25) if k not in (0, 13, 24)]
    points = holes[index] + np.random.default_rng(2).normal(0.0, 0.2, (len(index), 2))
    loo, reach = rack_pitch.leave_one_out(points, index)
    base, _ = rack_pitch.lattice_fit(points, index)
    for n, k in enumerate(index):
        rest = [m for m in range(len(index)) if m != n]
        placed, _ = rack_pitch.lattice_fit(points[rest], [index[m] for m in rest])
        assert abs(np.linalg.norm(points[n] - placed[k]) - loo[n]) < 1e-9
        nudged = points.copy()
        nudged[n, 0] += 1.0
        moved, _ = rack_pitch.lattice_fit(nudged, index)
        assert abs(np.abs(moved - base).max() - reach[n]) < 1e-9


def test_all_25_holes_are_placed_from_part_of_them_without_assuming_the_spacing():
    holes = staggered(35.84, 32.05, 177.8, centre=(174.0, -193.0))
    index = [k for k in range(25) if k not in (0, 4, 10, 21, 24)]
    noise = np.random.default_rng(1).normal(0.0, 0.4, (len(index), 2))
    placed, residual = rack_pitch.lattice_fit(holes[index] + noise, index)
    assert placed.shape == (25, 2) and np.abs(placed - holes).max() < 0.6  # 見えていない穴も
    assert residual.max() < 1.5 and len(residual) == 20


def test_spacings_are_recovered_from_part_of_the_holes():
    holes = staggered(36.25, 31.5, 12.0)
    index = [k for k in range(25) if k not in (3, 7, 12, 18, 24)]  # 腕や影で見えない穴がある
    noise = np.random.default_rng(0).normal(0.0, 0.3, (len(index), 2))
    result = rack_pitch.lattice_spacing(holes[index] + noise, index)
    assert abs(result["pitch_mm"] - 36.25) < 0.1 and abs(result["column_mm"] - 31.5) < 0.1
    assert abs(result["angle_deg"] - 90.0) < 0.5 and result["rms_mm"] < 0.5 and result["holes"] == 20
