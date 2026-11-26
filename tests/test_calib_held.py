"""差し込む姿勢で測る動き（scripts/calib_held.py）の、並べ方と記録の読み方を確かめる（実機は使わない）。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import calib_held  # noqa: E402


def pose(height: float, bearing: int, radius: float = 300.0) -> dict:
    return {"height": height, "bearing": bearing, "radius": radius}


def test_poses_go_back_and_forth_within_each_height():
    poses = [pose(h, b) for h in (195.0, 165.0) for b in (-20, 0, 20)]
    order = [(p["height"], p["bearing"]) for p in calib_held.serpentine(poses)]
    assert order == [(165.0, -20), (165.0, 0), (165.0, 20), (195.0, 20), (195.0, 0), (195.0, -20)]


def test_thinning_keeps_the_order_and_both_ends():
    poses = [pose(165.0, b) for b in range(0, 50)]
    kept = calib_held.thin(poses, 10)
    assert len(kept) == 10 and kept[0] is poses[0] and kept[-1] is poses[-1]
    assert [p["bearing"] for p in kept] == sorted(p["bearing"] for p in kept)
    assert calib_held.thin(poses[:5], 10) == poses[:5]


def test_the_command_of_one_step_is_read_from_the_plan_table():
    output = ("手順                IK残差     高さ   生値\n"
              "見せる1             0.982  159.5   1:2209 2:2023 3:2757 4:1770 5:1113 6:2020\n"
              "見せる10            0.500  165.0   1:2500 2:2400 3:2300 4:2200 5:1100 6:2020\n")
    assert calib_held.commands_in(output, "見せる1") == {1: 2209, 2: 2023, 3: 2757, 4: 1770, 5: 1113, 6: 2020}
    assert calib_held.commands_in(output, "見せる10")[1] == 2500
    assert calib_held.commands_in(output, "見せる2") == {}


def test_every_fourth_stop_is_kept_back_to_check_the_fit():
    """4 か所に 1 か所を確かめ用にし、当てはめには使わない。0 なら全部を当てはめに使う。"""
    poses = [pose(165.0, b) for b in range(0, 80, 10)]
    marked = calib_held.mark_uses(poses, 4)
    assert [p["use"] for p in marked] == ["fit", "fit", "fit", "check"] * 2
    assert {p["use"] for p in calib_held.mark_uses(poses, 0)} == {"fit"}


def test_the_first_stop_is_visited_again_in_the_middle_and_at_the_end():
    """同じ所の写りの変わりで、爪の中の滑りと、同じ所での純粋なぶれを見る。"""
    poses = calib_held.mark_uses([pose(165.0, b) for b in range(0, 60, 10)], 4)
    route = calib_held.with_revisits(poses)
    assert len(route) == len(poses) + 2 and route[3]["use"] == "revisit" and route[-1]["use"] == "revisit"
    assert route[3]["bearing"] == poses[0]["bearing"] == route[-1]["bearing"]
