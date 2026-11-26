"""教える順番と結果の図・表（scripts/teach_report.py）を、実機なしで確かめる。"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hole_map  # noqa: E402
import teach_report  # noqa: E402

needs_model = pytest.mark.skipif(
    not (ROOT / "models" / "so101" / "so101_new_calib.xml").exists(),
    reason="公式モデルが未取得（scripts/fetch_model.sh で取得する）",
)
RACK_FILE = ROOT / "data" / "raw" / "rack_20261104_2038.json"


def test_the_order_starts_with_the_two_holes_furthest_apart_and_then_fills_the_gaps():
    points = {0: (0.0, 0.0), 1: (10.0, 0.0), 2: (50.0, 0.0), 3: (100.0, 0.0)}
    order = teach_report.teach_order(points)
    assert order[:2] == [0, 3]  # 両端
    assert order[2] == 2  # 残りのうち、選んだ穴からいちばん遠い穴
    assert teach_report.teach_order(points) == order  # いつ計算しても同じ


def test_only_rows_marked_at_release_depth_for_this_rack_and_after_the_cutoff_are_used(tmp_path):
    fields = ["measured_at", "kind", "hole", "rack", "label"]
    deep, above = "放す深さで真上", "板の上で真上"
    rows = [dict(zip(fields, values, strict=True)) for values in (
        ("2026-11-09T22:43:11", "mark", "4", "a.json", deep),
        ("2026-11-10T21:10:00", "mark", "4", "a.json", deep),
        ("2026-11-10T21:12:00", "drop", "4", "a.json", ""),
        ("2026-11-10T21:20:00", "mark", "5", "a.json", above),
        ("2026-11-10T21:30:00", "mark", "7", "b.json", deep),
    )]
    with (tmp_path / "jog_tube_20261110.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    found = hole_map.taught_rows(tmp_path, "a.json")
    assert {k: [row["measured_at"] for row in v] for k, v in found.items()} == {
        3: ["2026-11-09T22:43:11", "2026-11-10T21:10:00"]}
    found = hole_map.taught_rows(tmp_path, "a.json", since="2026-11-10T21:00:00")
    assert [row["measured_at"] for row in found[3]] == ["2026-11-10T21:10:00"]


@needs_model
def test_the_teachable_holes_of_the_2026_11_04_placement_are_the_seventeen_that_reach_and_can_return():
    from repeatability import _scene

    model, data = _scene()
    rack = json.loads(RACK_FILE.read_text(encoding="utf-8"))
    plans, refused = teach_report.usable_holes(rack, model, data)
    assert sorted(k + 1 for k in plans) == [1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 19, 20, 24, 25]
    assert set(plans) | set(refused) == set(range(25)) and not set(plans) & set(refused)


@needs_model
def test_a_taught_row_is_listed_next_to_the_first_plan_with_the_difference():
    """2026-11-09 に 4 番で教えた行：流れが表示した「計画から 前 −3.4 左 +11.2 高さ −4.6 mm、ひねり −5.3°」
    と同じ差になる。"""
    from repeatability import _scene

    model, data = _scene()
    rack = json.loads(RACK_FILE.read_text(encoding="utf-8"))
    plans, _ = teach_report.usable_holes(rack, model, data)
    row = {"measured_at": "2026-11-09T22:43:11", **{f"raw{k}": v for k, v in
                                                     zip(range(1, 7), (2570, 2666, 2325, 1574, 1053, 2104),
                                                         strict=True)}}
    rows = teach_report.table_rows([3], plans, {3: [row]}, model, data)
    diff = rows[0]["diff"]
    found = [diff["forward"], diff["left"], diff["height"], diff["roll"]]
    assert np.allclose(found, [-3.4, 11.2, -4.6, -5.3], atol=0.1)
    assert rows[0]["order"] == 1 and rows[0]["hole"] == 4 and rows[0]["count"] == 1


def test_numbers_are_drawn_at_the_hole_centres_and_unusable_holes_get_no_number():
    image = np.full((200, 300, 3), 255, np.uint8)
    pixels = np.array([[60.0, 60.0], [150.0, 60.0], [240.0, 140.0]])
    picture = teach_report.draw(image, pixels, order=[2, 0], taught={2}, refused={1})
    green, yellow = teach_report.COLOURS["taught"], teach_report.COLOURS["todo"]

    def near(hole: int) -> np.ndarray:  # 穴の中心のすぐ横（丸の中、数字の外）の色
        u, v = (pixels[hole] - pixels.min(axis=0) + 30) * 3
        return picture[round(v), round(u) - 18]

    assert tuple(near(2)) == green and tuple(near(0)) == yellow
    assert tuple(near(1)) == (255, 255, 255)  # 使えない穴には丸を描かない


def test_teaching_may_stop_after_three_holes_in_a_row_land_within_three_millimetres_of_the_guess():
    """教えた順に、いちばん新しい側から数える。当てた値のない穴（最初の計算の位置から教えた穴）や、外れた穴で
    途切れる。"""
    def row(minute, lateral=None):
        entry = {"taught": {}, "measured_at": f"2026-11-10T22:{minute:02d}:00"}
        return entry if lateral is None else {**entry, "map_lateral": lateral}

    assert teach_report.stop_run([row(1), row(2, 2.9), row(3, 1.0)]) == 2
    assert teach_report.stop_run([row(1, 1.0), row(2, 3.5), row(3, 1.0), row(4, 2.0)]) == 2
    assert teach_report.stop_run([row(1, 1.0), row(2, 2.0), row(3, 3.0)]) == 3
    assert teach_report.stop_run([row(1, 1.0), {"order": 9}]) == 1  # まだ教えていない穴は数えない
