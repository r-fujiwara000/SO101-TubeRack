"""教えた穴から、教えていない穴の正解を当てる計算（scripts/hole_map.py）を、実機なしで確かめる。"""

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

needs_model = pytest.mark.skipif(
    not (ROOT / "models" / "so101" / "so101_new_calib.xml").exists(),
    reason="公式モデルが未取得（scripts/fetch_model.sh で取得する）",
)
RACK_FILE = ROOT / "data" / "raw" / "rack_20261104_2038.json"
PLAN = {"forward": 200.0, "left": -200.0, "height": 130.0, "roll": -87.0, "pitch": 90.0}


def _item(xy, shift):
    """机の座標 xy の穴。最初の計算は PLAN、教えた正解は PLAN に shift（POSE の順）を足したもの。"""
    taught = {key: PLAN[key] + delta for key, delta in zip(hole_map.POSE, shift, strict=True)}
    return {"xy": xy, "plan": dict(PLAN), "taught": taught}


def test_a_difference_that_changes_evenly_across_the_desk_is_recovered_at_an_untaught_hole():
    """「正解 − 最初の計算」が机の座標の 1 次式なら、教えていない穴でも、その式どおりに当たる。ひねりと傾きは
    差の平均。"""
    def shift(x, y):
        return (2.0 + 0.05 * x, 18.0 - 0.02 * y, -12.0 + 0.03 * x + 0.01 * y)

    spots = [(0.0, 0.0), (100.0, 0.0), (0.0, 120.0), (90.0, 110.0)]
    rolls = (-4.0, -6.0, -5.0, -5.0)
    train = [_item(xy, (*shift(*xy), roll, 0.0)) for xy, roll in zip(spots, rolls, strict=True)]
    guess = hole_map.predict((50.0, 60.0), PLAN, train)
    want = shift(50.0, 60.0)
    assert guess["method"] == "plane" and guess["points"] == 4
    assert np.allclose([guess[key] - PLAN[key] for key in ("forward", "left", "height")], want)
    assert guess["roll"] == pytest.approx(PLAN["roll"] - 5.0)
    assert guess["pitch"] == pytest.approx(PLAN["pitch"])


@pytest.mark.parametrize("spots", [
    [(0.0, 0.0), (100.0, 0.0)],  # 2 穴だけ
    [(0.0, 0.0), (50.0, 1.0), (100.0, 0.0), (150.0, -1.0)],  # ほぼ一直線
])
def test_too_few_holes_or_holes_in_a_line_only_add_the_mean_difference(spots):
    """平面を決められない並びでは、式を外へ伸ばさず、差の平均を足すだけにする。"""
    train = [_item(xy, (2.0 + k, 18.0, -12.0, -5.0, 0.0)) for k, xy in enumerate(spots)]
    guess = hole_map.predict((50.0, 200.0), PLAN, train)
    assert guess["method"] == "offset"
    mean = 2.0 + (len(spots) - 1) / 2
    assert guess["forward"] == pytest.approx(PLAN["forward"] + mean)
    assert guess["left"] == pytest.approx(PLAN["left"] + 18.0)


def test_nothing_is_guessed_without_a_taught_hole():
    with pytest.raises(ValueError):
        hole_map.predict((0.0, 0.0), PLAN, [])


def test_the_guess_is_kept_before_moving_and_read_back_by_hole(tmp_path):
    record = {"rack": "rack_a.json", "hole": 15, "points": "1 25 5", "method": "plane", "clear_mm": 25.0,
              **{f"plan_{key}": PLAN[key] for key in hole_map.POSE},
              **{f"map_{key}": PLAN[key] + 1.0 for key in hole_map.POSE},
              **{f"plan_raw{sid}": 2000 + sid for sid in range(1, 6)},
              **{f"map_raw{sid}": 2010 + sid for sid in range(1, 6)}}
    path = hole_map.log_prediction(record, run="220000", folder=tmp_path)
    hole_map.log_prediction({**record, "hole": 9}, run="220500", folder=tmp_path)
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(hole_map.FIELDS)
    found = hole_map.predictions(tmp_path, "rack_a.json")
    assert sorted(found) == [8, 14] and found[14][0]["map_raw3"] == "2013" and found[14][0]["run"] == "220000"
    assert hole_map.predictions(tmp_path, "rack_b.json") == {}  # 別の置き方の棚の行は読まない


@needs_model
def test_the_release_point_is_replaced_by_the_guess_from_the_other_holes_and_stops_above_it(tmp_path):
    """4 つの穴を「最初の計算から 前 +2、左 +20、高さ −12 mm、ひねり −5°」の所で教えたことにすると、5 つ目の
    穴の計画は、同じだけずれた所（の 25 mm 上）になる。その穴自身の記録は、でたらめでも使われない。"""
    import jog
    import pick_tube as pt
    from repeatability import _scene

    model, data = _scene()
    rack = {**json.loads(RACK_FILE.read_text(encoding="utf-8")), "path": str(RACK_FILE)}
    shift, target = pt.RACK_SHIFT_MM, 14  # 15 番
    offset = {"forward": 2.0, "left": 20.0, "height": -12.0, "roll": -5.0, "pitch": 0.0}

    def row(hole, moved, when):
        plan = pt.rack_plan(tuple(rack["holes"][hole]), pt.RACK_STAND_ROLL_DEG, shift, model, data,
                            pt.RACK_RELEASE_DEPTH_MM)
        raw, error = hole_map.joints({key: plan[key] + moved[key] for key in hole_map.POSE}, model, data)
        assert error < 0.5
        return {"measured_at": when, "kind": "mark", "label": hole_map.TAUGHT_LABEL, "hole": str(hole + 1),
                "rack": RACK_FILE.name, "roll": "-92.0", "raw6": "2119",
                **{f"raw{sid}": str(value) for sid, value in raw.items()}}

    rows = [row(hole, offset, f"2026-12-01T10:0{k}:00") for k, hole in enumerate((0, 24, 4, 12))]
    wild = {"forward": 30.0, "left": -30.0, "height": 10.0, "roll": 8.0, "pitch": 0.0}
    rows.append(row(target, wild, "2026-12-01T10:09:00"))
    with (tmp_path / "jog_tube_20261201.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=jog.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / RACK_FILE.name).write_text(RACK_FILE.read_text(encoding="utf-8"), encoding="utf-8")

    place = pt.rack_hole({**rack, "filled": []}, pt.RACK_STAND_ROLL_DEG, shift, model, data, only=target,
                         depth=pt.RACK_RELEASE_DEPTH_MM)
    mapped, record = hole_map.mapped_place(place, rack, shift, model, data, clear=hole_map.CLEAR_MM,
                                           folder=tmp_path)
    moved = [mapped[key] - place[key] for key in ("forward", "left", "height", "roll")]
    assert np.allclose(moved, [2.0, 20.0, -12.0 + hole_map.CLEAR_MM, -5.0], atol=0.6)  # 関節の刻みの分
    assert mapped["mapped"] == 4 and record["points"] == "1 5 13 25" and record["hole"] == 15
    assert mapped["index"] == target and "taught" not in mapped
    # 残す行：最初の計算と、当てた値（止まる高さではなく、当てた正解の高さ）の、位置と関節の読み
    assert record["map_height"] == pytest.approx(place["height"] - 12.0, abs=0.3)
    assert record["plan_raw2"] != record["map_raw2"]

    # 棚を読み直して、棚の記録の名前が変わっても（ここでは同じ場所のまま）、前の置き方で教えた点から当てる。
    # 新しい置き方では、同じ番号の穴の記録も「ほかの点」になる（机の上の、その場所の正解）
    later = "rack_20261201_0900.json"
    (tmp_path / later).write_text(RACK_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    moved_rack = {**rack, "path": str(tmp_path / later)}
    other = pt.rack_hole({**moved_rack, "filled": []}, pt.RACK_STAND_ROLL_DEG, shift, model, data, only=8,
                         depth=pt.RACK_RELEASE_DEPTH_MM)  # 9 番
    mapped, record = hole_map.mapped_place(other, moved_rack, shift, model, data, folder=tmp_path)
    assert mapped["mapped"] == 5 and record["rack"] == later
    assert record["points"].split()[0] == "20261104_2038/1" and "20261104_2038/15" in record["points"]
