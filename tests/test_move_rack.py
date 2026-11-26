"""棚を置き直す手順（scripts/move_rack.py）の、戻り道の検査と、動いた量を、実機なしで確かめる。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "so101" / "so101_new_calib.xml").exists(),
    reason="公式モデルが未取得（scripts/fetch_model.sh で取得する）",
)
RACK = {**json.loads((ROOT / "data" / "raw" / "rack_20261104_2038.json").read_text(encoding="utf-8")),
        "filled": []}


def _route():
    import leave_rack
    import upright_look
    from repeatability import _scene

    model, data = _scene()
    return upright_look.route(leave_rack.standby_raw(model, data))


def test_the_way_back_passes_with_the_rack_where_it_was_read_and_stops_when_the_rack_sits_at_the_standby():
    """棚が 2026-11-04 の場所なら、真上から待機へ戻る道は通る。棚を待機の場所の上へ動かしたことにすると、
    戻る前に止まる（棚の記録を保存しない）。"""
    import move_rack
    import pick_tube as pt

    assert move_rack.return_problems(_route(), pt.rack_obstacles(RACK)) == []
    shifted = {**RACK, "centre": list(pt.STANDBY)}
    problems = move_rack.return_problems(_route(), pt.rack_obstacles(shifted))
    assert problems and "棚の板" in problems[0]


def test_how_far_the_rack_moved_is_read_from_the_hole_centres_on_the_desk():
    import move_rack

    new = {**RACK, "holes_desk": [[x + 30.0, y - 40.0] for x, y in RACK["holes_desk"]],
           "angle_deg": RACK["angle_deg"] + 15.0}
    distance, turn = move_rack.moved(RACK, new)
    assert distance == pytest.approx(50.0) and turn == pytest.approx(15.0)
