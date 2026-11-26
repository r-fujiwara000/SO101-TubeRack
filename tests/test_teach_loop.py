"""教える穴を順に回すコマンド（scripts/teach_loop.py）の、順番と入力の読み方を、実機なしで確かめる。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import teach_loop  # noqa: E402


def test_taught_holes_are_skipped_unless_asked_to_go_round_again():
    order = [0, 24, 4, 12]
    assert teach_loop.remaining(order, {24, 12}) == [0, 4]
    assert teach_loop.remaining(order, {24, 12}, again=True) == order


def test_the_answer_before_enter_is_read_as_go_skip_quit_or_a_place_in_the_order():
    order = [0, 24, 4, 12]
    assert teach_loop.read_answer("", order) == ("go", None)
    assert teach_loop.read_answer(" s ", order) == ("skip", None)
    assert teach_loop.read_answer("Q", order) == ("quit", None)
    assert teach_loop.read_answer("2", order) == ("jump", 24)  # 順番の 2 番目の穴（25 番）
    assert teach_loop.read_answer("5", order) == ("again", None)  # 順番にない数字は聞き直す
    assert teach_loop.read_answer("x", order) == ("again", None)


def test_the_one_line_summary_shows_the_difference_or_says_nothing_was_kept():
    row = {"order": 3, "hole": 5, "count": 2, "measured_at": "2026-11-10T22:00:00",
           "diff": {"forward": -3.44, "left": 11.2, "height": -4.6, "roll": -5.3, "pitch": 0.0}}
    line = teach_loop.summary(row)
    assert "順番 3（5 番）" in line and "2 回目" in line
    assert "前 -3.4 左 +11.2 高さ -4.6 mm、ひねり -5.3°" in line
    assert "残っていない" in teach_loop.summary({"order": 1, "hole": 1, "count": 0})
