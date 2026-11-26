"""放した結果を残す仕組み（scripts/record_outcome.py）を、実機なしで確かめる。"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import record_outcome  # noqa: E402

DAY = "20261028"
TRIAL = ("measured_at", "run", "rack", "hole", "target_forward", "arrived_1")


def write_trials(folder: Path, runs: list[str]) -> None:
    with (folder / f"rack_trial_{DAY}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRIAL)
        writer.writeheader()
        for k, run in enumerate(runs):
            writer.writerow({"measured_at": f"2026-10-28T21:0{k}:00", "run": run,
                             "rack": "rack_20261027_2323.json", "hole": 12 + k, "target_forward": 197.5,
                             "arrived_1": 2574})


def test_the_seen_result_is_added_to_the_runs_record_as_one_row_without_a_judgement(tmp_path):
    """その回の記録（穴、狙い、関節）に、見た結果を足した 1 行になる。成功かどうかは書かない。"""
    write_trials(tmp_path, ["215141", "220012"])
    trial, fields = record_outcome.find_trial("220012", DAY, tmp_path)
    row = record_outcome.make_row(trial, "tilted", tilt=8.0, how="横から目で", note="右手前に傾いた")
    path = record_outcome.save(row, fields, DAY, tmp_path)
    saved = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(saved) == 1 and saved[0]["hole"] == "13" and saved[0]["arrived_1"] == "2574"
    assert saved[0]["result"] == "tilted" and saved[0]["tilt_deg"] == "8.0" and saved[0]["offset_mm"] == ""
    assert "success" not in saved[0]


def test_a_result_that_could_not_be_counted_later_is_refused(tmp_path):
    write_trials(tmp_path, ["215141"])
    trial, _ = record_outcome.find_trial("215141", DAY, tmp_path)
    with pytest.raises(SystemExit):
        record_outcome.make_row(trial, "partial")  # 基準の 4 つにない
    with pytest.raises(SystemExit):
        record_outcome.find_trial("2151", DAY, tmp_path)  # 時分秒の 6 桁でない


def test_a_run_that_was_not_released_or_is_unknown_gets_no_result(tmp_path):
    """放した回の記録がない日や、記録にない回には、結果を付けない。"""
    with pytest.raises(SystemExit, match="ありません"):
        record_outcome.find_trial("215141", DAY, tmp_path)
    write_trials(tmp_path, ["215141"])
    with pytest.raises(SystemExit, match="0 行"):
        record_outcome.find_trial("230000", DAY, tmp_path)


def test_the_same_run_is_not_counted_twice(tmp_path):
    write_trials(tmp_path, ["215141"])
    trial, fields = record_outcome.find_trial("215141", DAY, tmp_path)
    record_outcome.save(record_outcome.make_row(trial, "seated"), fields, DAY, tmp_path)
    with pytest.raises(SystemExit, match="もう"):
        record_outcome.save(record_outcome.make_row(trial, "fell"), fields, DAY, tmp_path)


def test_a_tilt_or_offset_needs_to_say_how_it_was_known(tmp_path):
    write_trials(tmp_path, ["231647"])
    trial, _ = record_outcome.find_trial("231647", DAY, tmp_path)
    with pytest.raises(SystemExit):
        record_outcome.make_row(trial, "tilted", tilt=8.0)
    assert record_outcome.make_row(trial, "tilted", tilt=8.0, how="横から目で")["tilt_deg"] == 8.0
