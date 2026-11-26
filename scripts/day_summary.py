"""日を変えた繰り返し（scripts/day_runs.py の記録）を、日と段階ごとにまとめる。

1 回の実行につき、つかむ点と置く点の先端のずれ（エンコーダの読みから換算）を 1 つずつ使う。
回ごとのばらつき（同じ日の中の標準偏差）と、日ごとのばらつき（日の平均どうしの差）を並べる。

    python scripts/day_summary.py
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STOPS = ("閉じる", "開く")
ORDER = ("none", "directional", "learn1", "learn2")


def stop_errors(path: Path) -> list[float]:
    """1 回分の記録から、つかむ点と置く点の先端のずれ[mm]。"""
    seen, values = set(), []
    for row in csv.DictReader(path.open(encoding="utf-8")):
        if row["label"] in STOPS and row["label"] not in seen:
            seen.add(row["label"])
            values.append(float(row["tip_error_mm"]))
    return values


def load() -> dict[str, dict[str, list[float]]]:
    """日付 → 段階 → 先端のずれの並び。"""
    table: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for log in sorted((ROOT / "data" / "raw").glob("day_runs_*.csv")):
        day = log.stem.removeprefix("day_runs_")
        for row in csv.DictReader(log.open(encoding="utf-8")):
            table[day][row["variant"]] += stop_errors(ROOT / "data" / "raw" / row["file"])
    return table


def main() -> None:
    table = load()
    print("日付       段階          回数  平均[mm]  標準偏差")
    for day, variants in table.items():
        for variant in ORDER:
            values = variants.get(variant)
            if values:
                spread = statistics.stdev(values) if len(values) > 1 else 0.0
                mean = statistics.fmean(values)
                print(f"{day}  {variant:12s} {len(values) // 2:3d}   {mean:6.2f}   {spread:6.2f}")
    if len(table) > 1:
        print("\n段階          日の平均の幅[mm]  同じ日の中の標準偏差（平均）")
        for variant in ORDER:
            means = [statistics.fmean(v[variant]) for v in table.values() if v.get(variant)]
            spreads = [statistics.stdev(v[variant]) for v in table.values() if len(v.get(variant, [])) > 1]
            if len(means) > 1:
                within = statistics.fmean(spreads)
                print(f"{variant:12s}  {max(means) - min(means):8.2f}            {within:6.2f}")


if __name__ == "__main__":
    main()
