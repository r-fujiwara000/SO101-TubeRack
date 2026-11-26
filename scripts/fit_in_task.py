"""作業中（全関節を同時に流す）のデータで、止まる位置のずれの式を作り、別の軌道で確かめる。

作る      : 元の軌道の止まる点（data/raw/pick_place_smooth_*.csv）
確かめる  : 別の軌道の止まる点（data/raw/pick_place_t2_smooth_*.csv）。式づくりには使わない
比べる相手: 静止時の測定（data/raw/repeatability_*.csv、1関節ずつ）で作った式

式の形はどれも同じで、係数をどのデータで決めるかだけが違う。
    止まる位置 − 指令 = k × トルク − 向き × (a + b × |トルク|) / 2
向きは、その関節が最後に動いてきた向き（上がってきたら +1）。

    python scripts/fit_in_task.py
"""

from __future__ import annotations

import csv
import math
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pick_place_run as ppr  # noqa: E402
from arm import PAN_AXIS_X  # noqa: E402
from fit_gravity_model import load  # noqa: E402
from repeatability import MEASURED_JOINTS, gravity_torque  # noqa: E402

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
TRAJECTORIES = {
    "元の軌道": {"glob": "pick_place_smooth_*.csv", "pick": (180.0, -70.0), "place": (180.0, 70.0)},
    "別の軌道": {"glob": "pick_place_t2_smooth_*.csv", "pick": (140.0, -80.0), "place": (190.0, 30.0)},
}


def samples(name: str) -> list[tuple[int, int, int, float, int]]:
    """その軌道の止まる点を集める。(関節, 指令, 着いた位置, トルク, 向き)。"""
    spec = TRAJECTORIES[name]
    ppr.PICK = (PAN_AXIS_X + spec["pick"][0], spec["pick"][1])
    ppr.PLACE = (PAN_AXIS_X + spec["place"][0], spec["place"][1])
    ppr.dense_wanted.cache_clear()
    wanted, stops = ppr.dense_wanted()

    directions = {}
    for index, _ in stops:
        direction = {}
        for i in range(1, index + 1):
            for sid in MEASURED_JOINTS:
                if wanted[i][sid] != wanted[i - 1][sid]:
                    direction[sid] = 1 if wanted[i][sid] > wanted[i - 1][sid] else -1
        directions[index] = direction

    rows = []
    for path in sorted(RAW.glob(spec["glob"])):
        for row in csv.DictReader(path.open(encoding="utf-8")):
            sid, index = int(row["joint"]), int(row["index"])
            if sid in MEASURED_JOINTS:
                rows.append((sid, int(row["commanded"]), int(row["arrived"]),
                             gravity_torque(wanted[index], sid), directions[index].get(sid, 0)))
    return rows


def static_samples() -> list[tuple[int, int, int, float, int]]:
    """静止時の測定を、同じ形の標本に直す。1姿勢1関節につき、下から・上からの2つ。"""
    rows = []
    for p in load():
        if p["compensated"]:
            continue
        for direction, sign in ((1, -1), (-1, 1)):  # 下から来ると手前（下）で止まる
            offset = p["systematic"] + sign * abs(p["hysteresis"]) / 2
            rows.append((p["joint"], 0, round(offset), p["torque"], direction))
    return rows


def fit(rows: list[tuple[int, int, int, float, int]]) -> tuple[float, float, float]:
    """最小二乗で (k, a, b) を決める。式は係数について線形。"""
    design = np.array([[t, -d / 2, -d * abs(t) / 2] for _, _, _, t, d in rows])
    target = np.array([arrived - commanded for _, commanded, arrived, _, _ in rows], dtype=float)
    (k, a, b), *_ = np.linalg.lstsq(design, target, rcond=None)
    return float(k), float(a), float(b)


def errors(rows, model) -> dict[int, list[float]]:
    """関節ごとの、着地点の予測誤差（実測 − 予測）。"""
    k, a, b = model
    found = {sid: [] for sid in MEASURED_JOINTS}
    for sid, commanded, arrived, t, d in rows:
        found[sid].append(arrived - (commanded + k * t - d * (a + b * abs(t)) / 2))
    return found


def rms(values: list[float]) -> float:
    return math.sqrt(statistics.fmean([v * v for v in values])) if values else float("nan")


def main() -> None:
    task_rows = samples("元の軌道")
    check_rows = samples("別の軌道")
    static_rows = static_samples()
    models = {
        "静止時の式": fit(static_rows),
        "作業中の式": fit(task_rows),
        "両方の式": fit(static_rows + task_rows),
    }
    print(f"作る: 静止時 {len(static_rows)} 個、元の軌道 {len(task_rows)} 個"
          f"   確かめる: 別の軌道 {len(check_rows)} 個\n")
    for name, (k, a, b) in models.items():
        print(f"  {name:<8} k {k:+6.1f}   a {a:5.1f}   b {b:5.1f}")

    print("\n別の軌道での、着地点の予測誤差の二乗平均平方根[カウント]")
    print(f"{'関節':<6}" + "".join(f"{name:>12}" for name in models))
    found = {name: errors(check_rows, model) for name, model in models.items()}
    for sid in MEASURED_JOINTS:
        print(f"ID={sid:<3}" + "".join(f"{rms(found[name][sid]):12.2f}" for name in models))
    print(f"{'全体':<5}" + "".join(
        f"{rms([e for v in found[name].values() for e in v]):12.2f}" for name in models))


if __name__ == "__main__":
    main()
