"""止まる位置のずれの式を、式を作るのに使っていないデータで比べる。

式は静止時の繰り返し測定（姿勢 A〜E、data/raw/repeatability_*.csv）だけで作る。
比べる相手は、つかむ動作を流したときに止まる点で読んだ位置（data/raw/pick_place_smooth_*.csv）。
こちらは式づくりに一度も使っていないので、式の良し悪しを公平に見られる。

比べる式
  共通の式     : ずれ = k × トルク − 向き × (a + b × |トルク|) / 2      （全関節で k, a, b は1組）
  関節ごとの式 : ずれ = c_j + k_j × トルク − 向き × (a_j + b_j × |トルク|) / 2

    python scripts/compare_models.py
"""

from __future__ import annotations

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_gravity_model import fit_through_origin, fit_with_intercept, load  # noqa: E402
from pick_place_run import dense_wanted  # noqa: E402
from repeatability import MEASURED_JOINTS, gravity_torque  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def fit_line(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """切片つきの直線。(切片, 傾き)。x がほぼ一定なら傾き 0 とし、平均だけを返す。"""
    if max(xs) - min(xs) < 1e-3:
        return statistics.fmean(ys), 0.0
    intercept, slope, _, _ = fit_with_intercept(xs, ys)
    return intercept, slope


def build_models(static: list[dict]) -> dict[str, dict]:
    """静止時のデータだけから、2つの式を作る。"""
    xs = [p["torque"] for p in static]
    k, _, _ = fit_through_origin(xs, [p["systematic"] for p in static])
    a, b, _, _ = fit_with_intercept([abs(x) for x in xs], [abs(p["hysteresis"]) for p in static])
    common = {sid: {"c": 0.0, "k": k, "a": a, "b": b} for sid in MEASURED_JOINTS}

    per_joint = {}
    for sid in MEASURED_JOINTS:
        rows = [p for p in static if p["joint"] == sid]
        c_j, k_j = fit_line([p["torque"] for p in rows], [p["systematic"] for p in rows])
        a_j, b_j = fit_line([abs(p["torque"]) for p in rows], [abs(p["hysteresis"]) for p in rows])
        per_joint[sid] = {"c": c_j, "k": k_j, "a": a_j, "b": b_j}

    # トルクの正負で係数を分ける。前側（負）では系統ずれが小さめに出た（2026-09-28）
    signed = {}
    for name, keep in (("k", lambda t: t > 0.01), ("k_neg", lambda t: t < -0.01)):
        rows = [p for p in static if keep(p["torque"])]
        signed[name], _, _ = fit_through_origin([p["torque"] for p in rows], [p["systematic"] for p in rows])
    by_sign = {sid: {"c": 0.0, "a": a, "b": b, **signed} for sid in MEASURED_JOINTS}
    return {"共通の式": common, "関節ごとの式": per_joint, "正負で分けた式": by_sign}


def stop_directions() -> dict[int, dict[int, int]]:
    """止まる点ごとに、各関節が最後に動いてきた向き（上がってきたら +1）。"""
    wanted, stops = dense_wanted()
    result = {}
    for index, _ in stops:
        direction = {}
        for i in range(1, index + 1):
            for sid in MEASURED_JOINTS:
                if wanted[i][sid] != wanted[i - 1][sid]:
                    direction[sid] = 1 if wanted[i][sid] > wanted[i - 1][sid] else -1
        result[index] = direction
    return result


def main() -> None:
    static = [p for p in load() if not p["compensated"]]
    models = build_models(static)
    wanted, _ = dense_wanted()
    directions = stop_directions()

    # 止まる点で読んだ位置を集める: (指令, 着いた位置, トルク, 向き)
    samples = defaultdict(list)
    for path in sorted((ROOT / "data" / "raw").glob("pick_place_smooth_*.csv")):
        for row in csv.DictReader(path.open(encoding="utf-8")):
            sid, index = int(row["joint"]), int(row["index"])
            if sid not in MEASURED_JOINTS:
                continue
            torque = gravity_torque(wanted[index], sid)
            samples[sid].append((int(row["commanded"]), int(row["arrived"]), torque,
                                 directions[index].get(sid, 0)))
    total = sum(len(v) for v in samples.values())
    print(f"式づくりに使ったデータ: 静止時 {len(static)} 点（姿勢 A〜E）")
    print(f"確かめるデータ: つかむ動作の止まる点 {total} 個（関節ごと）\n")

    print("着地点の予測誤差の二乗平均平方根[カウント]")
    print(f"{'関節':<6}" + "".join(f"{name:>14}" for name in models))
    overall = {name: [] for name in models}
    for sid in MEASURED_JOINTS:
        cells = []
        for name, model in models.items():
            m = model[sid]
            errors = []
            for commanded, arrived, torque, direction in samples[sid]:
                k = m["k_neg"] if torque < 0 and "k_neg" in m else m["k"]
                predicted = (commanded + m["c"] + k * torque
                             - direction * (m["a"] + m["b"] * abs(torque)) / 2)
                errors.append(arrived - predicted)
            overall[name] += errors
            cells.append(f"{math.sqrt(statistics.fmean([e * e for e in errors])):14.2f}")
        print(f"ID={sid:<3}" + "".join(cells))
    print(f"{'全体':<5}" + "".join(f"{math.sqrt(statistics.fmean([e * e for e in v])):14.2f}"
                                   for v in overall.values()))

    print("\n関節ごとの式の係数（静止時のデータから）")
    for sid, m in models["関節ごとの式"].items():
        print(f"  ID={sid}  c {m['c']:+5.1f}  k {m['k']:+6.1f}  a {m['a']:5.1f}  b {m['b']:5.1f}")


if __name__ == "__main__":
    main()
