"""流している最中の位置の記録（data/raw/stream_*.csv）から、動きが途中で止まっていないかを測る。

各区間（0.06 秒）の 1/3 と 2/3 の時点で位置を読んである。その間の 0.02 秒に、
指令が 1 カウント以上進むはずなのに（区間の動く量が 3 カウント以上）、1 カウントも進まなかったら
「止まっていた」と数える。
送り方ごと、関節ごとに、止まっていた割合を出す（docs/estimates.md ㉛）。

昔のやり方（経由点ごとに目標を 1 回だけ送る、scripts/pose_to.py）の記録（stream_*waypoints*.csv）は、
区間の真ん中 70 %（加速と減速を除く）で、同じ速さ（区間の動く量 ÷ 所要時間）以上で動いているはずの
0.02 秒ごとに、進まなかった割合を数える。
速さの基準は、点を流す方式の「区間に MOVING カウント」と同じ（MOVING ÷ 0.06 秒）。

    python scripts/smoothness.py
    python scripts/smoothness.py --moving 6   エンコーダの目盛りの影響を受けにくい、厳しめの基準
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOVING = 3  # 1 区間（0.06 秒）にこれ以上動く指令の所だけを見る。0.02 秒に 1 カウント以上進むはずの所
JOINTS = (1, 2, 3, 4)


def stalls(path: Path, moving: int = MOVING) -> dict[int, tuple[int, int]]:
    """関節ごとに（止まっていた 0.02 秒の数, 見た 0.02 秒の数）。

    間隔 0.06 秒の記録は、同じ区間の 1/3 と 2/3 の時点の間を見る。
    間隔 0.02 秒の記録（名前に _dt20ms）は、区間の真ん中で 1 回だけ読んであるので、隣り合う区間の間を見る。
    どちらも 0.02 秒の窓で、速さの基準（MOVING カウント ÷ 0.06 秒）も同じ。
    """
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    goal = {(int(r["step"]), int(r["joint"])): int(r["goal"]) for r in rows}
    at = {(int(r["step"]), int(r["phase"]), int(r["joint"])): r["position"] for r in rows}
    counts: dict[int, list[int]] = {j: [0, 0] for j in JOINTS}
    found = re.search(r"_dt(\d+)ms", path.stem)
    if found:
        per_step = moving * int(found.group(1)) / 60  # 1 区間（dt）に動くはずの量の下限
        for (step, joint), target in goal.items():
            if joint not in JOINTS or (step + 1, joint) not in goal:
                continue
            if abs(goal[(step + 1, joint)] - target) < per_step:
                continue
            first, second = at.get((step, 1, joint)), at.get((step + 1, 1, joint))
            if first in (None, "", "None") or second in (None, "", "None"):
                continue
            counts[joint][1] += 1
            counts[joint][0] += int(first) == int(second)
        return {j: (c[0], c[1]) for j, c in counts.items()}
    for (step, joint), target in goal.items():
        if joint not in JOINTS or step == 0 or (step - 1, joint) not in goal:
            continue
        if abs(target - goal[(step - 1, joint)]) < moving:
            continue
        first, second = at.get((step, 1, joint)), at.get((step, 2, joint))
        if first in (None, "", "None") or second in (None, "", "None"):
            continue
        counts[joint][1] += 1
        if int(first) == int(second):
            counts[joint][0] += 1
    return {j: (c[0], c[1]) for j, c in counts.items()}


def waypoint_stalls(path: Path, moving: int = MOVING) -> dict[int, tuple[int, int]]:
    """昔のやり方の記録から、関節ごとに（止まっていた 0.02 秒の数, 見た 0.02 秒の数）。"""
    floor = moving / 0.06  # カウント/秒
    samples: dict[tuple[int, int], list[tuple[float, int]]] = defaultdict(list)
    meta: dict[tuple[int, int], tuple[int, int, float]] = {}
    for r in csv.DictReader(path.open(encoding="utf-8")):
        if r["position"] in ("", "None") or r["start"] in ("", "None"):
            continue
        key = (int(r["segment"]), int(r["joint"]))
        samples[key].append((float(r["t"]), int(r["position"])))
        meta[key] = (int(r["start"]), int(r["goal"]), float(r["duration"]))
    counts: dict[int, list[int]] = {j: [0, 0] for j in JOINTS}
    for (segment, joint), points in samples.items():
        start, goal, duration = meta[(segment, joint)]
        if joint not in JOINTS or duration <= 0 or abs(goal - start) / duration < floor:
            continue
        inside = [(t, v) for t, v in sorted(points) if 0.15 * duration <= t <= 0.85 * duration]
        for (_, a), (_, b) in zip(inside, inside[1:], strict=False):
            counts[joint][1] += 1
            counts[joint][0] += a == b
    return {j: (c[0], c[1]) for j, c in counts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moving", type=int, default=MOVING, help="見る区間の、指令の動く量の下限[カウント]")
    args = parser.parse_args()
    totals: dict[str, dict[int, list[int]]] = defaultdict(lambda: {j: [0, 0] for j in JOINTS})
    for path in sorted((ROOT / "data" / "raw").glob("stream_*.csv")):
        if "waypoints" in path.stem:
            mode, found = "waypoints", waypoint_stalls(path, args.moving)
        else:
            mode = next((m for m in ("matched", "free") if f"_{m}" in path.stem), "fixed")
            found = stalls(path, args.moving)
        print(f"{path.name:52s} " + "  ".join(f"ID{j} {s}/{n}" for j, (s, n) in found.items()))
        for j, (s, n) in found.items():
            totals[mode][j][0] += s
            totals[mode][j][1] += n
    print("\n送り方    止まっていた割合（関節ごと）")
    for mode, joints in totals.items():
        shown = [f"ID{j} {s / n:5.1%}" if n else f"ID{j}   -  " for j, (s, n) in joints.items()]
        print(f"{mode:8s}  " + "  ".join(shown))


if __name__ == "__main__":
    main()
