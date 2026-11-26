"""流している最中の位置の記録から、動きの質を測る（docs/estimates.md ㊲・㊳）。

試験の記録（data/raw/gain_sweep_<日付>_v2.csv）の各回について、次を出す。
- 旋回の行き過ぎ：回り終わった所（指令が止まった点）で、回ってきた向きに目標をどれだけ越えたか[カウント]の最大
- 収まるまで：指令が止まってから、旋回が目標の ±1 カウントに入ったまま出なくなるまで[秒]の最大
- 旋回の遅れ：回している最中の、指令との差の最大[カウント]
- 肩の止まり：毎秒 100 カウント以上で動いているはずの 0.02 秒のうち、進まなかった割合（scripts/smoothness.py）
- 速さのむら：同じ 0.02 秒の窓の進みの、標準偏差 ÷ 平均（肩・肘・手首・旋回をまとめる。小さいほど滑らか）
- 所要時間：流し始めてから最後の記録まで[秒]

    python scripts/motion_quality.py
"""

from __future__ import annotations

import csv
import statistics
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pick_place_run as runner  # noqa: E402
from smoothness import stalls  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAN = 1
FAST = 100  # カウント/秒。これ以上で動いているはずの窓だけを見る


def quality(trace: Path, profile: str, split: int) -> dict[str, float]:
    rows = [r for r in csv.DictReader(trace.open(encoding="utf-8")) if r["position"] not in ("", "None")]
    dt = runner.DT / split
    by_joint: dict[int, list[tuple[float, int, int, int]]] = defaultdict(list)  # (t, step, goal, position)
    for r in rows:
        by_joint[int(r["joint"])].append((float(r["t"]), int(r["step"]), int(r["goal"]), int(r["position"])))
    for samples in by_joint.values():
        samples.sort()
    pan = by_joint[PAN]
    goal_at = {step: goal for _, step, goal, _ in pan}
    steps = sorted(goal_at)

    # 旋回が回り終わった所（指令が 50 カウント以上動いた後、止まった点）ごとに、行き過ぎと収まるまでを測る
    overshoot, settle, moved_since, last_goal = 0, 0.0, 0, goal_at[steps[0]]
    for k, step in enumerate(steps[1:-1], 1):
        moved_since += abs(goal_at[step] - goal_at[steps[k - 1]])
        if goal_at[step] == goal_at[steps[k - 1]] or goal_at[steps[k + 1]] != goal_at[step]:
            continue
        if moved_since < 50:
            moved_since = 0
            continue
        target, sign = goal_at[step], (1 if goal_at[step] > last_goal else -1)
        stop_t = next(t for t, st, _, _ in pan if st == step)
        until = next((st for st in steps[k + 1:] if goal_at[st] != target), steps[-1])
        after = [(t, p) for t, st, _, p in pan if step < st <= until and t - stop_t <= 1.0]
        if after:
            overshoot = max(overshoot, max(0, max(sign * (p - target) for _, p in after)))
            # 収まるまでは、最後に落ち着いた位置から ±1 カウントに入ったまま出なくなるまで。
            # 目標の手前で止まること（摩擦）と、揺れ戻すこと（止まり方）を分けるため
            rest = after[-1][1]
            last_out = max((t for t, p in after if abs(p - rest) > 1), default=stop_t)
            settle = max(settle, last_out - stop_t)
        last_goal, moved_since = target, 0

    moving = [abs(g - p) for _, step, g, p in pan if goal_at.get(step - 1) not in (None, g)]
    ripple_values = []
    for joint in (1, 2, 3, 4):
        samples = by_joint[joint]
        goals = {step: goal for _, step, goal, _ in samples}
        for (t0, _, _, p0), (t1, s1, _, p1) in zip(samples, samples[1:], strict=False):
            span = t1 - t0
            if not 0.015 <= span <= 0.025 or (s1 - 1) not in goals or s1 not in goals:
                continue
            commanded = abs(goals[s1] - goals.get(s1 - 1, goals[s1])) / dt
            if commanded >= FAST:
                ripple_values.append(abs(p1 - p0) / (commanded * span))
    shoulder = stalls(trace, 6)[2]
    return {"overshoot": overshoot, "settle": round(settle, 3), "lag": max(moving, default=0),
            "shoulder_stall": shoulder[0] / shoulder[1] if shoulder[1] else float("nan"),
            "ripple": (statistics.pstdev(ripple_values) / statistics.fmean(ripple_values)
                       if ripple_values else 0.0),
            "duration": max(t for t, *_ in pan)}


def main() -> None:
    log = ROOT / "data" / "raw" / f"gain_sweep_{date.today():%Y%m%d}_v2.csv"
    table = defaultdict(list)
    for r in csv.DictReader(log.open(encoding="utf-8")):
        q = quality(ROOT / "data" / "raw" / r["trace"], r["profile"], int(r["split"]))
        rows = list(csv.DictReader((ROOT / "data" / "raw" / r["file"]).open(encoding="utf-8")))
        q["stop_error"] = statistics.fmean(float(x["tip_error_mm"]) for x in rows
                                           if x["label"] in ("閉じる", "開く") and x["joint"] == "1")
        table[r["profile"]].append(q)
        print(f"{r['order']:>2} {r['profile']:7s} " + "  ".join(f"{k} {v:.3g}" for k, v in q.items()))
    print("\n進み方   行き過ぎ  収まるまで  旋回の遅れ  肩の止まり  速さのむら  所要時間  先端のずれ（平均）")
    for profile, qs in table.items():
        mean = {k: statistics.fmean(q[k] for q in qs) for k in qs[0]}
        print(f"{profile:7s} {mean['overshoot']:6.1f}   {mean['settle']:6.2f} 秒  {mean['lag']:6.1f}     "
              f"{mean['shoulder_stall']:6.1%}    {mean['ripple']:6.2f}    {mean['duration']:5.1f} 秒  "
              f"{mean['stop_error']:.2f} mm（{len(qs)} 回）")


if __name__ == "__main__":
    main()
