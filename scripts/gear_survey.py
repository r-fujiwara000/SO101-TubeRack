"""全関節の減速比を、速度の頭打ちから見分ける（PC 側）。姿勢と振りを検査してから動かす。

関節ごとに、その関節を素早く振っても先端が机から十分離れ、台の後ろにも出ない姿勢を選んである。
速度指令を 300 → 600 → 900 と上げ、C001（1:345）なら約 650 で頭打ち、
C044（1:191）や C046（1:147）なら 900 までついてくる（2026-09-28 の測定から）。

    python scripts/gear_survey.py          確認だけ
    python scripts/gear_survey.py --run    実行する
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repeatability import PAN_FORWARD, plan_moves  # noqa: E402
from safe_move import RANGES, TORQUE_LIMITS, check_path, hold_all, read_raw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SWING = 150
SPEEDS = "300,600,900"
FOLDED = {2: 2100, 3: 1800, 4: 1200}  # 腕をたたみ、先端を旋回軸の上に置く。旋回・手首の回転・グリッパ用
PLAN = [  # (関節, 姿勢)。移る順番もこの順
    (1, FOLDED), (5, FOLDED), (6, FOLDED),
    (4, {2: 1900, 3: 1850, 4: 2700}),  # 振ったときの先端の移動 37 mm、最低高さ 300 mm
    (2, {2: 1600, 3: 1900, 4: 3100}),  # 同 39 mm、255 mm
    (3, {2: 2300, 3: 1600, 4: 3100}),  # 同 46 mm、176 mm
]
# 重い腕を支える関節は、重力に助けられる向きに振ると、何も載せないときの最高速度を超えられる。
# 見分けを確かにするため、その関節の重力トルクがほぼ 0 で、振っても変わりにくい姿勢で測る（--zero-load）
ZERO_LOAD = {
    2: {2: 1600, 3: 2900, 4: 1200},  # 振りの両端で重力トルク最大 0.061 N·m、最低高さ 284 mm
    3: {2: 1800, 3: 1450, 4: 2800},  # 同 0.094 N·m、400 mm
    4: {2: 1700, 3: 1800, 4: 2000},  # 同 0.028 N·m、473 mm
}
BASE = {1: PAN_FORWARD, 5: 2105, 6: 2700}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--joints", type=int, nargs="+", help="調べる関節（既定は全部）")
    parser.add_argument("--speeds", default=SPEEDS, help="速度指令の段（例 600,900）")
    parser.add_argument("--zero-load", action="store_true",
                        help="肩・肘・手首を、それぞれ重力トルクがほぼ 0 の姿勢で測る")
    args = parser.parse_args()
    parser_plan = PLAN
    if args.zero_load:
        parser_plan = [(sid, ZERO_LOAD[sid]) for sid in (4, 2, 3)]
    plan = [(sid, arm) for sid, arm in parser_plan if not args.joints or sid in args.joints]

    current = read_raw()
    steps = []
    for sid, arm in plan:
        pose = {**BASE, **arm}
        moves = plan_moves(current, pose)
        current = {**current, **pose}
        limits = RANGES[str(sid)]
        low, high = limits["min"] + 100, limits["max"] - 100
        for sign in (-1, 1):
            if low <= pose[sid] + sign * SWING <= high:
                ok, problems, lowest = check_path(current, {sid: pose[sid] + sign * SWING})
                if not ok:
                    raise SystemExit(f"ID={sid} を {sign * SWING:+d} 振れません: {problems[0]}")
        steps.append((sid, moves))
        print(f"ID={sid} {limits['name']:<8} 姿勢 {arm}   移動 {len(moves)} 手、振り ±{SWING} 検査合格")
    if not args.run:
        print("\n確認のみです。実行するには --run を付けてください")
        return

    held = hold_all()
    print("全関節を保持しました", {i: v["moved"] for i, v in held.items() if v.get("moved")} or "")
    rows = []
    for sid, moves in steps:
        for joint, goal, _ in moves:
            limit = TORQUE_LIMITS.get(joint, 300)
            command = f"~/so101-venv/bin/python ~/move_to.py {joint} {goal} --torque {limit}"
            subprocess.run(["ssh", "pi", command], capture_output=True, text=True, check=True)
        command = f"~/so101-venv/bin/python ~/gear_check.py {sid} {SWING} --speeds {args.speeds}"
        out = subprocess.run(["ssh", "pi", command], capture_output=True, text=True)
        record = json.loads(out.stdout)
        cells = []
        for step in record["steps"]:
            rows.append({"measured_at": date.today().isoformat(), "joint": sid,
                         "zero_load": int(args.zero_load), "start": record["start"],
                         "goal": record["goal"], **step})
            cells.append(f"{step['speed_command']}{step.get('leg', '')}→{step['output_counts_per_s']:.0f}")
        print(f"ID={sid} {RANGES[str(sid)]['name']:<8} " + "  ".join(cells))

    out_path, n = ROOT / "data" / "raw" / f"gear_survey_{date.today():%Y%m%d}.csv", 2
    while out_path.exists():  # 測り直しても上書きしない
        out_path, n = ROOT / "data" / "raw" / f"gear_survey_{date.today():%Y%m%d}_r{n}.csv", n + 1
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n書きました: {out_path}")


if __name__ == "__main__":
    main()
