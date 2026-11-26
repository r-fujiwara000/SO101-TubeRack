"""机を基準面にして、先端の絶対高さの誤差を測る（PC 側）。

グリッパを開き、工具を真下に向けて、固定側の爪を机の少し上まで運ぶ。
そこから肩（ID=2）だけを 1 カウントずつ動かして爪を下ろし（1 刻み約 0.23 mm）、当たって止まるのを待つ。
当たった瞬間の関節の読みから、モデルが計算する爪の下端の高さを出す。
原点（関節の角度の対応）が正しければ 0 mm になる。ずれていれば、それが先端の絶対高さの誤差。

下ろすのを肩1つにしたのは、1回目（2026-10-01）の失敗による。3関節を同時に動かすと、
摩擦で止まっている関節の「指令との差」が変わるだけで当たりと取り違える。
手首は使えない。工具が真下を向いていると、手首を回しても爪は横に動くだけで下がらない（1 カウント 0.016 mm）。
肩は出発点へ必ず上から入れる。下から入ると、向きが変わる分の摩擦を越えるまで指令についてこない（1回目の肩がそうだった）。

机に触れるのは、これまでの安全検査で禁じてきた動作なので、この手順だけの決まりを置く。
- 机に触れてよいのは固定側の爪だけ。他の部位の接触、台の後ろへのはみ出しは、全点で検査して止める
- 下ろしすぎの上限は、出発点で読んだ実際の姿勢から肩を進めたとき、爪がモデル上で 6 mm 下になるところまで
- 当たりの検知は Pi の上で行い（scripts/touch.py）、検知したらすぐ上に逃がす
- 下ろす間は、肩・肘・手首の力の上限を普段より下げる

    python scripts/touch_calib.py --at 190 0          確認だけ（旋回軸から前 190 mm、横 0 mm）
    python scripts/touch_calib.py --at 190 0 --run    実行する
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from arm import PAN_AXIS_X, TABLE_Z, solve_ik  # noqa: E402
from repeatability import _scene  # noqa: E402
from safe_move import (  # noqa: E402
    MAPPING,
    TORQUE_LIMITS,
    check_path,
    hold_all,
    inspect,
    raw_to_angles,
    read_raw,
)

ROOT = Path(__file__).resolve().parents[1]
STEP = MAPPING["deg_per_count"]
CENTER = {int(k): v["raw_center"] for k, v in MAPPING["joints"].items()}
GRIP_OPEN_RAW = 3000  # 実機で大きく開く。動く爪を上に逃がし、固定側の爪を当てる
GRIP_OPEN_MODEL_DEG = 60.0  # モデル上の開き。40° 以上なら固定側の爪がいちばん低い
START_ABOVE_MM = 20.0  # 指令上、爪の下端が見込みの机から 20 mm の姿勢から始める（実際は重力で 8 mm ほど沈む）
# 基準を取る 10 刻みを、当たる前に確保するため高めにする。場所によってずれが見込みより小さくても足りるように
OVERTRAVEL_MM = 6.0  # 実際の姿勢から見て、モデル上の当たりより 6 mm 下までしか進めない
DESCEND = 2  # 下ろすのに使う関節（肩）。カウントが増えると下がる
ENTER_FROM_ABOVE = 30  # 出発点へは、肩をこれだけ上げた所から下ろして入る
DT = 0.15
TOUCH_TORQUE = {1: 300, 2: 450, 3: 350, 4: 250, 5: 300, 6: 300}  # 普段は 2: 700, 3: 500
THRESHOLD = 8  # 肩の「指令との差」の、下ろす向きへの広がり[カウント]。2 刻み続けて超えたら当たり
STABLE = 6  # 基準を取る条件。直近 10 刻みの指令との差の幅がこれ以下（ついてきている）
LOAD_ABORT = 600
PUSH_LOAD = -120  # 肩の力の読みがこれを下回ったら（下へ押し込んでいる）、基準がなくても当たりとして止める
# 実物の机が、モデル上でどの高さにあるかの見込み[mm]。
# 肘の補正（2026-10-03、angle_mapping_20261003.json）の前は -12.0 にしていた。
# トルクを切って爪が机に乗った姿勢で、モデルが爪を -12.05 mm と計算したため
# （data/raw/rest_contact_20261001.csv）。
# 補正後は、軽く当てた 11 回の平均が -0.1 mm になる。同じ乗った姿勢は -4.2 mm で、
# 腕の重さを全部預けると、腕がたわむ分だけ低く出る。
# 下ろしすぎの上限と、他の部位が机に近づきすぎないかの検査は、この高さを机として行う
TABLE_MODEL_MM = 0.0
CLEARANCE_MM = 3.0  # 固定側の爪以外は、見込みの机よりこれだけ上にあること
APPROACH_FLOOR_MM = 12.0 + TABLE_MODEL_MM  # 出発点へ運ぶ間の先端の下限。見込みの机から 12 mm


def jaw_bottom(raw: dict[int, int], body_name: str = "gripper") -> float:
    """固定側の爪（既定）の下端の、モデルの机からの高さ[mm]。body_name で他の部位も測れる。"""
    model, data = _scene()
    for name, angle in raw_to_angles(raw).items():
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    data.qpos[model.joint("gripper").qposadr] = math.radians(GRIP_OPEN_MODEL_DEG)
    mujoco.mj_kinematics(model, data)
    body = model.body(body_name).id
    lowest = 1e9
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        world = data.geom_xpos[g] + model.mesh_vert[start:start + count] @ data.geom_xmat[g].reshape(3, 3).T
        lowest = min(lowest, float(world[:, 2].min()))
    return lowest * 1000 - TABLE_Z


def start_pose(forward: float, lateral: float, pitch: float = 0.0) -> dict[int, int]:
    """工具を真下（pitch で前へ傾ける）に向け、指令上で爪の下端が見込みの机から START_ABOVE_MM の姿勢。"""
    model, data = _scene()
    # 先端の目印と爪の下端の差を、その場所で一度求めておく
    angles, _ = solve_ik(model, data, [PAN_AXIS_X + forward, lateral, TABLE_Z + 20.0],
                         start_deg=(0.0, -10.0, 35.0, 65.0), pitch_deg=pitch)
    offset = 20.0 - jaw_bottom(to_raw(angles))
    height = TABLE_Z + TABLE_MODEL_MM + START_ABOVE_MM + offset
    angles, err = solve_ik(model, data, [PAN_AXIS_X + forward, lateral, height],
                           start_deg=angles, pitch_deg=pitch)
    if err > 0.5:
        raise SystemExit(f"この場所・傾きには届きません（残差 {err:.1f} mm）")
    return to_raw(angles)


def descent_count(actual: dict[int, int]) -> int:
    """実際の姿勢から肩を何カウント進めると、爪が見込みの机より OVERTRAVEL_MM 下になるか。"""
    for k in range(400):
        if jaw_bottom({**actual, DESCEND: actual[DESCEND] + k}) <= TABLE_MODEL_MM - OVERTRAVEL_MM:
            return k
    raise SystemExit("400 カウント進めても爪が下がりきりません。姿勢を見直してください")


def shoulder_path(pose: dict[int, int], count: int) -> list[dict[int, int]]:
    """肩だけを 1 カウントずつ進める姿勢の列。"""
    return [{**pose, DESCEND: pose[DESCEND] + k} for k in range(count + 1)]


def to_raw(angles_deg) -> dict[int, int]:
    joints = zip((1, 2, 3, 4), angles_deg, strict=True)
    raw = {sid: round(CENTER[sid] + angle / STEP) for sid, angle in joints}
    raw[5] = round(CENTER[5])
    raw[6] = GRIP_OPEN_RAW
    return raw


def check_descent(path: list[dict[int, int]]) -> list[str]:
    """下ろす経路の全点を検査する。机に触れてよいのは固定側の爪だけ。

    机は、モデルの机ではなく見込みの高さ TABLE_MODEL_MM にあるとして見る。
    固定側の爪以外がモデルの机に触れたときは、その部位の下端が見込みの机より
    CLEARANCE_MM 上にあるかで判定し直す。
    """
    model, data = _scene()
    problems = []
    for i, point in enumerate(path):
        _, hits = inspect(model, data, point)
        for hit in hits:
            body = hit.split(" が ")[0]
            if "台の後ろ" in hit or "plate_geom" in hit:
                problems.append(f"{i} 刻み目: {hit}")
            elif body != "gripper":
                low = jaw_bottom(point, body)
                if low < TABLE_MODEL_MM + CLEARANCE_MM:
                    problems.append(f"{i} 刻み目: 固定側の爪以外が机に近い（{body} の下端 {low:.1f} mm）")
        if jaw_bottom(point) < TABLE_MODEL_MM - OVERTRAVEL_MM - 0.5:
            problems.append(f"{i} 刻み目: 下ろしすぎ（爪の下端 {jaw_bottom(point):.1f} mm）")
    return problems


def approach(start: dict[int, int], goal: dict[int, int]) -> list[tuple[int, int]]:
    """下ろし始める点まで、1関節ずつ運ぶ計画。机からは離れたまま運ぶ。"""
    # グリッパは最後に開く。伏せた姿勢で先に開いても高さが上がらず、机から離れられないため
    for order in ((3, 2, 4, 1, 5, 6), (2, 3, 4, 1, 5, 6), (3, 4, 2, 1, 5, 6), (4, 3, 2, 1, 5, 6)):
        moves, current, ok_all = [], dict(start), True
        for sid in order:
            if current[sid] == goal[sid]:
                continue
            ok, _, _ = check_path(current, {sid: goal[sid]}, floor=APPROACH_FLOOR_MM)
            if not ok:
                ok_all = False
                break
            moves.append((sid, goal[sid]))
            current = {**current, sid: goal[sid]}
        if ok_all:
            return moves
    raise SystemExit("下ろし始める点まで運べる順番が見つかりません")


def contact_points(record_steps: list[dict], heights: list[float]) -> dict[str, tuple[int, float]]:
    """当たり始めの刻みと、その時の爪の下端[mm]を二通りで出す。

    hinge: 基準を取った後の爪の高さに、2本の直線をつないだ折れ線を当てはめ、折れ目を当たりとする
    elbow: 肘が押し戻され始めた刻み。机が押し返して初めて動くので、当たり始めより少し遅れて出る（確認用）
    当たってからも腕がたわんでモデル上は下がり続けるので、どちらも当たり始めを取る（2026-10-01 の 2 回目）。
    """
    base = next((i for i, s in enumerate(record_steps) if s.get("baseline_set")), 0)
    h = np.asarray(heights, dtype=float)
    found = {}
    best = None
    i = np.arange(base, len(h))
    for k in range(base + 5, len(h) - 3):
        design = np.column_stack([np.ones_like(i), i, np.maximum(i - k, 0)])
        coef, *_ = np.linalg.lstsq(design, h[base:], rcond=None)
        sse = float(np.sum((design @ coef - h[base:]) ** 2))
        if best is None or sse < best[0]:
            best = (sse, k, float(coef[0] + coef[1] * k))
    if best is not None:
        found["hinge"] = (best[1], best[2])

    elbow = [s["pos"]["3"] for s in record_steps]  # Pi から JSON で返るので、関節の ID は文字列
    moved = next((j for j in range(base + 1, len(elbow)) if abs(elbow[j] - elbow[base]) >= 1), None)
    if moved is not None:
        found["elbow"] = (moved, float(h[moved]))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--at", type=float, nargs=2, metavar=("前", "横"), required=True,
                        help="当てる場所[mm]。旋回軸からの前方と横")
    parser.add_argument("--pitch", type=float, default=0.0, help="工具を前へ傾ける角度[deg]。0 で真下")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()

    start = start_pose(*args.at, pitch=args.pitch)
    above = {**start, DESCEND: start[DESCEND] - ENTER_FROM_ABOVE}
    # 実行前の見込み。重力で沈む分は、1回目に同じ場所で読んだ値（肩 +31、肘 +5、手首 +3）で見積もる
    guess = {**start, 2: start[2] + 31, 3: start[3] + 5, 4: start[4] + 3}
    preview = shoulder_path(guess, descent_count(guess))
    problems = check_descent(preview) + check_descent(shoulder_path(start, len(preview) - 1))
    print(f"出発点 {start}（指令上の爪 {jaw_bottom(start):.1f} mm、"
          f"沈んだ後の見込み {jaw_bottom(guess):.1f} mm）")
    print(f"肩だけで {len(preview) - 1} カウント下ろす見込み、所要 {len(preview) * DT:.0f} 秒")
    if problems:
        print("検査に通りませんでした。実行しません:")
        for problem in problems[:5]:
            print("  -", problem)
        raise SystemExit(1)
    current = read_raw()
    moves = approach(current, above)
    ok, why, _ = check_path(above, {DESCEND: start[DESCEND]}, floor=APPROACH_FLOOR_MM)
    if not ok:
        raise SystemExit(f"出発点へ上から入れません: {why}")
    moves.append((DESCEND, start[DESCEND]))
    print(f"検査: 合格。出発点まで {len(moves)} 手 {moves}（最後に肩を上から下ろして入る）")
    if not args.run:
        print("\n確認のみです。実行するには --run を付けてください")
        return

    hold_all()
    for sid, goal in moves:
        limit = TORQUE_LIMITS.get(sid, 300)
        command = f"~/so101-venv/bin/python ~/move_to.py {sid} {goal} --torque {limit}"
        subprocess.run(["ssh", "pi", command], capture_output=True, text=True, check=True)

    # 沈んだ後の実際の姿勢から、下ろす量を決め直し、検査し直す
    actual = read_raw()
    count = descent_count(actual)
    problems = check_descent(shoulder_path(actual, count))
    print(f"出発点の実際 {actual}（爪 {jaw_bottom(actual):+.2f} mm）。肩を {count} カウント下ろす")
    if problems:
        print("検査に通りませんでした。ここで止めます（アームは出発点で保持中）:")
        for problem in problems[:5]:
            print("  -", problem)
        raise SystemExit(1)
    path = shoulder_path(start, count)
    heights = [jaw_bottom(p) for p in path]

    plan = {"path": [{str(k): v for k, v in p.items()} for p in path], "dt": DT,
            "torque": {str(k): v for k, v in TOUCH_TORQUE.items()}, "threshold": THRESHOLD,
            "baseline": [3, 12], "stable": STABLE, "watched": [DESCEND], "retract": 40,
            "load_abort": LOAD_ABORT, "push_load": {str(DESCEND): PUSH_LOAD}}
    local = Path("/tmp/so101_touch.json")
    local.write_text(json.dumps(plan))
    subprocess.run(["scp", str(local), "pi:~/touch_plan.json"], check=True, capture_output=True)
    out = subprocess.run(["ssh", "pi", "~/so101-venv/bin/python ~/touch.py ~/touch_plan.json"],
                         capture_output=True, text=True)
    record = json.loads(out.stdout)
    print(record["reason"])

    actual = [jaw_bottom({int(k): v for k, v in s["pos"].items()}) for s in record["steps"]]
    rows = []
    for s, h_cmd, h_act in zip(record["steps"], heights, actual, strict=False):
        rows.append({"measured_at": date.today().isoformat(), "forward": args.at[0], "lateral": args.at[1],
                     "pitch": args.pitch,
                     "i": s["i"], "jaw_cmd_mm": round(h_cmd, 2), "jaw_actual_mm": round(h_act, 2),
                     "deviation": s.get("deviation"), "baseline_set": s.get("baseline_set", False),
                     **{f"goal{k}": v for k, v in s["goal"].items()},
                     **{f"pos{k}": v for k, v in s["pos"].items()},
                     **{f"load{k}": v for k, v in s["load"].items()}})
    if record["contact"] is None:
        print("当たりを検知できませんでした（検知の閾値に届かないまま当たっていることがあるので、推定は出す）")
    if len(actual) >= 10:
        found = contact_points(record["steps"], actual)
        print(f"検知は {record['contact']} 刻み目")
        for name, (k, value) in found.items():
            print(f"当たり始め（{name}）: {k} 刻み目、爪の下端（モデル上） {value:+.2f} mm"
                  "   ← 原点が正しければ 0")

    out_path, n = ROOT / "data" / "raw" / f"touch_{date.today():%Y%m%d}.csv", 2
    while out_path.exists():
        out_path, n = ROOT / "data" / "raw" / f"touch_{date.today():%Y%m%d}_r{n}.csv", n + 1
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"書きました: {out_path}")


if __name__ == "__main__":
    main()
