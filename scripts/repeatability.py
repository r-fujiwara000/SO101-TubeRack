"""繰り返し性とヒステリシスを測る。安全検査を通してから実機を動かす。

同じ目標へ、下から・上から交互に戻る動作を繰り返し、内部エンコーダの着地点を記録する。
出るのは3つ:
  ばらつき  同じ向きから来たときの標準偏差。これが補正できない下限
  ヒステリシス  下から来た平均 − 上から来た平均。バックラッシの効き方
  系統ずれ  指令値との差。これは補正で消せる

重力負荷で挟むため、姿勢を2つ用意した（A=重い、B=軽い）。

    python scripts/repeatability.py --pose A              # 計画の確認だけ
    python scripts/repeatability.py --pose A --run        # 実行する
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import statistics
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mujoco  # noqa: E402
from arm import build_model  # noqa: E402
from safe_move import MAPPING, RANGES, TORQUE_LIMITS, check_path, hold_all, inspect, read_raw  # noqa: E402


@functools.cache
def _scene():
    model = build_model()
    return model, mujoco.MjData(model)

ROOT = Path(__file__).resolve().parents[1]

# 旋回の「正面」の生値。角度の対応ファイルから取る。
# 2026-09-30 に ID=1 を交換し、正面が 1990 から 2042 に変わった。旋回は重力トルクに効かないので、
# 交換前に測った姿勢のデータも、正面に向いた姿勢として同じように扱える
PAN_FORWARD = round(MAPPING["joints"]["1"]["raw_center"])

# 測定姿勢。生値。肩の重力トルクで挟む（モデルの mj_inverse で計算した値）
POSES = {
    "A": {"raw": {1: PAN_FORWARD, 2: 1700, 3: 1200, 4: 2300, 5: 2105},
          "note": "肩を後ろへ 68°。先端は旋回軸の後ろ 221 mm、高さ 428 mm。肩 +0.64 N·m"},
    "B": {"raw": {1: PAN_FORWARD, 2: 2000, 3: 1600, 4: 2850, 5: 2105},
          "note": "肩を後ろへ 42°。先端は前 170 mm、高さ 357 mm。肩 0.00 N·m"},
    "C": {"raw": {1: PAN_FORWARD, 2: 2700, 3: 1200, 4: 1200, 5: 2105},
          "note": "肩を前へ 20°。先端は前 103 mm、高さ 454 mm。肩 -0.37 N·m"},
    "D": {"raw": {1: PAN_FORWARD, 2: 2600, 3: 1900, 4: 1300, 5: 2105},
          "note": "肩を前へ 11°。先端は前 296 mm、高さ 351 mm。肩 -0.55 N·m"},
    "E": {"raw": {1: PAN_FORWARD, 2: 2600, 3: 1200, 4: 1800, 5: 2105},
          "note": "肩を前へ 11°。先端は前 189 mm、高さ 493 mm。肩 -0.36 N·m"},
}
# 以後の測定には使わない姿勢（データの解析にだけ使う）。
# A は肩を -150 動かすと、顎が後ろ側の線（台の後ろ端から 25 cm）にちょうど届く。
# 2026-09-27 の A の測定は、この線を決める前に行った（実際の空きは 30 cm 以上）。
# E は先端がカメラの下 9 cm に来るので、肩か肘を -150 動かすと、カメラから 5 cm の内側に入る
# （2026-10-28 に、カメラを safe_move の検査に入れて分かった。E の測定は、カメラを付ける前の 2026-09-28）。
RETIRED = {"A", "E"}
# 重力トルク[N·m] から、止まる位置のずれ[カウント] への係数。
# 2026-09-28 に姿勢 A〜E の25点から当てはめた（R2 = 0.963、残差 2.1 カウント）。
# 前日の A・B だけの当てはめは -51.7 だった。前側（肩のトルクが負）では係数が小さめに出る。
# 由来：I ゲインが 0 なので、止まる位置は「P ゲイン × 位置の誤差 = 外力」で決まる。
# 再計算は scripts/fit_gravity_model.py。
GRAVITY_GAIN = -46.3

# ヒステリシス[カウント] = FRICTION_BASE + FRICTION_GAIN × |重力トルク|
# 同じく 2026-09-28 の25点から（R2 = 0.958、残差 1.8 カウント）。前日は 3.8 + 46.9。
# 向きで符号が変わる分なので、片側からだけ近づくならその半分を足せば消える。
FRICTION_BASE = 4.1
FRICTION_GAIN = 45.7

DELTA = 150  # 目標から離れる量[カウント]。13.2度。バックラッシを必ず通り切る量
CYCLES = 10  # 各向きの往復回数
MEASURED_JOINTS = (1, 2, 3, 4, 5)  # グリッパ(6)は先端位置に効かないので別途


def plan_moves(start: dict[int, int], pose: dict[int, int]) -> list[tuple[int, int, float]]:
    """測定姿勢まで、1関節ずつ動かす計画を作る。各段階を検査し、最低高さを添える。"""
    # 伏せた姿勢から起こすときは、動かす順番で通るかが変わる（肩が先だと先端が一度下がることがある）
    orders = ((2, 3, 4, 1, 5), (3, 2, 4, 1, 5), (3, 4, 2, 1, 5), (4, 3, 2, 1, 5))
    failures = []
    for order in orders:
        moves, current = [], dict(start)
        for servo_id in order:
            if servo_id not in pose or current.get(servo_id) == pose[servo_id]:
                continue
            # 指令を出す関節だけを目標として渡す。他の関節は「そこに留まる」だけで、指令ではない
            ok, problems, lowest = check_path(current, {servo_id: pose[servo_id]})
            if not ok:
                failures.append(f"順番 {order}: ID={servo_id} で {problems[0]}")
                break
            moves.append((servo_id, pose[servo_id], lowest))
            current = {**current, servo_id: pose[servo_id]}
        else:
            return moves
    raise SystemExit("測定姿勢へ行ける順番が見つかりません:\n  " + "\n  ".join(failures))


def check_excursions(pose: dict[int, int]) -> dict[int, float]:
    """各関節を ±DELTA 動かす経路を検査し、関節ごとの最低高さを返す。"""
    lowest_by_joint = {}
    for servo_id in MEASURED_JOINTS:
        lowest = 1e9
        for sign in (-1, 1):
            ok, problems, low = check_path(pose, {servo_id: pose[servo_id] + sign * DELTA})
            if not ok:
                detail = "\n  ".join(problems)
                raise SystemExit(f"ID={servo_id} を {sign * DELTA:+d} 動かせません:\n  {detail}")
            lowest = min(lowest, low)
        lowest_by_joint[servo_id] = lowest
    return lowest_by_joint


def _detrend(errors: list[float]) -> tuple[float, float]:
    """誤差の並びから、1回あたりの傾き と 傾きを除いた残りの標準偏差 を返す。

    保持しているだけで関節がじわじわ沈むことがある（2026-09-27 に観測）。
    その沈みをばらつきと数えると、消せない誤差を過大評価してしまう。
    """
    if len(errors) < 3:
        return 0.0, statistics.pstdev(errors) if len(errors) > 1 else 0.0
    n = len(errors)
    xs = list(range(n))
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(errors)
    denominator = sum((x - mean_x) ** 2 for x in xs)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, errors, strict=True)) / denominator
    residuals = [y - (mean_y + slope * (x - mean_x)) for x, y in zip(xs, errors, strict=True)]
    return slope, statistics.pstdev(residuals)


def gravity_torque(pose: dict[int, int], servo_id: int) -> float:
    """その姿勢で、重力とつり合わせるのに要るトルク[N·m]。"""
    model, data = _scene()
    for sid, raw in pose.items():
        name = MAPPING["joints"][str(sid)]["model"]
        if name == "gripper":
            continue
        data.qpos[model.joint(name).qposadr] = math.radians(
            (raw - MAPPING["joints"][str(sid)]["raw_center"]) * MAPPING["deg_per_count"])
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    return float(data.qfrc_bias[model.joint(MAPPING["joints"][str(servo_id)]["model"]).dofadr[0]])


def corrections_for(pose: dict[int, int], one_sided: str | None = None) -> dict[int, int]:
    """重力トルクから予測した、先回りの補正量[カウント]。

    止まる位置は 指令 + GRAVITY_GAIN × トルク になる。
    そこで指令のほうを逆向きにずらし、狙った位置で止まるようにする。

    片側からだけ近づく場合は、摩擦のぶん（ヒステリシスの半分）も同じ向きに残るので、
    それも足す。下から近づくと手前で止まるので正、上からなら負。
    """
    corrections = {}
    for servo_id in MEASURED_JOINTS:
        torque = gravity_torque(pose, servo_id)
        value = -GRAVITY_GAIN * torque
        if one_sided:
            friction_half = (FRICTION_BASE + FRICTION_GAIN * abs(torque)) / 2
            value += friction_half if one_sided == "下から" else -friction_half
        corrections[servo_id] = round(value)
    return corrections


def summarize(records: list[dict]) -> dict[str, float]:
    """1関節ぶんの記録から、ばらつき・ヒステリシス・系統ずれ・ドリフトを出す。"""
    step = 360 / 4096
    by_direction = {d: [r["arrived"] - r["target"] for r in records if r["direction"] == d]
                    for d in ("下から", "上から")}
    spreads = [statistics.pstdev(v) for v in by_direction.values() if len(v) > 1]
    detrended = [_detrend(v) for v in by_direction.values() if v]
    means = {d: statistics.fmean(v) for d, v in by_direction.items() if v}
    one_sided = len(means) < 2  # 片側からだけ近づいた測定では、ヒステリシスは求まらない
    return {
        "ばらつき[deg]": max(spreads) * step if spreads else float("nan"),
        "傾向除去後[deg]": max(s for _, s in detrended) * step if detrended else float("nan"),
        "ドリフト[deg/回]": statistics.fmean([s for s, _ in detrended]) * step if detrended else 0.0,
        "ヒステリシス[deg]": float("nan") if one_sided
        else (means["上から"] - means["下から"]) * step,
        "系統ずれ[deg]": statistics.fmean(means.values()) * step if means else float("nan"),
    }


def run_on_pi(servo_id: int, commanded: int, one_sided: str | None = None, settle: float = 1.0) -> dict:
    limit = TORQUE_LIMITS.get(servo_id, 300)
    cycles = CYCLES * 2 if one_sided else CYCLES  # 片側だけなら回数を倍にして、試行数を揃える
    command = (f"~/so101-venv/bin/python ~/repeat_run.py {servo_id} {commanded} {DELTA} {cycles}"
               f" --torque {limit}")
    if one_sided:
        command += f" --from {one_sided}"
    if settle != 1.0:
        command += f" --settle {settle}"
    out = subprocess.run(["ssh", "pi", command], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"ID={servo_id} の測定に失敗しました:\n{out.stderr.strip()}")
    return json.loads(out.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose", choices=sorted(POSES), required=True)
    parser.add_argument("--run", action="store_true", help="実際に動かす（既定は確認のみ）")
    parser.add_argument("--compensate", action="store_true",
                        help="重力トルクから予測したずれを、指令値に先回りで足す")
    parser.add_argument("--one-sided", choices=("下から", "上から"),
                        help="片側からだけ近づく（片側位置決め）")
    parser.add_argument("--settle", type=float, default=1.0,
                        help="目標に着いてから位置を読むまでの待ち[秒]。I ゲインを入れたときは長くする")
    parser.add_argument("--joints", type=int, nargs="+", default=list(MEASURED_JOINTS),
                        help="測る関節（既定は 1〜5 すべて）")
    parser.add_argument("--gain-tag", default="",
                        help="制御ゲインを変えて測るときの名前（例 I4）。重力の式づくりに混ざらないよう、"
                             "gain_ で始まる別の名前で保存する")
    args = parser.parse_args()
    joints = tuple(args.joints)
    if args.settle < 1.0:
        raise SystemExit("--settle は 1 秒以上にしてください")

    pose = POSES[args.pose]["raw"]
    start = read_raw()
    moves = plan_moves(start, pose)
    lowest_by_joint = check_excursions(pose)

    model, data = _scene()
    height, _ = inspect(model, data, pose)
    corrections = (corrections_for(pose, args.one_sided) if args.compensate
                   else dict.fromkeys(MEASURED_JOINTS, 0))

    print(f"測定姿勢 {args.pose}: {POSES[args.pose]['note']}")
    print(f"  生値 {pose}   先端の高さ {height:.0f} mm")
    print(f"\n現在の姿勢から、1関節ずつ {len(moves)} 回動かして測定姿勢に入る:")
    for servo_id, goal, lowest in moves:
        name = RANGES[str(servo_id)]["name"]
        print(f"  ID={servo_id} {name:<8s} {start[servo_id]:5d} → {goal:5d}"
              f"   経路の最低高さ {lowest:.0f} mm")

    if args.compensate:
        print("\n先回りの補正[カウント]（重力トルクから予測）:")
        for sid, delta in corrections.items():
            print(f"  ID={sid} {RANGES[str(sid)]['name']:<8s} トルク {gravity_torque(pose, sid):+6.3f} N·m"
                  f"  → 指令を {delta:+d} ずらす")
    print(f"\n測定: ID {', '.join(map(str, joints))} を、目標 ±{DELTA} カウント"
          f"（{DELTA * 360 / 4096:.1f}度）で各向き {CYCLES} 回")
    for servo_id, lowest in lowest_by_joint.items():
        print(f"  ID={servo_id} {RANGES[str(servo_id)]['name']:<8s} 経路の最低高さ {lowest:.0f} mm")
    steps = len(joints) * CYCLES * 4
    print(f"\n動作回数 {steps} 回、所要 約{steps * 1.6 / 60:.0f}分")

    if not args.run:
        print("\n確認のみです。実行するには --run を付けてください")
        return

    held = hold_all()  # 指令しない関節が自重で落ちないよう、先に全関節を保持する
    drift = {i: v["moved"] for i, v in held.items() if v.get("moved")}
    print("全関節を保持しました" + (f"（保持時のずれ {drift} カウント）" if drift else ""))

    for servo_id, goal, _ in moves:
        limit = TORQUE_LIMITS.get(servo_id, 300)
        command = f"~/so101-venv/bin/python ~/move_to.py {servo_id} {goal} --torque {limit}"
        result = subprocess.run(["ssh", "pi", command], capture_output=True, text=True)
        print(result.stdout.strip() or result.stderr.strip())

    rows, summaries = [], {}
    for servo_id in joints:
        print(f"\nID={servo_id} {RANGES[str(servo_id)]['name']} を測定中...", flush=True)
        wanted = pose[servo_id]
        result = run_on_pi(servo_id, wanted + corrections[servo_id], args.one_sided, args.settle)
        # 誤差は「狙った位置」からの差で見る。指令値は補正でずらしてあるため
        for record in result["records"]:
            record["commanded"] = record["target"]
            record["target"] = wanted
        for record in result["records"]:
            rows.append({"measured_at": date.today().isoformat(), "pose": args.pose,
                         "compensated": int(args.compensate), "correction": corrections[servo_id],
                         "gain": args.gain_tag, "settle_s": args.settle,
                         "joint": servo_id, "name": RANGES[str(servo_id)]["name"],
                         "torque_limit": result["torque_limit"], "temp": result["temp"],
                         **record, "error": record["arrived"] - wanted})
        summaries[servo_id] = summarize(result["records"])
        print("  " + "  ".join(f"{k} {v:+.3f}" for k, v in summaries[servo_id].items()))

    suffix = ("_compensated" if args.compensate else "") + ("_onesided" if args.one_sided else "")
    name = (f"gain_{date.today():%Y%m%d}_{args.pose}_{args.gain_tag}{suffix}" if args.gain_tag
            else f"repeatability_{date.today():%Y%m%d}_{args.pose}{suffix}")
    out = ROOT / "data" / "raw" / f"{name}.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n書きました: {out}")


if __name__ == "__main__":
    main()
