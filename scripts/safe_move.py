"""アームを動かす前の検査と、1 関節を検査して動かす CLI。検査を通らない動作は実行しない。

この先、アームを動かすときは必ずこのスクリプトを通す。
その場限りのスクリプトで直接サーボに指令を書かない。

検査の内容（経路の全点で確認する）
  1. 各関節が、実測した可動範囲の内側にあるか（端から 100 カウント以上）
  2. モデル上で、アームが机・プレートに干渉しないか
  3. 先端が机から十分に離れているか（既定 60 mm。生値→角度の対応の誤差を見込んだ値）
  4. 速度の上限（既定 18°/秒）
  5. 腕のまわりの、モデルにない物（カメラ、カメラの柱）から離れているか。呼ぶ側が足した物（棚など）も同じ

前提：指令しない関節は、その場に留まる。
この前提はトルクが入っているときにしか成り立たない。トルクの切れた関節は、
他の関節を動かした瞬間に自重で落ちる（2026-09-27 に実際に起きた）。
そのため --run のときは、必ず先に ~/hold.py を通して全関節を保持する。

使い方:
    # 確認だけ（実行しない）
    python scripts/safe_move.py --joint 3 --to 1800
    # 実行する
    python scripts/safe_move.py --joint 3 --to 1800 --run

この CLI で指定する関節は、1 回に 1 つ。複数を指定すると、検査する経路（全関節が同時に動く）と、
実行する経路（1 関節ずつ順に動く）が違うので、使わない。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm import PAN_AXIS_X, TABLE_Z, build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RANGES_PATH = ROOT / "data" / "raw" / "joint_range_20260930.json"
MAPPING_PATH = ROOT / "data" / "raw" / "angle_mapping_20261023.json"
RANGES = json.loads(RANGES_PATH.read_text())["joints"]
MAPPING = json.loads(MAPPING_PATH.read_text())

MARGIN = 100  # 可動範囲の端から、これだけ内側までしか動かさない（8.8度ぶん）
FLOOR_MM = 60.0  # 先端の最低高さ（机から）
SPEED_DEG_S = 18.0
TORQUE_LIMITS = {2: 700, 3: 500}  # 腕の重さを持ち上げる関節は高め。hold.py の HOLD_TORQUE と揃える
# 揃えていないと、保持できる姿勢へ動かせない、という食い違いが起きる（2026-09-27）
STEPS = 40  # 経路を何点で確認するか

# 台の後ろに何があるかは、モデルは知らない（ケーブル、Pi、壁）。
# 台の後ろ端は旋回軸から 61 mm 後ろで、その先は 30 cm 以上空いている（2026-09-28 に確認）。
# 余裕を 5 cm 残し、台の後ろ端から 25 cm までは腕が出てよいことにする。
# 部位の中心ではなく、外形を包む球の端で判定する（安全側に倒す）。
PAN_AXIS_X_MM = 38.8
BASE_REAR_MM = 61.0
REAR_CLEARANCE_MM = 250.0
REAR_LIMIT_MM = BASE_REAR_MM + REAR_CLEARANCE_MM
ARM_BODIES = ("upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")
MOVING_BODIES = ("shoulder",) + ARM_BODIES  # 旋回で回る部分も、柱には近づきうる


def _camera_centre(name: str) -> tuple[float, float, float]:
    """カメラと腕の合わせ（scripts/camera_arm_fit.py の結果）が出した、カメラの位置（腕の座標 [mm]）。"""
    fit = json.loads((ROOT / "data" / "raw" / name).read_text(encoding="utf-8"))
    rvec, tvec = np.array(fit["rvec"]), np.array(fit["tvec"])
    angle = float(np.linalg.norm(rvec))
    x, y, z = rvec / angle
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    rotation = np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross  # ロドリゲスの式
    return tuple(float(v) for v in -rotation.T @ tvec)


# 腕のまわりにあって、モデルにない物（2026-10-28）。どの動きでも、腕の動く部分のどこも、それぞれの clear [mm]
# より近づけない。位置は、旋回軸から前・左・机からの高さ [mm]（scripts/pick_tube.py と同じ測り方）。
# size は MuJoCo と同じ（箱は各辺の半分、円柱は半径と高さの半分、両端で決める円柱（capsule）は半径）。
# - カメラ：レンズの中心は、カメラと腕の合わせ（CAMERA_FIT）が出したカメラの位置。大きさは、レンズのまわりに
#   6 × 6 × 4 cm。取り付け具は机から 600 mm の高さにあり、下へは張り出していない（2026-10-29 に確認）。余裕の
#   50 mm は、ケーブルの張り出し（写真と重ねて最大 4 cm）と、モデルの誤差（1〜2 cm）の分
# - 柱：太さ 25 mm。中心は、台の左の面から 20.5 mm 左、台の後ろの端から 2.5 mm（定規で、2026-10-29）。
#   台の左の面と後ろの端はモデルの台の外形（左 55.5 mm、後ろ 61.2 mm）。後ろの端から前か後ろかは不明で、
#   腕に近い前の側にとった。余裕は 20 mm
# - 柱からカメラへ渡す腕：柱の上からカメラへまっすぐ渡しているとした（太さは測っていない。半径 15 mm とし
#   た）。いちばん低い所は机から 600 mm。腕のモデルの高さに直すと 580 mm にした：カメラの高さが、机の
#   目印からは 598 mm、腕との合わせでは 580 mm と 18 mm 違うので、低い側をとった（2026-10-30 の合わせでは
#   588 mm。低い側の 580 mm のままにした）
CAMERA_FIT = "camera_arm_20261030_1408.json"
CAMERA_MM = _camera_centre(CAMERA_FIT)
POST_MM, POST_RADIUS_MM = (-61.2 + 2.5, 55.5 + 20.5), 12.5
BOOM_LOW_MM, BOOM_RADIUS_MM = 580.0, 15.0
_BOOM_AXIS_MM = BOOM_LOW_MM + BOOM_RADIUS_MM  # 渡す腕の中心の高さ（いちばん低い所が BOOM_LOW_MM）
OBSTACLES = (
    {"name": "カメラ", "type": "box", "size": (30.0, 30.0, 20.0), "pos": CAMERA_MM, "clear": 50.0},
    {"name": "カメラの柱", "type": "cylinder", "size": (POST_RADIUS_MM, 350.0), "pos": (*POST_MM, 350.0),
     "clear": 20.0},
    {"name": "柱からカメラへ渡す腕", "type": "capsule", "size": (BOOM_RADIUS_MM,),
     "fromto": (*POST_MM, _BOOM_AXIS_MM, CAMERA_MM[0], CAMERA_MM[1], _BOOM_AXIS_MM), "clear": 20.0},
)


def in_model(item: dict, name: str) -> dict:
    """腕の座標（旋回軸から、机から）で書いた物を、モデルの座標の形にする（arm.build_model の extra）。"""
    shift = (PAN_AXIS_X, 0.0, TABLE_Z)
    out = {"name": name, **{key: value for key, value in item.items() if key not in ("name", "clear")}}
    if "fromto" in item:
        out["fromto"] = [value + shift[k % 3] for k, value in enumerate(item["fromto"])]
    else:
        out["pos"] = [value + offset for value, offset in zip(item["pos"], shift, strict=True)]
    return out


def scene(obstacles=OBSTACLES) -> mujoco.MjModel:
    """机とプレートに、腕のまわりの物を足したモデル。物の形は obstacle0, obstacle1, ... の名前で入る。"""
    return build_model([in_model(item, f"obstacle{i}") for i, item in enumerate(obstacles)])


def clearances(model, data, obstacles=OBSTACLES, cap_mm: float | None = None) -> list[float]:
    """腕の動く部分（当たり判定の形）から、それぞれの物までの、いちばん近い距離 [mm]。mj_forward の後に呼ぶ。

    遠い物は、cap_mm（渡さなければ、その物の clear ＋ 10 mm）で打ち切った値を返す（速くするため）。
    """
    arm = [g for g in range(model.ngeom)
           if model.geom_contype[g] and model.body(model.geom_bodyid[g]).name in MOVING_BODIES]
    out = []
    for i, item in enumerate(obstacles):
        target = model.geom(f"obstacle{i}").id
        cap = (item["clear"] + 10.0 if cap_mm is None else cap_mm) / 1000
        out.append(min(mujoco.mj_geomDistance(model, data, g, target, cap, None) for g in arm) * 1000)
    return out


def surface_distance(points, item: dict) -> np.ndarray:
    """点の並び（N × 3、腕の座標 mm）から、物（OBSTACLES と同じ書き方の 1 つ）の表面までの距離[mm]。中なら負。

    腕の形ではない物（持ったチューブなど）を、球の並びにして物との距離を見るときに使う。箱は z 軸まわりに
    yaw 回したもの（arm.build_model と同じ）、円柱は縦向き（size は半径と高さの半分）、カプセルは fromto の
    線分のまわり。"""
    points = np.atleast_2d(np.asarray(points, float))
    if item["type"] == "capsule":
        a, b = np.asarray(item["fromto"][:3], float), np.asarray(item["fromto"][3:], float)
        along = np.clip((points - a) @ (b - a) / max(float((b - a) @ (b - a)), 1e-9), 0.0, 1.0)
        return np.linalg.norm(points - (a + along[:, None] * (b - a)), axis=1) - item["size"][0]
    local = points - np.asarray(item["pos"], float)
    if item["type"] == "cylinder":
        radial = np.linalg.norm(local[:, :2], axis=1) - item["size"][0]
        vertical = np.abs(local[:, 2]) - item["size"][1]
        outside = np.hypot(np.maximum(radial, 0.0), np.maximum(vertical, 0.0))
        return outside + np.minimum(np.maximum(radial, vertical), 0.0)
    yaw = math.radians(item.get("yaw", 0.0))
    turned = np.column_stack([local[:, 0] * math.cos(yaw) + local[:, 1] * math.sin(yaw),
                              -local[:, 0] * math.sin(yaw) + local[:, 1] * math.cos(yaw), local[:, 2]])
    beyond = np.abs(turned) - np.asarray(item["size"], float)
    return np.linalg.norm(np.maximum(beyond, 0.0), axis=1) + np.minimum(beyond.max(axis=1), 0.0)


def raw_to_angles(raw: dict[int, int]) -> dict[str, float]:
    """生値 → モデルの関節角度[deg]（グリッパを除く）。"""
    step = MAPPING["deg_per_count"]
    angles = {}
    for key, entry in MAPPING["joints"].items():
        if entry["model"] == "gripper" or int(key) not in raw:
            continue
        angles[entry["model"]] = (raw[int(key)] - entry["raw_center"]) * step * entry["sign"]
    return angles


def rear_intrusions(model, data) -> list[str]:
    """台の後ろ端より後ろに出ている部位を返す。mj_forward の後に呼ぶ。"""
    found = []
    for body in ARM_BODIES:
        body_id = model.body(body).id
        rear = min((data.geom_xpos[g][0] * 1000 - model.geom_rbound[g] * 1000
                    for g in range(model.ngeom) if model.geom_bodyid[g] == body_id), default=None)
        if rear is not None and PAN_AXIS_X_MM - rear > REAR_LIMIT_MM:
            found.append(f"{body} が台の後ろに {PAN_AXIS_X_MM - rear - REAR_LIMIT_MM:.0f} mm はみ出す")
    return found


def inspect(model, data, raw: dict[int, int]) -> tuple[float, list[str]]:
    """その姿勢での先端の高さ[mm]と、問題のある部位を返す。

    問題とは、机・プレートへの接触と、台の後ろへのはみ出し。
    """
    for name, angle in raw_to_angles(raw).items():
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    mujoco.mj_forward(model, data)

    height = data.site("gripperframe").xpos[2] * 1000 + 2.4
    hits = []
    for i in range(data.ncon):
        con = data.contact[i]
        bodies = [model.body(model.geom_bodyid[g]).name for g in (con.geom1, con.geom2)]
        names = [model.geom(g).name or "" for g in (con.geom1, con.geom2)]
        ground = {"table", "plate_geom"} & set(names)
        if ground and "base" not in bodies:
            hits.append(f"{[b for b in bodies if b != 'world'][0]} が {list(ground)[0]} に接触")
    return height, hits + rear_intrusions(model, data)


def check_path(start: dict[int, int], goal: dict[int, int],
               floor: float = FLOOR_MM, extra=()) -> tuple[bool, list[str], float]:
    """経路を通しで検査する。戻り値: (安全か, 問題の一覧, 最低高さ)。

    floor を既定より下げてよいのは、物をつかむなど机に近づく必要があるときだけ。
    下げるときは速度も落とし、経路を目で追えるようにすること。
    extra は、腕のまわりの物（OBSTACLES）のほかに離れていたい物（同じ書き方。棚の板、穴に立ったチューブ
    など）。始めから clear より近くにいる物には、始めより近づかない動きだけを許す（離れる動きは止めない）。
    """
    problems = []
    for servo_id, target in goal.items():
        limits = RANGES[str(servo_id)]
        low, high = limits["min"] + MARGIN, limits["max"] - MARGIN
        if not low <= target <= high:
            problems.append(f"ID={servo_id}（{limits['name']}）の目標 {target} が安全範囲 {low}〜{high} の外")

    obstacles = OBSTACLES + tuple(extra)
    model = scene(obstacles)
    data = mujoco.MjData(model)
    start_height, start_hits = inspect(model, data, start)
    escaping = bool(start_hits) or start_height < floor  # すでに机に当たっている状態からの脱出
    # 物ごとの、近づいてよい下限
    need = [min(item["clear"], gap - 1.0) for item, gap in zip(obstacles, clearances(model, data, obstacles),
                                                                 strict=True)]

    lowest = 1e9
    previous = start_height
    for step in range(STEPS + 1):
        t = step / STEPS
        pose = {i: round(start[i] + (goal.get(i, start[i]) - start[i]) * t) for i in start}
        height, hits = inspect(model, data, pose)
        lowest = min(lowest, height)
        near = [f"{item['name']}まで {gap:.0f} mm（{item['clear']:.0f} mm 以上離す）"
                for item, gap, limit in zip(obstacles, clearances(model, data, obstacles), need, strict=True)
                if gap < limit]
        if near:
            problems.append(f"経路 {t*100:.0f}% で{near[0]}")
            break

        if escaping:
            # 脱出中は「高さが下がらないこと」だけを見る。安全高さに戻ったら通常の検査に切り替える
            if height < previous - 1.0:
                problems.append(f"経路 {t*100:.0f}% で先端が下がる（{previous:.0f} → {height:.0f} mm）")
                break
            if height >= floor and not hits:
                escaping = False
            previous = max(previous, height)
            continue

        if hits:
            problems.append(f"経路 {t*100:.0f}% で干渉: {hits[0]}")
            break
        if height < floor:
            problems.append(f"経路 {t*100:.0f}% で先端が机から {height:.0f} mm（下限 {floor:.0f} mm）")
            break

    final_height, final_hits = inspect(model, data, {i: goal.get(i, start[i]) for i in start})
    if final_hits or final_height < floor:
        problems.append(f"終点が安全でない（先端 {final_height:.0f} mm）")
    return (not problems), problems, lowest


ON_PI = os.environ.get("SO101_ON_PI") == "1"  # Pi の上で動かしているとき（scripts/pick_tube.py が立てる）


def pi(command: str) -> list[str]:
    """Pi の上のスクリプトを呼ぶ命令。PC からは ssh で、Pi の上ではその場で実行する。"""
    return ["bash", "-c", command] if ON_PI else ["ssh", "pi", command]


def send_to_pi(local: Path, name: str) -> None:
    """ファイルを Pi のホームに置く。"""
    if ON_PI:
        shutil.copy(local, Path.home() / name)
    else:
        subprocess.run(["scp", str(local), f"pi:~/{name}"], check=True, capture_output=True)


STREAM_DT = 0.02  # 流すときに目標を書き換える間隔[秒]
# 流す間だけサーボに書く P（終わったら元に戻す）。旋回は 16 に下げると、進んでは止まる動きが減る。
# 2026-10-13：待機の場所の間を動かして比べた。P を書かない（工場出荷の 32）と、皿の側へ回るときに速さのむらが
# 0.28、止まりかけが 3 回。この値を書くと 0.11、0 回。逆向きは、どちらでも 0.07
STREAM_GAINS = {1: 16, 2: 64, 3: 64, 4: 32}
STREAM_MAX_STEP = 6  # 1 刻みで動かす量の上限[カウント]。0.02 秒ごとなら 300 カウント/秒


def smooth_path(start: dict[int, int], goal: dict[int, int],
                max_step: int = STREAM_MAX_STEP) -> list[dict[int, int]]:
    """start から goal へ、全関節が同時に動き出して同時に着く姿勢の列。

    進み方は、止まった状態からなめらかに加速し、なめらかに止まる形（コサインの S 字）。
    関節の空間でまっすぐ進むので、check_path が検査する経路と同じ所を通る。
    いちばん大きく動く関節でも、1 刻みが max_step を超えないように刻み数を決める。
    """
    goal = {**start, **goal}
    furthest = max(abs(goal[sid] - start[sid]) for sid in start)
    steps = max(2, math.ceil(furthest * math.pi / 2 / max_step))  # S 字のいちばん速い所は、平均の π/2 倍
    points = []
    for k in range(1, steps + 1):
        share = (1 - math.cos(math.pi * k / steps)) / 2
        points.append({sid: round(start[sid] + (goal[sid] - start[sid]) * share) for sid in start})
    return points


def stream_to(goal: dict[int, int], floor: float = FLOOR_MM, settle_s: float = 0.3,
              max_step: int = STREAM_MAX_STEP, extra=()) -> None:
    """今の姿勢から goal へ、検査を通してから、なめらかに動かす。通らなければ動かさずに止まる。

    max_step は、1 刻み（STREAM_DT 秒）で動かす量の上限。大きくすると速くなる。
    extra は、check_path の extra（腕のまわりの物のほかに、離れていたい物）。

    1 関節ずつ動かす方式（main）や、関節ごとに「ここへ行け」と命じる方式（pose_to.py）は、
    関節が別々に着くので、先端が折れ線のように動く。こちらは全関節を同時に動かす。
    """
    start = read_raw()
    ok, problems, _ = check_path(start, goal, floor=floor, extra=extra)
    if not ok:
        raise SystemExit("経路の検査に通りません: " + "; ".join(problems))
    points = smooth_path(start, goal, max_step)
    points += [dict(points[-1]) for _ in range(max(1, round(settle_s / STREAM_DT)))]  # 着いた所で少し待つ
    local = Path("/tmp/so101_stream_to.json")
    local.write_text(json.dumps({"points": [{str(k): v for k, v in point.items()} for point in points],
                                 "sample": [len(points) - 1], "log": False,
                                 "gains": {str(k): v for k, v in STREAM_GAINS.items()}}))
    send_to_pi(local, "stream_to_points.json")
    done = subprocess.run(
        pi(f"~/so101-venv/bin/python ~/trajectory.py ~/stream_to_points.json {STREAM_DT} 0 254"),
        capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(done.stdout.strip() or done.stderr.strip() or "流す動きが途中で止まりました")


def hold_all() -> dict:
    """全関節を、いまいる場所で保持する。動かないが、経路検査の前提をここで成立させる。"""
    out = subprocess.run(
        pi("~/so101-venv/bin/python ~/hold.py"), capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


def read_raw() -> dict[int, int]:
    out = subprocess.run(
        pi("~/so101-venv/bin/python ~/read_pose.py"), capture_output=True, text=True, check=True
    )
    return {int(k): v for k, v in json.loads(out.stdout).items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint", type=int, action="append", required=True, help="動かす関節の ID")
    parser.add_argument("--to", type=int, action="append", required=True, help="目標の生値")
    parser.add_argument("--run", action="store_true", help="実際に動かす（既定は確認のみ）")
    parser.add_argument("--floor", type=float, default=FLOOR_MM,
                        help="先端の最低高さ[mm]。下げるのは、物をつかむなど必要なときだけ")
    args = parser.parse_args()

    goal = dict(zip(args.joint, args.to, strict=True))
    if args.run:
        held = hold_all()
        drift = {i: v["moved"] for i, v in held.items() if v.get("moved")}
        print("全関節を保持しました" + (f"（保持時のずれ {drift} カウント）" if drift else ""))
    start = read_raw()

    ok, problems, lowest = check_path(start, goal, args.floor)
    print("現在:", {k: start[k] for k in goal})
    print("目標:", goal)
    print(f"経路中の先端の最低高さ: {lowest:.0f} mm（下限 {args.floor:.0f} mm）")

    if not ok:
        print("\n検査に通りませんでした。実行しません:")
        for problem in problems:
            print("  -", problem)
        raise SystemExit(1)

    travel = max(abs(goal[i] - start[i]) for i in goal)
    print(f"検査: 合格   最大移動量 {travel} カウント（{travel * 360 / 4096:.1f}度）"
          f"  想定時間 {travel * 360 / 4096 / SPEED_DEG_S:.1f}秒")

    if not args.run:
        print("\n確認のみです。実行するには --run を付けてください")
        print("（--run のときは、動かす前に全関節を保持します。検査はその前提で行っています）")
        return

    for servo_id, target in goal.items():
        limit = TORQUE_LIMITS.get(servo_id)
        command = f"~/so101-venv/bin/python ~/move_to.py {servo_id} {target}"
        if limit:
            command += f" --torque {limit}"
        result = subprocess.run(pi(command), capture_output=True, text=True)
        print(result.stdout.strip() or result.stderr.strip())


if __name__ == "__main__":
    main()
