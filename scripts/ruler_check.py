"""直尺で爪先の位置を測るための姿勢へ運び、二つの角度の対応それぞれで、爪先がどこにあるはずかを出す。

工具を真下に向け、爪先が今の対応で机から 70 mm 上になる姿勢（旋回軸から前へ 190 mm）。
測るのは、固定側の爪のいちばん下の点の、台の前の端からの前方距離と、机からの高さ（docs/estimates.md ㉕）。
運ぶのは scripts/safe_move.py と同じ検査（先端の下限 60 mm）を 1 関節ずつ通した順番。

    python scripts/ruler_check.py          確認だけ
    python scripts/ruler_check.py --run    運んで、読んだ姿勢で予測を出す
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm import PAN_AXIS_X, TABLE_Z, build_model, solve_ik  # noqa: E402
from safe_move import (  # noqa: E402
    FLOOR_MM,
    MAPPING,
    TORQUE_LIMITS,
    check_path,
    hold_all,
    inspect,
    raw_to_angles,
    read_raw,
)
from touch_calib import GRIP_OPEN_MODEL_DEG, GRIP_OPEN_RAW  # noqa: E402

ELBOW_SHIFT = -60  # 補正前の対応で読むときの肘のずれ[カウント]。2026-10-03 から対応に +60 を入れた
STEP = MAPPING["deg_per_count"]
CENTER = {int(k): v["raw_center"] for k, v in MAPPING["joints"].items()}


def measure_pose() -> dict[int, int]:
    model = build_model()
    angles, _ = solve_ik(model, mujoco.MjData(model), [PAN_AXIS_X + 190, 0, TABLE_Z + 70])
    raw = {sid: round(CENTER[sid] + a / STEP) for sid, a in zip((1, 2, 3, 4), angles, strict=True)}
    return {**raw, 5: round(CENTER[5]), 6: GRIP_OPEN_RAW}


def base_front() -> float:
    """台の前の端（底面付近で base のいちばん前）の x[mm]。"""
    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    front = -1e9
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != model.body("base").id or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        rotation = data.geom_xmat[g].reshape(3, 3).T
        world = (data.geom_xpos[g] + model.mesh_vert[start:start + count] @ rotation) * 1000
        low = world[world[:, 2] < TABLE_Z + 3]
        if len(low):
            front = max(front, float(low[:, 0].max()))
    return front


def jaw_tip(raw: dict[int, int], elbow_shift: float = 0.0):
    """固定側の爪のいちばん下の点[mm]。elbow_shift で肘の原点をずらして読む。"""
    model = build_model()
    data = mujoco.MjData(model)
    entry = MAPPING["joints"]["3"]
    original = entry["raw_center"]
    entry["raw_center"] = original + elbow_shift
    try:
        angles = raw_to_angles(raw)
    finally:
        entry["raw_center"] = original
    for name, angle in angles.items():
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    data.qpos[model.joint("gripper").qposadr] = math.radians(GRIP_OPEN_MODEL_DEG)
    mujoco.mj_kinematics(model, data)
    best, body = None, model.body("gripper").id
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        rotation = data.geom_xmat[g].reshape(3, 3).T
        world = (data.geom_xpos[g] + model.mesh_vert[start:start + count] @ rotation) * 1000
        i = int(world[:, 2].argmin())
        if best is None or world[i, 2] < best[2]:
            best = world[i]
    return best


def plan(start: dict[int, int], goal: dict[int, int]) -> list[tuple[int, int]]:
    """1 関節ずつ、検査を通る順番を探す。先端が下限より下にいるときは、まず肩だけを上げて下限の上に出る。"""
    lift = []
    model = build_model()
    height, _ = inspect(model, mujoco.MjData(model), start)
    if height < FLOOR_MM:
        for k in range(20, 801, 20):  # 肩はカウントを減らすと上がる
            ok, _, _ = check_path(start, {2: start[2] - k}, floor=FLOOR_MM)
            if ok:
                lift = [(2, start[2] - k)]
                start = {**start, 2: start[2] - k}
                break
        else:
            raise SystemExit("肩を上げるだけでは、先端が下限の上に出ません")
    for order in ((2, 3, 4, 1, 5, 6), (3, 2, 4, 1, 5, 6), (2, 4, 3, 1, 5, 6), (4, 2, 3, 1, 5, 6)):
        moves, current = [], dict(start)
        for sid in order:
            if current[sid] == goal[sid]:
                continue
            ok, _, _ = check_path(current, {sid: goal[sid]}, floor=FLOOR_MM)
            if not ok:
                break
            moves.append((sid, goal[sid]))
            current = {**current, sid: goal[sid]}
        else:
            return lift + moves
    raise SystemExit("測る姿勢まで運べる順番が見つかりません")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    goal = measure_pose()
    moves = plan(read_raw(), goal)
    print(f"測る姿勢 {goal}、{len(moves)} 手 {moves}")
    if args.run:
        hold_all()
        for sid, target in moves:
            limit = TORQUE_LIMITS.get(sid, 300)
            command = f"~/so101-venv/bin/python ~/move_to.py {sid} {target} --torque {limit}"
            subprocess.run(["ssh", "pi", command], capture_output=True, text=True, check=True)
    raw = read_raw() if args.run else goal
    front = base_front()
    print(f"{'読んだ姿勢' if args.run else '指令どおりなら'} {raw}")
    for label, shift in (("今の対応", 0.0), ("補正前", ELBOW_SHIFT)):
        tip = jaw_tip(raw, shift)
        print(f"{label:8s}: 固定側の爪のいちばん下の点は、台の前の端から前へ {tip[0] - front:6.1f} mm、"
              f"横 {tip[1]:+5.1f} mm、机から {tip[2] - TABLE_Z:5.1f} mm")


if __name__ == "__main__":
    main()
