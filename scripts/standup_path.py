"""チューブを起こしていく途中と、穴に入れられる深さを、モデルで調べる（シミュレーションだけ）。

scripts/standup_reach.py の続き。手首を 90° ひねってチューブの軸を前後向きにしたあと、
1. 工具の傾き（0° = 真下、90° = 外向きに水平）ごとに、姿勢が作れる場所の地図を出す
2. つかんだ所から、傾きを 15° ずつ増やしながら近い格子点をたどり、起こし終わるまでの道筋を探す
3. 起こし終わった姿勢で、チューブの下端と、爪（チューブ以外）のいちばん低い所の高さを出す。
   穴の上面は爪より低くなければならないので、許せる穴の高さと、差し込める深さがわかる。
   チューブをつかむ所を、中心から上の端（蓋の側）へ 0・20・35 mm ずらした場合も見る
   （蓋の側をつかむと、チューブの中心はそのぶん爪より下に来て、深く差し込める）

    python scripts/standup_path.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm import PAN_AXIS_X, TABLE_Z, solve_ik  # noqa: E402
from standup_reach import RESIDUAL_MM, TUBE_HALF, build, code, pose, problems  # noqa: E402

ROLL = 90.0
PITCHES = range(0, 91, 15)
RADII = range(160, 301, 20)
HEIGHTS = range(60, 181, 20)
START = (180, 60)  # つかんで持ち上げた所（旋回軸から前へ 180 mm、先端の高さ 60 mm 前後）
HOLE_CLEAR_MM = 3.0  # 爪と穴の上面のすき間の下限
OFFSETS = (0.0, 20.0, 35.0)


def solve(model, data, r: float, z: float, pitch: float, vertical: bool):
    data.qpos[model.joint("wrist_roll").qposadr] = math.radians(ROLL)
    angles, err = solve_ik(model, data, [PAN_AXIS_X + r, 0.0, TABLE_Z + z], pitch_deg=pitch)
    pose(model, data, angles, ROLL)
    if err >= RESIDUAL_MM:
        return angles, [f"届かない（残差 {err:.1f} mm）"]
    return angles, problems(model, data, angles, ROLL, vertical=vertical)


def lowest(model, data, bodies: tuple[str, ...]) -> float:
    """指定した部位のメッシュ（チューブは除く）の、机からのいちばん低い所[mm]。"""
    ids = {model.body(name).id for name in bodies}
    low = 1e9
    for g in range(model.ngeom):
        if model.geom_bodyid[g] not in ids:
            continue
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        world = data.geom_xpos[g] + model.mesh_vert[start:start + count] @ data.geom_xmat[g].reshape(3, 3).T
        low = min(low, float(world[:, 2].min()))
    return low * 1000 - TABLE_Z


def tube_bottom(model, data) -> float:
    tube = model.geom("tube").id
    axis = data.geom_xmat[tube].reshape(3, 3)[:, 2]
    tilt = math.sqrt(max(0.0, 1 - axis[2] ** 2))
    return data.geom_xpos[tube][2] * 1000 - TUBE_HALF * abs(axis[2]) - 15.0 * tilt - TABLE_Z


def main() -> None:
    model = build()
    data = mujoco.MjData(model)

    print("1. 傾きごとの地図（手首は +90° ひねった後。○ = 作れる。記号は standup_reach.py と同じ）")
    feasible = {}
    for pitch in PITCHES:
        print(f"\n  傾き {pitch:2d}°        z = " + " ".join(f"{z:>3d}" for z in HEIGHTS))
        for r in RADII:
            cells = []
            for z in HEIGHTS:
                _, found = solve(model, data, r, z, pitch, vertical=pitch == 90)
                cells.append(code(found[0]) if found else "○")
                if not found:
                    feasible.setdefault(pitch, []).append((r, z))
            print(f"    r = {r:3d} mm        " + " ".join(f"{c:>2s}" for c in cells))

    print("\n2. つかんだ所から起こし終わるまでの道筋"
          "（傾きを 15° ずつ。各傾きで、前の点にいちばん近い作れる点）")
    here = START
    for pitch in PITCHES:
        cells = feasible.get(pitch, [])
        if not cells:
            print(f"  傾き {pitch:2d}°: 作れる点がない。ここで止まる")
            break
        here = min(cells, key=lambda c: math.dist(c, here))
        print(f"  傾き {pitch:2d}°: r = {here[0]} mm、z = {here[1]} mm")

    print("\n3. 起こし終わった姿勢で、許せる穴の高さと差し込める深さ"
          "（それぞれの r で、いちばん低く下ろせる z）")
    for offset in OFFSETS:
        # 蓋の側をつかむ ＝ チューブの中心を下へずらす。
        # どちらが下かは、起こし終わった姿勢での本体の y 軸の向きで決める
        probe = build()
        probe_data = mujoco.MjData(probe)
        solve(probe, probe_data, 280, 100, 90.0, vertical=True)
        up = 1.0 if probe_data.body("gripper").xmat.reshape(3, 3)[2, 1] > 0 else -1.0
        model = build(-up * offset)
        data = mujoco.MjData(model)
        print(f"\n  つかむ所を中心から蓋の側へ {offset:.0f} mm")
        for r in (240, 260, 280, 300):
            for z in range(60, 181, 5):
                _, found = solve(model, data, r, z, 90.0, vertical=True)
                if found:
                    continue
                jaw = lowest(model, data, ("gripper", "moving_jaw_so101_v1"))
                bottom = tube_bottom(model, data)
                hole = jaw - HOLE_CLEAR_MM
                print(f"    r = {r} mm：先端 z = {z} mm、チューブの下端 {bottom:5.1f} mm、"
                      f"爪の最下点 {jaw:5.1f} mm → 穴の上面は {hole:5.1f} mm まで、"
                      f"差し込める深さ {hole - bottom:5.1f} mm")
                break
            else:
                print(f"    r = {r} mm：起こせない")


if __name__ == "__main__":
    main()
