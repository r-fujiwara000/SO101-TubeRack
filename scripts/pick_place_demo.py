"""物をつかんで別の場所へ移す動作を、シミュレーションで作って確かめる。

実機を動かす前に、(1) 届くか (2) 関節が可動域に収まるか (3) 机やワークに当たらないか
を目と数字で確かめるためのもの。物理計算はしていない（運動学だけ）。

    python scripts/pick_place_demo.py
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm import MODEL_PATH, PAN_AXIS_X, TABLE_Z, solve_ik, tip_state  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "reports" / "pick_place.gif"
FRAMES = 16

# ワーク（つかむ物）。立てた角材を想定する
WORK = {"width": 25.0, "depth": 25.0, "height": 50.0}
PICK = (PAN_AXIS_X + 180.0, -70.0)  # つかむ場所（旋回軸から前方, 左右）
PLACE = (PAN_AXIS_X + 180.0, +70.0)  # 置く場所
GRASP_Z = TABLE_Z + 28.0  # つかむときの先端の高さ
# 運ぶときの高さ。この距離では、工具を真下に向けたまま上げられるのは机から 85 mm まで
# （手首の可動限界 ±95° で頭打ちになる）。余裕を見て 80 mm とする
CLEAR_Z = TABLE_Z + 80.0
OPEN_DEG, CLOSE_DEG = 60.0, 12.0  # グリッパの開き（モデルの角度）
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]


def build_scene() -> mujoco.MjModel:
    """アーム＋机＋ワーク。ワークは自由関節で持たせ、つかんだ後に動かせるようにする。"""
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    world = spec.worldbody

    for pos, direction in (([0.35, -0.45, 1.2], [-0.2, 0.3, -1.0]),
                           ([0.0, 0.45, 0.9], [0.3, -0.4, -1.0])):
        light = world.add_light()
        light.pos = pos
        light.dir = direction
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    spec.visual.headlight.ambient = [0.55, 0.55, 0.55]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]

    table = world.add_geom()
    table.name = "table"
    table.type = mujoco.mjtGeom.mjGEOM_BOX
    table.size = [0.45, 0.35, 0.005]
    table.pos = [0.15, 0.0, TABLE_Z / 1000 - 0.005]
    table.rgba = [0.82, 0.78, 0.70, 1.0]

    for name, (x, y), rgba in (("work", PICK, [0.78, 0.35, 0.30, 1.0]),
                               ("target", PLACE, [0.55, 0.62, 0.70, 0.35])):
        body = world.add_body()
        body.name = name
        body.pos = [x / 1000, y / 1000, (TABLE_Z + WORK["height"] / 2) / 1000]
        if name == "work":
            body.add_freejoint()
        geom = body.add_geom()
        geom.name = f"{name}_geom"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = [WORK["width"] / 2000, WORK["depth"] / 2000, WORK["height"] / 2000]
        geom.rgba = rgba
        geom.contype = 0  # 運動学だけの確認なので、当たり判定は自分で見る
        geom.conaffinity = 0
    return spec.compile()


def waypoints() -> list[tuple[str, tuple[float, float, float], float, bool]]:
    """(説明, 先端の目標[mm], グリッパの開き[deg], ワークを持っているか)。"""
    px, py = PICK
    tx, ty = PLACE
    return [
        ("待機", (px, 0.0, CLEAR_Z), OPEN_DEG, False),
        ("つかむ場所の上", (px, py, CLEAR_Z), OPEN_DEG, False),
        ("下ろす", (px, py, GRASP_Z), OPEN_DEG, False),
        ("つかむ", (px, py, GRASP_Z), CLOSE_DEG, False),
        ("持ち上げる", (px, py, CLEAR_Z), CLOSE_DEG, True),
        ("運ぶ", (tx, ty, CLEAR_Z), CLOSE_DEG, True),
        ("下ろす", (tx, ty, GRASP_Z), CLOSE_DEG, True),
        ("放す", (tx, ty, GRASP_Z), OPEN_DEG, True),
        ("退避", (tx, ty, CLEAR_Z), OPEN_DEG, False),
        ("待機", (px, 0.0, CLEAR_Z), OPEN_DEG, False),
    ]


def main() -> None:
    model = build_scene()
    data = mujoco.MjData(model)
    work_qpos = int(model.jnt_qposadr[model.body("work").jntadr[0]])  # 自由関節の位置の先頭

    poses, start = [], (0.0, -10.0, 35.0, 65.0)
    print(f"{'手順':<14}{'ずれ[mm]':>9}{'机から[mm]':>11}   関節角度[deg]")
    for label, target, grip, holding in waypoints():
        angles, error = solve_ik(model, data, list(target), start_deg=start)
        tip, _ = tip_state(model, data, angles)
        joints = " ".join(f"{a:7.2f}" for a in angles)
        print(f"{label:<14}{error:9.3f}{tip[2] - TABLE_Z:11.1f}   {joints}")
        poses.append((angles, grip, holding, label))
        start = angles

    renderer = mujoco.Renderer(model, height=480, width=640)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.distance, camera.azimuth, camera.elevation = 0.62, 118, -22
    camera.lookat[:] = [0.19, 0.0, 0.07]

    def park(where: tuple[float, float]) -> np.ndarray:
        """ワークを机の上の指定位置に置く。"""
        return np.array([where[0] / 1000, where[1] / 1000,
                         (TABLE_Z + WORK["height"] / 2) / 1000])

    images, lowest, table_hits, released = [], 1e9, [], False
    for (a, ga, holding_a, _), (b, gb, holding_b, label) in zip(poses[:-1], poses[1:], strict=True):
        if not holding_b and holding_a:
            released = True  # 放した直後の区間
        for t in np.linspace(0.0, 1.0, FRAMES):
            angles = (1 - t) * np.asarray(a) + t * np.asarray(b)
            for name, angle in zip(JOINTS, angles, strict=True):
                data.qpos[model.joint(name).qposadr] = math.radians(angle)
            data.qpos[model.joint("gripper").qposadr] = math.radians((1 - t) * ga + t * gb)
            mujoco.mj_kinematics(model, data)

            tip = data.site("gripperframe").xpos.copy()
            held = holding_a and holding_b
            data.qpos[work_qpos:work_qpos + 3] = (
                tip + np.array([0, 0, 0.012]) if held else park(PLACE if released else PICK))
            mujoco.mj_kinematics(model, data)

            height = tip[2] * 1000 - TABLE_Z
            lowest = min(lowest, height)
            mujoco.mj_collision(model, data)
            for i in range(data.ncon):
                names = [model.geom(g).name or "" for g in (data.contact[i].geom1, data.contact[i].geom2)]
                bodies = [model.body(model.geom_bodyid[g]).name
                          for g in (data.contact[i].geom1, data.contact[i].geom2)]
                if "table" in names and "base" not in bodies:
                    table_hits.append(f"{label}: {[b for b in bodies if b != 'world'][0]}")
            renderer.update_scene(data, camera)
            images.append(Image.fromarray(renderer.render()))

    print(f"\n経路中、先端の最低高さ {lowest:.1f} mm")
    print("机との干渉:", sorted(set(table_hits)) if table_hits else "なし")
    OUT.parent.mkdir(exist_ok=True)
    images[0].save(OUT, save_all=True, append_images=images[1:], duration=55, loop=0)
    print(f"{len(images)} コマの GIF を書きました: {OUT}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
