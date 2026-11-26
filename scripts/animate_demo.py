"""シミュレーション上で、狙った穴にアームを運ぶ様子を GIF にする。

実機を触る前に、姿勢が可動範囲に収まるか、届くかを目で確かめるためのもの。
    python scripts/animate_demo.py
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
from arm import JOINTS, build_model, solve_ik, tool_pitch, well_position  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "reports" / "ik_demo.gif"
FRAMES_PER_MOVE = 14


def waypoints() -> list[tuple[str, list[float]]]:
    """(説明, 先端の目標[mm]) の並び。A1 と D7 の2つの穴を狙う。"""
    a1_x, a1_y, top = well_position(0, 0)
    d7_x, d7_y, _ = well_position(3, 6)
    return [
        ("待機", [a1_x, 0.0, top + 60.0]),
        ("A1 の上", [a1_x, a1_y, top + 40.0]),
        ("A1 に入れる", [a1_x, a1_y, top + 4.0]),
        ("抜く", [a1_x, a1_y, top + 40.0]),
        ("D7 の上", [d7_x, d7_y, top + 40.0]),
        ("D7 に入れる", [d7_x, d7_y, top + 4.0]),
        ("抜く", [d7_x, d7_y, top + 40.0]),
        ("待機", [a1_x, 0.0, top + 60.0]),
    ]


def main() -> None:
    model = build_model()
    data = mujoco.MjData(model)

    poses = []
    start = (0.0, -10.0, 35.0, 65.0)
    for label, target in waypoints():
        angles, error = solve_ik(model, data, target, start_deg=start)
        pitch = tool_pitch(model, data, angles)
        joints = " ".join(f"{a:7.2f}" for a in angles)
        print(f"{label:12s} ずれ {error:6.3f} mm  傾き {pitch:5.2f}°  {joints}")
        poses.append(angles)
        start = angles

    renderer = mujoco.Renderer(model, height=480, width=640)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.distance, camera.azimuth, camera.elevation = 0.62, 132, -22
    camera.lookat[:] = [0.20, 0.0, 0.05]

    images = []
    for a, b in zip(poses[:-1], poses[1:], strict=True):
        for t in np.linspace(0.0, 1.0, FRAMES_PER_MOVE):
            angles = (1 - t) * np.asarray(a) + t * np.asarray(b)
            for name, angle in zip(JOINTS, angles, strict=True):
                data.qpos[model.joint(name).qposadr] = math.radians(angle)
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera)
            images.append(Image.fromarray(renderer.render()))

    OUT.parent.mkdir(exist_ok=True)
    images[0].save(OUT, save_all=True, append_images=images[1:], duration=55, loop=0)
    print(f"{len(images)} コマの GIF を書きました: {OUT}")
    sys.stdout.flush()
    os._exit(0)  # 描画ライブラリの後始末でエラーが出ることがあるため


if __name__ == "__main__":
    main()
