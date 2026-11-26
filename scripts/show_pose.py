"""生値を受け取り、モデル上の角度と先端位置を出す。必要なら絵も描く。PC で動かす。

    ssh pi '~/so101-venv/bin/python ~/read_pose.py' | .venv/bin/python scripts/show_pose.py
    ... | .venv/bin/python scripts/show_pose.py --render reports/now_pose.png
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm import build_model  # noqa: E402

MAPPING = Path(__file__).resolve().parents[1] / "data" / "raw" / "angle_mapping_20261023.json"


def to_angles(raw: dict) -> dict[str, float]:
    """生値[0-4095] → モデルの関節角度[deg]。"""
    mapping = json.loads(MAPPING.read_text())
    step = mapping["deg_per_count"]
    angles = {}
    for key, entry in mapping["joints"].items():
        if key in raw or int(key) in raw:
            value = raw.get(key, raw.get(int(key)))
            angles[entry["model"]] = (value - entry["raw_center"]) * step * entry["sign"]
    return angles


def main() -> None:
    raw = json.loads(sys.stdin.read())
    angles = to_angles(raw)

    model = build_model()
    data = mujoco.MjData(model)
    for name, angle in angles.items():
        if name == "gripper":
            continue
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    mujoco.mj_kinematics(model, data)
    tip = data.site("gripperframe").xpos * 1000

    for name, angle in angles.items():
        print(f"  {name:15s} {angle:+7.1f}°")
    print(f"先端  x={tip[0]:7.1f}  y={tip[1]:7.1f}  z={tip[2]:7.1f} mm   机から {tip[2] + 2.4:.1f} mm")

    if "--render" in sys.argv:
        from PIL import Image

        out = Path(sys.argv[sys.argv.index("--render") + 1])
        renderer = mujoco.Renderer(model, height=480, width=640)
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, camera)
        camera.distance, camera.azimuth, camera.elevation = 0.75, 135, -20
        camera.lookat[:] = [0.15, 0, 0.12]
        renderer.update_scene(data, camera)
        out.parent.mkdir(exist_ok=True)
        Image.fromarray(renderer.render()).save(out)
        print(f"絵を書きました: {out}")


if __name__ == "__main__":
    main()
