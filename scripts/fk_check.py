"""関節角度 → 先端位置（順運動学）を、公式 MuJoCo モデルで計算する。

手で導いた式の検算に使う。自分の式で計算した先端位置と、
このスクリプトの出力が一致すれば、式は正しい。

使い方:
    python scripts/fk_check.py                      # 全関節 0°
    python scripts/fk_check.py 0 -11 37 64 0        # 角度[deg]を5つ指定

座標系:
    原点   = アーム台の底面の中心付近（モデルの base 原点）
    x      = アームの正面方向
    z      = 上方向
    机の面 = z = -2.4 mm（台の底が机に接する高さ）
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "so101" / "so101_new_calib.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
TABLE_Z_MM = -2.4  # 台の底面 = 机の面
PAN_AXIS_X_MM = 38.8  # 旋回軸の位置（base 原点から前方）


def forward_kinematics(angles_deg: list[float]) -> dict[str, float]:
    """関節角度[deg]から先端位置[mm]と工具の向きを返す。"""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    for name, angle in zip(JOINTS, angles_deg, strict=True):
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    mujoco.mj_kinematics(model, data)

    tip = data.site("gripperframe").xpos * 1000.0
    # グリッパの手前方向（工具が伸びる向き）= gripper ボディの -z 軸
    gripper_z = data.body("gripper").xmat.reshape(3, 3)[:, 2]
    approach = -gripper_z

    return {
        "x": tip[0],
        "y": tip[1],
        "z": tip[2],
        "height": tip[2] - TABLE_Z_MM,
        "r": math.hypot(tip[0] - PAN_AXIS_X_MM, tip[1]),
        # 真下からの角度（向きの符号は持たない）。検算なので、確かめられる側の
        # scripts/arm.py（tool_pitch）は使わない
        "pitch": math.degrees(math.atan2(math.hypot(approach[0], approach[1]), -approach[2])),
    }


def main() -> None:
    args = sys.argv[1:]
    angles = [float(a) for a in args] if args else [0.0] * 5
    if len(angles) != 5:
        raise SystemExit(
            "角度は5つ指定してください: "
            "shoulder_pan shoulder_lift elbow_flex wrist_flex wrist_roll"
        )

    result = forward_kinematics(angles)

    print("関節角度[deg]:", dict(zip(JOINTS, angles, strict=True)))
    print(f"先端位置   x = {result['x']:8.2f} mm   y = {result['y']:8.2f} mm   z = {result['z']:8.2f} mm")
    print(f"机からの高さ  {result['height']:8.2f} mm")
    print(f"旋回軸からの水平距離 r = {result['r']:8.2f} mm")
    print(f"工具の傾き（0°=真下, 90°=水平）  {result['pitch']:6.2f}°")


if __name__ == "__main__":
    main()
