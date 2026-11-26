"""作業台のモデル（アーム＋机）と、数値で解く逆運動学。
机の上の 96 穴プレートは最初の課題の名残で、実物はなく、当たり判定もしない（形だけ）。

- 公式モデルに、机とプレートを足した状態を作る
- 先端の目標位置と工具の傾きから、関節角度を数値で求める

単位はすべて mm / deg。座標の原点はアーム台の底面中心付近（モデルの base 原点）。
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "so101" / "so101_new_calib.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]

TABLE_Z = -2.4  # 机の面の高さ
PAN_AXIS_X = 38.84  # 旋回軸の位置

# 96穴プレート（SLAS 規格）。長辺を左右方向に置く
PLATE_CENTER_X = PAN_AXIS_X + 190.0  # 旋回軸から 190 mm 前方
PLATE_LONG = 127.76
PLATE_SHORT = 85.48
PLATE_HEIGHT = 14.35
WELL_PITCH = 9.0
A1_OFFSET_LONG = 14.38  # 長辺の端から A1 の中心まで
A1_OFFSET_SHORT = 11.24


def well_position(row: int, col: int) -> tuple[float, float, float]:
    """A1 を (0, 0) としたときの、ウェル中心の座標[mm]と、プレート上面の高さ。"""
    y = -PLATE_LONG / 2 + A1_OFFSET_LONG + WELL_PITCH * col
    x = PLATE_CENTER_X - PLATE_SHORT / 2 + A1_OFFSET_SHORT + WELL_PITCH * row
    return x, y, TABLE_Z + PLATE_HEIGHT


GEOM_TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
              "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}


def build_model(extra=()) -> mujoco.MjModel:
    """公式モデルに机とプレートを足したモデルを返す。

    extra は、当たり判定を持たない形として足す物（scripts/safe_move.py の、腕のまわりの物）。それぞれ
    {"name", "type": "box" | "cylinder" | "capsule", "size", "pos" と "yaw"（度）か "fromto"}。長さは mm で、
    このモデルの座標（原点はアーム台の底面中心付近）。腕との距離は、使う側が mj_geomDistance で測る。
    """
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    world = spec.worldbody

    light = world.add_light()
    light.pos = [0.35, -0.35, 1.2]
    light.dir = [-0.25, 0.25, -1.0]
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL

    table = world.add_geom()
    table.name = "table"
    table.type = mujoco.mjtGeom.mjGEOM_BOX
    table.size = [0.45, 0.35, 0.005]
    table.pos = [0.15, 0.0, TABLE_Z / 1000 - 0.005]
    table.rgba = [0.82, 0.78, 0.70, 1.0]

    plate = world.add_body()
    plate.name = "plate"
    plate.pos = [PLATE_CENTER_X / 1000, 0.0, (TABLE_Z + PLATE_HEIGHT / 2) / 1000]
    geom = plate.add_geom()
    geom.name = "plate_geom"
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size = [PLATE_SHORT / 2000, PLATE_LONG / 2000, PLATE_HEIGHT / 2000]
    geom.rgba = [0.93, 0.93, 0.95, 1.0]
    geom.contype = 0
    geom.conaffinity = 0

    for item in extra:
        geom = world.add_geom()
        geom.name = item["name"]
        geom.type = GEOM_TYPES[item["type"]]
        geom.size = [value / 1000 for value in item["size"]] + [0.0] * (3 - len(item["size"]))
        if "fromto" in item:
            geom.fromto = [value / 1000 for value in item["fromto"]]
        else:
            geom.pos = [value / 1000 for value in item["pos"]]
            half = math.radians(item.get("yaw", 0.0)) / 2
            geom.quat = [math.cos(half), 0.0, 0.0, math.sin(half)]
        geom.contype = 0
        geom.conaffinity = 0

    return spec.compile()


def tip_state(model: mujoco.MjModel, data: mujoco.MjData, angles_deg) -> tuple[np.ndarray, np.ndarray]:
    """関節角度[deg]を入れて、先端位置[mm]と工具の向きベクトルを返す。"""
    for name, angle in zip(JOINTS, angles_deg, strict=True):
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    mujoco.mj_kinematics(model, data)
    tip = data.site("gripperframe").xpos * 1000.0
    return tip.copy(), _approach(data)


def _approach(data: mujoco.MjData) -> np.ndarray:
    """工具の向き（先端の向く向き）の単位ベクトル。gripper ボディの −z 軸。"""
    return -data.body("gripper").xmat.reshape(3, 3)[:, 2]


def _in_plane(approach: np.ndarray, lift_axis: np.ndarray) -> np.ndarray:
    """工具の向き approach を、腕の面の中の（外向きの成分, 下向きの成分）にしたもの（長さ 1）。

    lift_axis は肩の上下の軸（ワールド座標、水平）。外向きは「肩の上下の軸 × 上向き」
    ＝（軸の y, −軸の x, 0）を長さ 1 にしたもので、公式モデルでは旋回 0° のとき前（+x）になる。
    """
    level = math.hypot(lift_axis[0], lift_axis[1])
    outward = (lift_axis[1] * approach[0] - lift_axis[0] * approach[1]) / level
    return np.array([outward, -approach[2]])


def tool_pitch(model: mujoco.MjModel, data: mujoco.MjData, angles_deg) -> float:
    """関節角度[deg]（旋回・肩・肘・手首）のときの工具の傾き[deg]。真下が 0°、腕の外へ倒すと正、水平で 90°。

    旋回・肩・肘・手首の 4 関節では、工具の向きは腕の鉛直の面（肩の上下の軸に直角な面）の中でしか変わらない
    （手首のひねりは工具の軸のまわりの回転で、向きは変えない）。そこで、その面の中の外向きの成分と下向きの成分
    から角度を出す。data の姿勢は angles_deg に書き換わる。
    """
    _, approach = tip_state(model, data, angles_deg)
    outward, down = _in_plane(approach, data.xaxis[model.joint("shoulder_lift").id])
    return math.degrees(math.atan2(outward, down))


def solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_mm,
    start_deg=(0.0, -10.0, 35.0, 65.0),
    pitch_deg: float = 0.0,
) -> tuple[np.ndarray, float]:
    """先端を目標位置[mm]に置き、工具の傾き（tool_pitch）を pitch_deg にする関節角度[deg]を求める。

    pitch_deg は 0 で真下向き、正で先端を腕の外へ倒す（90 で水平）。手首のひねりは解かない（呼ぶ側が
    data.qpos に入れておく）。位置 3 つと傾き 1 つを、4 関節で合わせる。傾きは腕の面の中の向きで比べる
    （向きの水平の成分だけで比べると、工具が水平に近いとき上向きと下向きを区別できない。docs/decisions.md
    の 2026-11-09）。
    戻り値: (角度[deg] 4つ, 位置の残差[mm])。届かない狙いでは、位置と傾きの両方が少しずつ外れる。傾きが
    合ったかは tool_pitch で確かめる（棚の計画は、rack_plan が持ったチューブの傾きで確かめている）。
    """
    target = np.asarray(target_mm, dtype=float)
    limits_deg = np.array(
        [np.degrees(model.joint(name).range) for name in JOINTS]
    )  # 各関節の可動範囲
    want = math.radians(pitch_deg)
    goal = np.array([math.sin(want), math.cos(want)])  # 腕の面の中の工具の向きの狙い（外向き, 下向き）
    lift = model.joint("shoulder_lift").id

    def residual(angles_deg):
        tip, approach = tip_state(model, data, angles_deg)
        # 位置の誤差[mm] と、腕の面の中の工具の向きの誤差。向きは長さ 1 のベクトルの差で比べるので、
        # どの傾きでもなめらかで、ずれが小さいときは角度の差[rad]とほぼ同じ大きさになる（1 rad を 100 mm と
        # みなす重み）
        return np.concatenate([tip - target, 100.0 * (_in_plane(approach, data.xaxis[lift]) - goal)])

    result = least_squares(
        residual,
        x0=np.asarray(start_deg, dtype=float),
        bounds=(limits_deg[:, 0], limits_deg[:, 1]),
        xtol=1e-10,
        ftol=1e-10,
    )
    tip, _ = tip_state(model, data, result.x)
    return result.x, float(np.linalg.norm(tip - target))


def main() -> None:
    import sys

    args = [float(a) for a in sys.argv[1:]]
    model = build_model()
    data = mujoco.MjData(model)

    if len(args) == 3:
        target = args
    else:
        x, y, top = well_position(0, 0)
        target = [x, y, top + 5.0]
        print("目標を指定しなかったので、A1 の穴の上 5 mm を狙います")

    angles, error = solve_ik(model, data, target)
    tip, _ = tip_state(model, data, angles)
    pitch = tool_pitch(model, data, angles)

    print(f"目標   x={target[0]:7.2f}  y={target[1]:7.2f}  z={target[2]:7.2f} mm")
    print(f"結果   x={tip[0]:7.2f}  y={tip[1]:7.2f}  z={tip[2]:7.2f} mm   (ずれ {error:.4f} mm)")
    print(f"工具の傾き {pitch:.3f}°（0°が真下）")
    print("関節角度[deg]: " + "  ".join(f"{n}={a:7.2f}" for n, a in zip(JOINTS, angles, strict=True)))


if __name__ == "__main__":
    main()
