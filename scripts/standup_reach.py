"""寝ているチューブをつかんだあと、縦に起こせる場所を、モデルで調べる（シミュレーションだけ。実機は動かさない）。

つかんだときのチューブの軸は、爪の回る軸と同じ向き（グリッパ本体の y 軸、腕から見て左右）。
手首を曲げても、チューブは自分の軸の周りに回るだけで起きない。そこで、
1. 持ち上げてから手首を 90° ひねり（wrist_roll）、チューブの軸を前後向きにする
2. 工具を前へ 90° 倒す（solve_ik の pitch_deg=90）。チューブは縦になり、腕の付け根の側の端が下に来る。
   後ろへ倒す（pitch_deg=-90）と、外側の端が下に来る
旋回軸から前へ r、高さ z に先端（gripperframe）を置き、この姿勢が解けるか、関節の端から余裕があるか、
チューブや腕が机・腕自身に当たらないかを、格子の各点で見る。チューブの中心は先端に置く
（2026-10-08 に机から拾ったとき、チューブの中心は先端とほぼ同じ高さだった）。

    python scripts/standup_reach.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm import JOINTS, MODEL_PATH, PAN_AXIS_X, TABLE_Z, solve_ik  # noqa: E402

TUBE_RADIUS, TUBE_HALF = 15.0, 57.5  # 50 mL（外径 30 mm、長さ 115 mm）
# 関節の可動範囲は、モデルの値ではなく、実機で測った範囲から安全検査の余裕（100 カウント）を引いたものを使う
# （real_limits）。モデルの肘は ±96.8° だが、実機の肘は +90.8° で部品が当たり、
# 余裕を引くと +82° までしか使えない（2026-10-08 に、モデルの範囲で調べた結果が甘かったとわかった）
LIMIT_MARGIN_DEG = 0.5  # 解がちょうど端に張り付いたものを除く
# 姿勢の残差の上限。手首をひねると、モデルの先端の点が回る軸から約 1 mm 外れているため、1 mm ほどは必ず残る。
# 置く位置の誤差はカメラで直すので、起こせるかどうかを見るには 3 mm で足りる
RESIDUAL_MM = 3.0
TABLE_CLEAR_MM = 5.0  # チューブの下端と机のすき間の下限
RADII = range(120, 301, 20)  # r ≤ 300 mm は作業の決まり（2026-09-19）
HEIGHTS = range(60, 181, 10)


def build(offset_mm: float = 0.0) -> mujoco.MjModel:
    """公式モデルに机と、爪の間のチューブを足す。

    offset_mm だけ、チューブの中心を軸の向き（グリッパ本体の y）にずらす。端に近い所をつかんだ場合。
    """
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    table = spec.worldbody.add_geom()
    table.name, table.type = "table", mujoco.mjtGeom.mjGEOM_BOX
    table.size, table.pos = [0.45, 0.35, 0.005], [0.15, 0.0, TABLE_Z / 1000 - 0.005]
    gripper = spec.body("gripper")
    site = next(s for s in gripper.sites if s.name == "gripperframe")
    tube = gripper.add_geom()
    tube.name, tube.type = "tube", mujoco.mjtGeom.mjGEOM_CYLINDER
    tube.size = [TUBE_RADIUS / 1000, TUBE_HALF / 1000, 0]
    tube.pos = [site.pos[0], site.pos[1] + offset_mm / 1000, site.pos[2]]
    tube.quat = [math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0]  # 円柱の軸（z）を本体の y 軸へ
    model = spec.compile()
    real_limits(model)
    return model


def real_limits(model: mujoco.MjModel) -> None:
    """モデルの関節の可動範囲を、実機で測った範囲から安全検査の余裕を引いたものに置き換える。"""
    from safe_move import MAPPING, MARGIN, RANGES

    step = MAPPING["deg_per_count"]
    for key, entry in MAPPING["joints"].items():
        if entry["model"] == "gripper":
            continue
        ends = [(RANGES[key][side] + shift - entry["raw_center"]) * step * entry["sign"]
                for side, shift in (("min", MARGIN), ("max", -MARGIN))]
        model.jnt_range[model.joint(entry["model"]).id] = np.radians(sorted(ends))


def pose(model, data, angles_deg, roll_deg: float) -> None:
    for name, angle in zip(JOINTS, angles_deg, strict=True):
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    data.qpos[model.joint("wrist_roll").qposadr] = math.radians(roll_deg)
    data.qpos[model.joint("gripper").qposadr] = math.radians(5.0)  # チューブを挟んだ開き（およそ）
    mujoco.mj_forward(model, data)


def problems(model, data, angles_deg, roll_deg: float, vertical: bool = True) -> list[str]:
    """関節の余裕、チューブの向きと下端、当たりを調べ、問題の一覧を返す。

    vertical=False なら、チューブが縦かどうかは見ない（起こしていく途中）。
    """
    found = []
    for name, angle in [*zip(JOINTS, angles_deg, strict=True), ("wrist_roll", roll_deg)]:
        low, high = np.degrees(model.joint(name).range)
        if not low + LIMIT_MARGIN_DEG <= angle <= high - LIMIT_MARGIN_DEG:
            found.append(f"{name} {angle:.0f}° が端に近い")
    tube = model.geom("tube").id
    axis = data.geom_xmat[tube].reshape(3, 3)[:, 2]
    if vertical and abs(axis[2]) < 0.99:
        found.append(f"チューブが縦でない（傾き {math.degrees(math.acos(min(1, abs(axis[2])))):.0f}°）")
    tilt = math.sqrt(1 - axis[2] ** 2)
    bottom = data.geom_xpos[tube][2] * 1000 - TUBE_HALF * abs(axis[2]) - TUBE_RADIUS * tilt
    if bottom - TABLE_Z < TABLE_CLEAR_MM:
        found.append(f"チューブの下端が机から {bottom - TABLE_Z:.0f} mm")
    holding = {model.body("gripper").id, model.body("moving_jaw_so101_v1").id}
    for c in data.contact[: data.ncon]:
        pair = {c.geom1, c.geom2}
        bodies = {model.geom_bodyid[g] for g in pair}
        if tube in pair and bodies <= holding | {model.geom_bodyid[tube]}:
            continue  # 爪とチューブが触れるのは当たり前
        names = sorted(model.geom(g).name or model.body(model.geom_bodyid[g]).name for g in pair)
        if "table" in names or tube in pair:
            found.append("当たる: " + " と ".join(names))
    return found


CODES = (("届かない", "届"), ("端に近い", "端"), ("縦でない", "傾"), ("下端が机", "机"), ("当たる", "当"))


def code(reason: str) -> str:
    return next((c for key, c in CODES if key in reason), "?")


def main() -> None:
    model = build()
    data = mujoco.MjData(model)
    print(f"チューブ 直径 {2 * TUBE_RADIUS:.0f} mm、長さ {2 * TUBE_HALF:.0f} mm。"
          "手首を 90° ひねってから、工具を 90° 倒す")
    print("○ = 縦に起こせる。届 = 姿勢が解けない、端 = 関節が端に近い、傾 = チューブが縦にならない、")
    print("机 = チューブの下端が机に近い、当 = チューブか腕がどこかに当たる。"
          "z は先端の高さ（チューブの下端は z − 57.5 mm）")
    seen = {}
    # 前へ倒すと腕の付け根の側の端が、後ろへ倒すと外側の端が下に来る。
    # ひねる向き（±90°）は左右対称だった（2026-10-08）ので +90° だけ見る
    for roll, pitch in ((90.0, 90.0), (90.0, -90.0)):
        side = "前（外向き）" if pitch > 0 else "後ろ（付け根向き）"
        print(f"\n工具を{side}へ倒す   z = " + " ".join(f"{z:>3d}" for z in HEIGHTS))
        for r in RADII:
            cells = []
            for z in HEIGHTS:
                data.qpos[model.joint("wrist_roll").qposadr] = math.radians(roll)  # ひねってから倒す
                angles, err = solve_ik(model, data, [PAN_AXIS_X + r, 0.0, TABLE_Z + z], pitch_deg=pitch)
                pose(model, data, angles, roll)
                found = (problems(model, data, angles, roll) if err < RESIDUAL_MM
                         else [f"届かない（残差 {err:.1f} mm）"])
                cells.append(code(found[0]) if found else "○")
                for reason in found:
                    seen.setdefault(code(reason), reason)
            print(f"  r = {r:3d} mm             " + " ".join(f"{c:>2s}" for c in cells))
    print("\n理由の例:")
    for c, reason in seen.items():
        print(f"  {c}: {reason}")


if __name__ == "__main__":
    main()
