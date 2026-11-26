"""机に当てた記録（data/raw/touch_*_r*.csv）から、先端の高さのずれを説明する模型を比べる。

当たり始め（折れ線の当てはめ）の姿勢で、モデルが計算した爪の下端の高さ e を「ずれ」とする。
実物では爪は机の上にあるので、正しい模型なら e を説明できる。

比べる模型（どれも e に足し合わせる形）
  一定: c
  一定＋左右: c + b·y
  平面: c + a·x + b·y（机がアームから見て傾いている。旋回軸の傾きも、この形に出る）
  肩・肘: c + Δ2·∂z/∂q2 + Δ3·∂z/∂q3（関節の原点のずれ）
  平面＋肩・肘
1 点ずつ抜いて残りで当てはめ、抜いた点の予測の誤差（二乗平均）で比べる。点が少ないので、数字は目安。

    python scripts/fit_touch.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from touch_calib import GRIP_OPEN_MODEL_DEG, _scene, contact_points, jaw_bottom, raw_to_angles  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIRST_VALID = 2  # touch_20261001.csv（1回目）は測定として使えない（docs/estimates.md ㉓）


def lowest_xy(raw: dict[int, int]) -> tuple[float, float]:
    """固定側の爪のいちばん低い点の、机の上での位置[mm]。"""
    model, data = _scene()
    for name, angle in raw_to_angles(raw).items():
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    data.qpos[model.joint("gripper").qposadr] = math.radians(GRIP_OPEN_MODEL_DEG)
    mujoco.mj_kinematics(model, data)
    body = model.body("gripper").id
    best = None
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        world = data.geom_xpos[g] + model.mesh_vert[start:start + count] @ data.geom_xmat[g].reshape(3, 3).T
        i = int(world[:, 2].argmin())
        if best is None or world[i, 2] < best[2]:
            best = world[i] * 1000
    return float(best[0]), float(best[1])


def load_touches() -> list[dict]:
    touches = []
    for path in sorted((ROOT / "data" / "raw").glob("touch_*_r*.csv")):
        if int(path.stem.rsplit("_r", 1)[1]) < FIRST_VALID:
            continue
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        steps = [{"pos": {k[3:]: int(v) for k, v in r.items() if k.startswith("pos")},
                  "baseline_set": r["baseline_set"] == "True"} for r in rows]
        heights = [float(r["jaw_actual_mm"]) for r in rows]
        found = contact_points(steps, heights)
        k, _ = found["hinge"]
        pose = {int(j): v for j, v in steps[k]["pos"].items()}
        x, y = lowest_xy(pose)
        grad = {j: (jaw_bottom({**pose, j: pose[j] + 5}) - jaw_bottom({**pose, j: pose[j] - 5})) / 10
                for j in (2, 3)}
        touches.append({"file": path.name, "at": (float(rows[0]["forward"]), float(rows[0]["lateral"])),
                        "e": jaw_bottom(pose), "hinge": found["hinge"][1],
                        "elbow": found.get("elbow", (0, np.nan))[1],
                        "x": x, "y": y, "g2": grad[2], "g3": grad[3]})
    return touches


MODELS = {
    "一定": lambda t: [1.0],
    "一定＋左右": lambda t: [1.0, t["y"] / 100],
    "平面": lambda t: [1.0, t["x"] / 100, t["y"] / 100],
    "肩・肘": lambda t: [1.0, t["g2"], t["g3"]],
    "平面＋肩・肘": lambda t: [1.0, t["x"] / 100, t["y"] / 100, t["g2"], t["g3"]],
}


def main() -> None:
    touches = load_touches()
    print("記録                        場所(前,横)     e[mm]  肘で見た[mm]   x      y")
    for t in touches:
        print(f"{t['file']:27s} ({t['at'][0]:5.1f},{t['at'][1]:6.1f})  {t['e']:+6.2f}   {t['elbow']:+6.2f}"
              f"   {t['x']:5.0f}  {t['y']:+5.0f}")
    e = np.array([t["e"] for t in touches])
    print("\n模型          当てはめの残差  1点抜きの予測誤差 [mm]（二乗平均）  係数")
    for name, row in MODELS.items():
        design = np.array([row(t) for t in touches])
        coef, *_ = np.linalg.lstsq(design, e, rcond=None)
        fit_rms = float(np.sqrt(np.mean((design @ coef - e) ** 2)))
        errors = []
        for i in range(len(e)):
            keep = np.arange(len(e)) != i
            c, *_ = np.linalg.lstsq(design[keep], e[keep], rcond=None)
            errors.append(float(design[i] @ c - e[i]))
        loo = float(np.sqrt(np.mean(np.square(errors))))
        print(f"{name:12s}  {fit_rms:6.2f}          {loo:6.2f}                         {np.round(coef, 3)}")


if __name__ == "__main__":
    main()
