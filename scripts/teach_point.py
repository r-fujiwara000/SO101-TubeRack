"""トルクを切った腕を人が手で持って、固定側の爪の先を目印（棚の穴の中心など）に当て、その位置を読んで残す。

カメラを通さずに、腕の座標で見た目印の位置を知るため（ティーチング）。関節の読みからモデルで計算した、
固定側の爪のいちばん低い点を、目印の位置とする。工具を傾けて当ててもよい（いちばん低い点を使うので）。
人が目で合わせるので、合わせの精度は 1〜2 mm と見込む（穴の直径 29 mm に対して、真ん中を目で見る）。

1 点ずつ data/raw/teach_日付.csv に足していく。トルクを切る・入れるのは ~/hold.py（Pi）で、このスクリプトは
読むだけ（腕は動かさない）。

    python scripts/teach_point.py 穴5          # 今の姿勢を「穴5」として残す
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from arm import PAN_AXIS_X, TABLE_Z  # noqa: E402
from repeatability import _scene  # noqa: E402
from safe_move import raw_to_angles, read_raw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("measured_at", "label", "raw1", "raw2", "raw3", "raw4", "raw5", "raw6", "forward", "left", "height")


def jaw_tip(raw: dict[int, int], model=None, data=None) -> tuple[float, float, float]:
    """固定側の爪（gripper の部品）のいちばん低い点。腕の座標（旋回軸から前、左）と、机からの高さ[mm]。"""
    if model is None:
        model, data = _scene()
    for name, angle in raw_to_angles(raw).items():
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    mujoco.mj_kinematics(model, data)
    body = model.body("gripper").id
    lowest = None
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        world = data.geom_xpos[g] + model.mesh_vert[start:start + count] @ data.geom_xmat[g].reshape(3, 3).T
        point = world[int(world[:, 2].argmin())]
        if lowest is None or point[2] < lowest[2]:
            lowest = point
    x, y, z = np.asarray(lowest) * 1000
    return float(x - PAN_AXIS_X), float(y), float(z - TABLE_Z)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("label", help="目印の名前（例 穴5）")
    args = parser.parse_args()
    raw = read_raw()
    forward, left, height = jaw_tip(raw)
    now = datetime.now()
    path = ROOT / "data" / "raw" / f"teach_{now:%Y%m%d}.csv"
    fresh = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if fresh:
            writer.writeheader()
        writer.writerow({"measured_at": now.isoformat(timespec="seconds"), "label": args.label,
                         **{f"raw{sid}": raw.get(sid, "") for sid in range(1, 7)},
                         "forward": round(forward, 1), "left": round(left, 1), "height": round(height, 1)})
    print(f"{args.label}：爪の先 前 {forward:.1f} 左 {left:.1f} mm、高さ {height:.1f} mm"
          f"（旋回軸から {math.hypot(forward, left):.0f} mm）。書きました: {path}")


if __name__ == "__main__":
    main()
