"""旋回（ID=1）のずれが、腕の重心の前後位置で説明できるかを見る。

旋回軸は鉛直なので、本来は重力が旋回軸の周りにトルクを生まない。
それでも姿勢によって旋回のずれ方が違う（2026-09-28）。その原因の候補を、静止時のデータで比べる。

    python scripts/pan_offset.py


仮説1（台の傾き）: 旋回軸がわずかに傾いていれば、重力が旋回軸の周りにトルクを生み、
    その向きは重心が前か後ろかで反転する → 系統ずれ（符号つき）が重心の前後位置に比例する
仮説2（軸受けの荷重）: 重心が軸から遠いほど軸受けに転倒モーメントがかかり、摩擦が増える
    → ヒステリシスが重心の水平距離に比例する
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from arm import PAN_AXIS_X, build_model  # noqa: E402
from fit_gravity_model import load  # noqa: E402
from repeatability import POSES  # noqa: E402
from safe_move import raw_to_angles  # noqa: E402

m = build_model()
d = mujoco.MjData(m)
shoulder = m.body("shoulder").id
mass = float(m.body_subtreemass[shoulder])

rows = {p["pose"]: p for p in load() if not p["compensated"] and p["joint"] == 1}
print(f"旋回とともに回る部分の質量 {mass * 1000:.0f} g\n")
print(f"{'姿勢':<4}{'重心の前後[mm]':>14}{'水平距離[mm]':>13}{'系統ずれ':>9}{'ヒステリシス':>11}{'σ':>6}")
xs, rs, sys_, hys = [], [], [], []
for key, pose in POSES.items():
    for name, angle in raw_to_angles(pose["raw"]).items():
        d.qpos[m.joint(name).qposadr] = math.radians(angle)
    mujoco.mj_forward(m, d)
    com = d.subtree_com[shoulder] * 1000
    x = com[0] - PAN_AXIS_X
    r = math.hypot(x, com[1])
    p = rows[key]
    xs.append(x)
    rs.append(r)
    sys_.append(p["systematic"])
    hys.append(abs(p["hysteresis"]))
    print(f"{key:<4}{x:14.1f}{r:13.1f}{p['systematic']:9.1f}{abs(p['hysteresis']):11.1f}{p['spread']:6.1f}")

print(f"\n仮説1: 系統ずれ と 重心の前後位置 の相関係数 {np.corrcoef(xs, sys_)[0, 1]:+.2f}")
print(f"仮説2: ヒステリシス と 重心の水平距離 の相関係数 {np.corrcoef(rs, hys)[0, 1]:+.2f}")
slope = np.polyfit(xs, sys_, 1)
print(f"\n系統ずれ ≒ {slope[0]:+.3f} × 重心の前後[mm] {slope[1]:+.1f}")
