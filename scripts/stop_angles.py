"""関節を回したとき、モデルの部品どうしがどの角度で当たるかを計算する（PC だけで完結する）。

実機の可動域の端は、部品が当たって止まる位置（手で端まで回して測った、data/raw/joint_range_20260930.json）。
モデルで当たる角度と、実機の端の生値を突き合わせると、関節の原点のずれが出る。
両端それぞれから出るので、二つが揃うかで、この方法が使えるかも分かる。

部品の表面に点を打つ（間隔 SPACING_MM）。関節を回すと、動く側の点は軸の周りに円を描く。
止まっている側の点と、軸からの距離と軸方向の位置が CONTACT_MM 以内で揃っていれば、いつか当たる。
当たる角度は、二つの点の軸周りの角度の差。これを全部の組で求め、いちばん小さいものを当たりとする。
0° の時点ですでに EXCLUDE_MM 以内にある点（取り付け面など、回してもすべるだけの面）は除く。
軸から HORN_MM 以内の点も除く。モデルではホーンがサーボ本体の側に付いているが、実物では腕と一緒に回るため、
そのままだと偽の当たりが出る。
比べるのは、その関節がつなぐ二つの部位だけ（手先の部品が根元に当たる組は、測った時の他の関節の姿勢によるので外す）。
他の関節は 0° に置く。

    python scripts/stop_angles.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPACING_MM = 0.6
CONTACT_MM = 0.3
EXCLUDE_MM = 1.5
HORN_MM = 18.0  # 16 では肩・手首でホーンの縁が残った。18 と 20 で結果は同じ
JOINTS = {2: "shoulder_lift", 3: "elbow_flex", 4: "wrist_flex"}


def surface_points(model, geom: int, spacing: float) -> np.ndarray:
    """メッシュの表面に、面積に応じて点を打つ（geom の座標系、mm）。"""
    mesh = model.geom_dataid[geom]
    v0, f0 = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
    verts = model.mesh_vert[v0:v0 + model.mesh_vertnum[mesh]] * 1000
    faces = model.mesh_face[f0:f0 + model.mesh_facenum[mesh]]
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    counts = np.maximum(1, np.ceil(area / (spacing * spacing)).astype(int))
    rng = np.random.default_rng(0)
    idx = np.repeat(np.arange(len(faces)), counts)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return np.vstack([verts, a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])])


def subtree(model, root: int) -> set[int]:
    bodies = {root}
    for b in range(model.nbody):
        parent = b
        while parent != 0:
            if parent == root:
                bodies.add(b)
                break
            parent = model.body_parentid[parent]
    return bodies


def world(model, data, geom: int, local: np.ndarray) -> np.ndarray:
    return data.geom_xpos[geom] * 1000 + local @ data.geom_xmat[geom].reshape(3, 3).T


def cylindrical(points: np.ndarray, anchor: np.ndarray, axis: np.ndarray, e1: np.ndarray, e2: np.ndarray):
    """軸からの距離、軸方向の位置、軸周りの角度[deg]。"""
    v = points - anchor
    along = v @ axis
    radial = v - np.outer(along, axis)
    return np.linalg.norm(radial, axis=1), along, np.degrees(np.arctan2(radial @ e2, radial @ e1))


def stop_angles(model, joint: str) -> dict[int, tuple[float | None, str]]:
    """0° から負・正の向きに回したとき、最初に当たる角度[deg]と、当たる部品の組。"""
    data = mujoco.MjData(model)
    jid = model.joint(joint).id
    child = int(model.jnt_bodyid[jid])
    moving = {child}
    arm = {child, int(model.body_parentid[child])}
    seen, geoms = set(), []
    for g in range(model.ngeom):  # 見た目用と当たり用で同じメッシュが二つずつあるので、一つにする
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_bodyid[g] not in arm:
            continue
        key = (model.geom_bodyid[g], model.geom_dataid[g], tuple(np.round(model.geom_pos[g], 6)))
        if key not in seen:
            seen.add(key)
            geoms.append(g)
    names = {g: f"{model.body(model.geom_bodyid[g]).name}/{model.mesh(model.geom_dataid[g]).name}"
             for g in geoms}
    mujoco.mj_kinematics(model, data)
    pts, owner = {True: [], False: []}, {True: [], False: []}
    for g in geoms:
        side = bool(model.geom_bodyid[g] in moving)
        w = world(model, data, g, surface_points(model, g, SPACING_MM))
        pts[side].append(w)
        owner[side].append(np.full(len(w), g))
    fixed, fixed_owner = np.vstack(pts[False]), np.concatenate(owner[False])
    move, move_owner = np.vstack(pts[True]), np.concatenate(owner[True])
    dist, _ = cKDTree(fixed).query(move)
    move, move_owner = move[dist > EXCLUDE_MM], move_owner[dist > EXCLUDE_MM]

    axis = data.xaxis[jid] / np.linalg.norm(data.xaxis[jid])
    anchor = data.xanchor[jid] * 1000
    e1 = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    r_f, z_f, t_f = cylindrical(fixed, anchor, axis, e1, e2)
    r_m, z_m, t_m = cylindrical(move, anchor, axis, e1, e2)
    far_f, far_m = r_f > HORN_MM, r_m > HORN_MM
    r_f, z_f, t_f, fixed_owner = r_f[far_f], z_f[far_f], t_f[far_f], fixed_owner[far_f]
    r_m, z_m, t_m, move_owner = r_m[far_m], z_m[far_m], t_m[far_m], move_owner[far_m]
    tree = cKDTree(np.column_stack([r_f, z_f]))
    result = {}
    for direction in (-1, +1):
        best, pair = None, "当たらない"
        for i, nearby in enumerate(tree.query_ball_point(np.column_stack([r_m, z_m]), CONTACT_MM)):
            if not nearby:
                continue
            nearby = np.asarray(nearby)
            gap = np.mod(direction * (t_f[nearby] - t_m[i]), 360.0)  # 回す向きに、どれだけ回すと重なるか
            j = int(np.argmin(gap))
            if best is None or gap[j] < best:
                best, pair = float(gap[j]), f"{names[move_owner[i]]} と {names[fixed_owner[nearby[j]]]}"
        result[direction] = (None if best is None else direction * best, pair)
    return result


def main() -> None:
    model = build_model()
    # 可動域の真ん中を 0° とした対応と比べる。肘の補正はこの比較から出した
    # （補正後の対応と比べると、肘の差は 0 になる）
    mapping = json.loads((ROOT / "data" / "raw" / "angle_mapping_20260930.json").read_text())
    ranges = json.loads((ROOT / "data" / "raw" / "joint_range_20260930.json").read_text())["joints"]
    step = mapping["deg_per_count"]
    print("関節  端   モデルで当たる角度  実機の端（今の対応で角度）  差[deg]  差[カウント]  当たる部品")
    for sid, joint in JOINTS.items():
        entry = mapping["joints"][str(sid)]
        found = stop_angles(model, joint)
        for direction, end in ((-1, "min"), (+1, "max")):
            model_angle, pair = found[direction]
            real = (ranges[str(sid)][end] - entry["raw_center"]) * step * entry["sign"]
            if model_angle is None:
                print(f"ID={sid} {end}  当たらない")
                continue
            diff = real - model_angle
            print(f"ID={sid} {end}  {model_angle:+8.1f}            {real:+8.1f}                 {diff:+6.1f}"
                  f"   {diff / step:+6.0f}       {pair}")


if __name__ == "__main__":
    main()
