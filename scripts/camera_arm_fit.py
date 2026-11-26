"""真上のカメラを、腕のモデルの座標に合わせる（差し込む姿勢で撮った、持ったチューブの蓋の目印から）。

レンズ（焦点距離、中心、ゆがみ）は格子で求めた値のまま、カメラの位置と向きだけを、scripts/calib_held.py の
記録に合わせて解く。腕のモデルで、関節の読みから計算した蓋の点が、写った画素に重なるようにする（solvePnP）。
こうして合わせたカメラは、差し込む姿勢での腕のモデルのずれを、カメラの位置と向きに含んでいる
（2026-10-21：カメラは腕のモデルの座標で机から 580 mm、格子で測った本当の高さは 601 mm。
蓋のあたりで、腕のモデルは本当より約 21 mm 低い所に計算していることになる）。

これは、腕のモデルのずれを、カメラの位置と向き（6 つの量）だけで打ち消す近似。関節の原点などの物理の量を
合わせ直し、残りを学習で埋めるのは、別の解析（ここでは行わない）。

机の座標（格子で決めた）から腕のモデルの座標への変換も残す。カメラは物に触れていなくても時間とともに少し動く
ので、棚の穴を読むときは、机の目印からカメラを求め直し（camera_calib.repose）、この変換で腕の座標に直す
（scripts/pick_tube.py --locate-rack-fit）。

    python scripts/camera_arm_fit.py data/raw/calib_held_20261021_2228.csv
        → data/raw/camera_arm_日時.json（当てはめの残りと、1 点ずつ抜いて当てはめたときの予測の誤差も残す）
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
LENS_FILE = ROOT / "data" / "raw" / "camera_lens_20261021.json"


def _span(values: np.ndarray) -> list[float]:
    return [round(float(values.min()), 1), round(float(values.max()), 1)]


def coverage(rows: list[dict]) -> dict:
    """当てはめに使った止まる所の範囲：工具の先端の、旋回軸からの距離[mm]・机からの高さ[mm]・向き[°]
    （前から左へ）。この範囲の外では、合わせた変換は確かめられていない（使えば外挿になる）。"""
    forward = np.array([float(row["target_forward"]) for row in rows])
    left = np.array([float(row["target_left"]) for row in rows])
    height = np.array([float(row["height"]) for row in rows])
    return {"radius_mm": _span(np.hypot(forward, left)), "height_mm": _span(height),
            "bearing_deg": _span(np.degrees(np.arctan2(left, forward)))}


def cap_points(rows: list[dict], shift: float, model, data) -> np.ndarray:
    """記録の各行の関節の読みから、腕のモデルで計算した蓋の上の点（腕の座標 mm、N × 3）。"""
    import mujoco
    import pick_tube as pt
    from safe_move import raw_to_angles

    points = []
    for row in rows:
        raw = {k: int(row[f"raw{k}"]) for k in range(1, 7)}
        for name, angle in raw_to_angles(raw).items():
            data.qpos[model.joint(name).qposadr] = math.radians(angle)
        mujoco.mj_forward(model, data)
        axis, held = pt._held_from_qpos(model, data)
        up = axis if axis[2] > 0 else -axis
        points.append(held + up * (pt.TUBE_LENGTH_MM - pt._grip_from_tip(shift)))
    return np.array(points)


def fit_pose(points: np.ndarray, pixels: np.ndarray, matrix: np.ndarray, distortion: np.ndarray,
             start: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """点（N × 3）が画素（N × 2）に写るカメラの位置と向き。戻り値：回転、並進、点ごとの残り[画素]。"""
    ok, rvec, tvec = cv2.solvePnP(points, pixels.reshape(-1, 1, 2), matrix, distortion,
                                  start[0].copy(), start[1].copy(), useExtrinsicGuess=True)
    if not ok:
        raise ValueError("カメラの位置と向きを解けませんでした")
    again, _ = cv2.projectPoints(points, rvec, tvec, matrix, distortion)
    return rvec.ravel(), tvec.ravel(), np.linalg.norm(again.reshape(-1, 2) - pixels, axis=1)


def leave_one_out(points: np.ndarray, pixels: np.ndarray, matrix: np.ndarray, distortion: np.ndarray,
                  start: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """1 点ずつ抜いて当てはめ、抜いた点がどれだけ外れて予測されるか[画素]。"""
    errors = []
    for k in range(len(points)):
        keep = np.arange(len(points)) != k
        rvec, tvec, _ = fit_pose(points[keep], pixels[keep], matrix, distortion, start)
        again, _ = cv2.projectPoints(points[k:k + 1], rvec, tvec, matrix, distortion)
        errors.append(float(np.linalg.norm(again.reshape(2) - pixels[k])))
    return np.array(errors)


def held_out_error(points: np.ndarray, pixels: np.ndarray, matrix: np.ndarray, distortion: np.ndarray,
                   pose: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """当てはめに使わなかった点（確かめ用）が、当てはめたカメラでどれだけ外れて写るか[画素]。"""
    again, _ = cv2.projectPoints(points, pose[0], pose[1], matrix, distortion)
    return np.linalg.norm(again.reshape(-1, 2) - pixels, axis=1)


def split_rows(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """当てはめに使う点と、確かめ用の点。use の列（scripts/calib_held.py）がない古い記録は、全部を当てはめに
    使う。戻る所（revisit）は同じ所の写し直しなので、どちらにも入れない。"""
    fit = [row for row in rows if row.get("use", "fit") not in ("check", "revisit")]
    return fit, [row for row in rows if row.get("use") == "check"]


def desk_to_arm(arm_camera: tuple[np.ndarray, np.ndarray],
                desk_camera: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """同じときのカメラの位置と向き（腕の座標で、机の座標で）から、机の座標の点を腕の座標に直す R と t。"""
    rotation_arm, _ = cv2.Rodrigues(np.asarray(arm_camera[0], np.float64))
    rotation_desk, _ = cv2.Rodrigues(np.asarray(desk_camera[0], np.float64))
    rotation = rotation_arm.T @ rotation_desk
    shift = rotation_arm.T @ (np.asarray(desk_camera[1], np.float64) - np.asarray(arm_camera[1], np.float64))
    return rotation, shift


def main() -> None:
    import pick_tube as pt
    from repeatability import _scene

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record", type=Path, help="scripts/calib_held.py の記録（CSV）")
    parser.add_argument("--shift", type=float, default=pt.RACK_SHIFT_MM,
                        help="つかんだ所の、蓋の側へのずれ[mm]")
    args = parser.parse_args()

    seen = [row for row in csv.DictReader(args.record.open(encoding="utf-8")) if row["cap_u"]]
    rows, checks = split_rows(seen)
    markers_file = args.record.with_name(args.record.stem + "_markers.json")
    markers = json.loads(markers_file.read_text(encoding="utf-8"))
    lens = json.loads(LENS_FILE.read_text(encoding="utf-8"))
    matrix, distortion = np.array(lens["matrix"]), np.array(lens["distortion"])
    model, data = _scene()
    points = cap_points(rows, args.shift, model, data)
    pixels = np.array([[float(row["cap_u"]), float(row["cap_v"])] for row in rows])
    old = pt.camera()
    start = (np.array(old["rvec"], float), np.array(old["tvec"], float))
    rvec, tvec, residual = fit_pose(points, pixels, matrix, distortion, start)
    loo = leave_one_out(points, pixels, matrix, distortion, (rvec, tvec))
    desk = markers["start_camera"]
    rotation, shift = desk_to_arm((rvec, tvec), (np.array(desk["rvec"]), np.array(desk["tvec"])))
    rotation_arm, _ = cv2.Rodrigues(rvec)
    height = float((-rotation_arm.T @ tvec)[2])
    result = {"made_at": datetime.now().isoformat(timespec="seconds"), "record": args.record.name,
              "lens": LENS_FILE.name, "points": len(rows), "shift_mm": args.shift,
              "matrix": matrix.tolist(), "distortion": distortion.tolist(),
              "rvec": rvec.tolist(), "tvec": tvec.tolist(), "camera_height_in_arm_mm": round(height, 1),
              "desk_to_arm": {"rotation": rotation.tolist(), "shift": shift.tolist()},
              "rms_px": round(float(np.sqrt((residual ** 2).mean())), 2),
              "max_px": round(float(residual.max()), 2),
              "leave_one_out_rms_px": round(float(np.sqrt((loo ** 2).mean())), 2),
              "leave_one_out_max_px": round(float(loo.max()), 2), "range": coverage(rows)}
    if checks:  # 当てはめに使っていない点での成績（汎化の成績）
        check = held_out_error(cap_points(checks, args.shift, model, data),
                               np.array([[float(row["cap_u"]), float(row["cap_v"])] for row in checks]),
                               matrix, distortion, (rvec, tvec))
        result.update({"checks": len(checks), "check_rms_px": round(float(np.sqrt((check ** 2).mean())), 2),
                       "check_max_px": round(float(check.max()), 2)})
    path = ROOT / "data" / "raw" / f"camera_arm_{datetime.now():%Y%m%d_%H%M}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    held_out = (f"確かめ用の {result['checks']} 点で {result['check_rms_px']} 画素"
                f"（最大 {result['check_max_px']}）。" if checks else "確かめ用の点なし。")
    print(f"点 {len(rows)} 個：当てはめの残り {result['rms_px']} 画素（最大 {result['max_px']}）、"
          f"1 点ずつ抜いた予測 {result['leave_one_out_rms_px']} 画素"
          f"（最大 {result['leave_one_out_max_px']}）。{held_out}"
          f"腕の座標でのカメラの高さ {height:.1f} mm。書きました: {path}")


if __name__ == "__main__":
    main()
