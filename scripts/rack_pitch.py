"""棚の穴の間隔を、真上のカメラの写真から測る。カメラの計算が合っているかを、物差しで測った値と比べて確かめる。

2 通りのカメラの計算で、列の中の穴の間隔と、列と列の間隔を出す。
- 新しい計算：格子で合わせたレンズとカメラの位置（scripts/camera_calib.py の camera.json）を、写真に写った
  机の目印で求め直したもの。穴の中心の画素を、上の板の高さ（55 mm）の面の上の点に直す
- 古い計算：腕に貼ったシールで合わせたもの（scripts/pick_tube.py の to_arm）

物差しでは、列の中の穴 4 つ分（穴 1 → 5 の中心）が 145 mm だった（2026-10-15 に測った）。
古い計算では 139 mm で、どちらが正しいかが分からないまま残っていた。

穴の番号は、棚の読み（pick_tube.locate_rack。新しい計算の机の座標で番号を振る）が振った番号を使う。
番号 k の穴は、列 i = k // 5、列の中の位置 j = k % 5 にある（千鳥のずれは pick_tube.rack_layout と同じ）。
穴の中心 = T + a × (i − 2) + b × ((j − 2) ± 0.25) を最小二乗で解き、|a| を列と列の間隔、|b| を列の中の間隔
とする。

    python scripts/rack_pitch.py 写真 data/raw/camera_pose_20261021.json
        結果を data/raw/rack_pitch_日時.json に残す（穴の画素の位置も残すので、あとで別の計算でも解き直せる）
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
GRID = 5


def _design(index: list[int]) -> np.ndarray:
    """穴の中心 = T + a × (i − 2) + b × ((j − 2) ± 0.25) の、(Tx, Ty, ax, ay, bx, by) に掛かる係数。"""
    rows = []
    for k in index:
        i, j = divmod(k, GRID)
        shift = 0.25 if i % 2 == 0 else -0.25
        rows.append([1.0, 0.0, i - 2.0, 0.0, j - 2.0 + shift, 0.0])
        rows.append([0.0, 1.0, 0.0, i - 2.0, 0.0, j - 2.0 + shift])
    return np.array(rows)


def lattice_fit(points: np.ndarray, index: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """番号つきの穴の中心（N × 2、mm）に千鳥の並びを当てはめる。戻り値：25 穴の中心と、穴ごとの残り[mm]。

    間隔は決めずに解く（pick_tube.fit_rack は、古い計算で測った間隔 RACK_PITCH_MM / RACK_COLUMN_MM を
    使う。格子で合わせたカメラでは、どちらも 3 % ほど長く、外側の穴で 2 mm ずれた）。
    """
    design = _design(index)
    solution, *_ = np.linalg.lstsq(design, np.asarray(points, np.float64).ravel(), rcond=None)
    misfit = (design @ solution - np.asarray(points, np.float64).ravel()).reshape(-1, 2)
    residual = np.linalg.norm(misfit, axis=1)
    return (_design(list(range(GRID * GRID))) @ solution).reshape(-1, 2), residual


def lattice_spacing(points: np.ndarray, index: list[int]) -> dict:
    """番号つきの穴の中心（N × 2、mm）から、列と列の間隔、列の中の間隔、2 つの向きのなす角、
    当てはめの残りを出す。"""
    design = _design(index)
    solution, *_ = np.linalg.lstsq(design, np.asarray(points, np.float64).ravel(), rcond=None)
    across, along = solution[2:4], solution[4:6]
    residual = (design @ solution - np.asarray(points, np.float64).ravel()).reshape(-1, 2)
    angle = np.degrees(np.arccos(abs(across @ along) / (np.linalg.norm(across) * np.linalg.norm(along))))
    return {"column_mm": float(np.linalg.norm(across)), "pitch_mm": float(np.linalg.norm(along)),
            "angle_deg": float(angle), "rms_mm": float(np.sqrt((residual ** 2).sum(axis=1).mean())),
            "holes": len(index)}


def _terms(index: list[int]) -> np.ndarray:
    """x（または y）= T + a × (i − 2) + b × ((j − 2) ± 0.25) の、(T, a, b) に掛かる係数（穴の数 × 3）。
    lattice_fit の式を、x と y に分けたもの（x と y は同じ係数で、別々に解ける）。"""
    return _design(index)[::2, ::2]


def leave_one_out(points: np.ndarray, index: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """番号つきの穴の中心（N × 2、mm）について、穴ごとに 2 つを返す。

    - 1 つ抜きの残差[mm]：その穴を抜いた残りの穴で当てはめた並びが予測する位置と、見えた中心との差。
      最小二乗では、抜いて解き直さなくても 残差 ÷ (1 − h) で出る（h は、その穴の当てはめ値に、
      その穴自身が効く割合）。見つけ違いの穴があると、その穴でいちばん大きくなる。
    - 届く割合：その穴の中心が 1 mm ずれたとき、当てはめた 25 穴の並びのどれかが動く量の最大[mm]。
      腕が狙うのは並びの位置なので、見つけ違いが狙う点に入る大きさは、ずれ × 届く割合で決まる。
    """
    terms = _terms(index)
    inverse = np.linalg.inv(terms.T @ terms)
    points = np.asarray(points, np.float64)
    residual = points - terms @ (inverse @ terms.T @ points)
    own = np.einsum("ij,jk,ik->i", terms, inverse, terms)
    reach = np.abs(_terms(list(range(GRID * GRID))) @ inverse @ terms.T).max(axis=0)
    return np.linalg.norm(residual, axis=1) / (1.0 - own), reach


def main() -> None:
    import cv2
    import pick_tube  # 古い計算（腕の座標）と、穴の見つけ方

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path)
    parser.add_argument("camera", type=Path, help="scripts/camera_calib.py pose の結果")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise SystemExit(f"{args.image} を読めません")
    found = pick_tube.locate_rack(image, pick_tube.desk_camera(image, json.loads(args.camera.read_text())))
    pixels = np.array(found["seen_px"])
    index = [k - 1 for k in found["seen_hole"]]
    old = np.array([pick_tube.to_arm((float(x), float(y)), pick_tube.RACK_TOP_MM) for x, y in pixels])
    new = np.array(found["seen_desk"])

    results = {"新しい計算": lattice_spacing(new, index), "古い計算": lattice_spacing(old, index)}
    for name, result in results.items():
        print(f"{name}：列の中 {result['pitch_mm']:.2f} mm（穴 4 つ分 {4 * result['pitch_mm']:.1f} mm）、"
              f"列の間 {result['column_mm']:.2f} mm、2 つの向きの角 {result['angle_deg']:.1f}°、"
              f"当てはめの残り {result['rms_mm']:.2f} mm（穴 {result['holes']} 個）")
    now = datetime.now()
    record = {"measured_at": now.isoformat(timespec="seconds"), "image": args.image.name,
              "camera": args.camera.name, "height_mm": pick_tube.RACK_TOP_MM,
              "pixels": pixels.round(2).tolist(), "index": index,
              "results": {"new": results["新しい計算"], "old": results["古い計算"]},
              "ruler_four_pitches_mm": 145.0}
    path = ROOT / "data" / "raw" / f"rack_pitch_{now:%Y%m%d_%H%M}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"書きました: {path}")


if __name__ == "__main__":
    main()
