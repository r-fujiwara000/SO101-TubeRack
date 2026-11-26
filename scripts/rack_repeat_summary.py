"""触らずに続けて撮った棚の写真（scripts/rack_repeat.py の記録）から、穴の読みがどれだけ揺れるかをまとめる。

何も動かしていないので、本当の位置はどの写真でも同じ。出てくる揺れが、カメラと穴の見つけ方の繰り返し性になる。
尺度のずれのような、毎回同じに出る誤差は、ここには出ない。

    python scripts/rack_repeat_summary.py                                    いちばん新しい記録
    python scripts/rack_repeat_summary.py data/raw/rack_repeat_20261026_2130.csv

並べるもの（穴ごとの 1 方向の標準偏差の、25 穴の中央値と最大。それと、穴の平均からいちばん外れた 1 回）
- 穴の中心の画素：写真の中の明るさの読みだけで決まる揺れ
- 穴の中心の机の座標（上の板の高さ）：写真ごとに机の目印でカメラを求め直す揺れが足される
- 腕が狙う並びの点：25 穴に当てはめた並び
最後に、2 枚ずつ比べて並びがいちばん動いた量（棚の動きの検査 rack_still が見る量）を、その検査の上限と並べる。
"""

from __future__ import annotations

import csv
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
GRID = 25
COLUMNS = {"穴の中心（画素）": ("px_x", "px_y", "px"),
           "穴の中心（上の板の面）": ("desk_x", "desk_y", "mm"),
           "腕が狙う並びの点": ("lattice_forward", "lattice_left", "mm")}


def positions(rows: list[dict], key_x: str, key_y: str) -> np.ndarray:
    """写真 × 穴 × 2 の配列。見つからなかった穴は NaN。"""
    shots = sorted({int(row["shot"]) for row in rows})
    out = np.full((len(shots), GRID, 2), np.nan)
    for row in rows:
        out[shots.index(int(row["shot"])), int(row["hole"]) - 1] = (float(row[key_x]), float(row[key_y]))
    return out


def spread(points: np.ndarray) -> dict:
    """穴ごとの 1 方向の標準偏差（25 穴の中央値と最大）と、穴の平均からいちばん外れた 1 回の距離。"""
    deviation = points - np.nanmean(points, axis=0)
    sd = np.nanstd(points, axis=0, ddof=1)
    return {"sd_median": float(np.nanmedian(sd)), "sd_max": float(np.nanmax(sd)),
            "farthest": float(np.nanmax(np.linalg.norm(deviation, axis=2)))}


def pair_moves(lattice: np.ndarray) -> list[float]:
    """2 枚ずつ比べて、並びの点がいちばん動いた量（25 点の最大）。全部の組について。"""
    return [float(np.nanmax(np.linalg.norm(lattice[i] - lattice[j], axis=1)))
            for i, j in itertools.combinations(range(len(lattice)), 2)]


def main() -> None:
    import pick_tube

    files = sorted((ROOT / "data" / "raw").glob("rack_repeat_*.csv"))
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else files[-1]
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    shots = len({row["shot"] for row in rows})
    print(f"{path.name}：写真 {shots} 枚、のべ {len(rows)} 穴")
    print("標準偏差の中央値、最大、いちばん外れた 1 回")  # 名前は後ろに置く（全角の幅で列がずれない）
    for label, (key_x, key_y, unit) in COLUMNS.items():
        got = spread(positions(rows, key_x, key_y))
        print(f"{got['sd_median']:8.3f}{got['sd_max']:8.3f}{got['farthest']:8.3f} {unit}  {label}")
    moves = pair_moves(positions(rows, "lattice_forward", "lattice_left"))
    print(f"2 枚ずつ比べた並びの動き（{len(moves)} 組）：中央値 {np.median(moves):.3f} mm、"
          f"最大 {max(moves):.3f} mm（棚の動きの検査は {pick_tube.CAMERA_SHARE_MM} mm を超えたら止まる）")


if __name__ == "__main__":
    main()
