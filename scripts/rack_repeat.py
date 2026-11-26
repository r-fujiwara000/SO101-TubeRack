"""棚にも腕にも触らずに、真上のカメラで続けて撮り、毎回 25 穴の中心を出し直して残す。Pi の上で動かす。
腕は動かさない。

何も動かしていないので、本当の穴の位置はどの写真でも同じ。出てくる数の揺れが、カメラと穴の見つけ方の
繰り返し性になる（写真のノイズ、照明のちらつき、カメラの揺れをまとめたもの）。揺れの集計はここではしない。

    python scripts/rack_repeat.py                       10 秒おきに 10 枚
    python scripts/rack_repeat.py --shots 20 --every 5

data/raw/rack_repeat_日時.csv に、写真 1 枚・穴 1 つで 1 行を残す（穴の番号は、腕が狙う計算の並びの番号）。
- 穴の中心：写真の上（画素）、机の座標（上の板の高さ、mm）、腕の座標（mm）。縁の点の数と、円からの残差
- その写真で 25 穴に当てはめた並びでの、その穴の位置（腕が狙う位置、mm）。棚の中心・向き・間隔・並びからのずれ
写真は、撮ったままを ~/so101-looks/日付/ に PNG で残す（部屋が写るので、リポジトリの外）。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pick_tube  # noqa: E402

FIELDS = ["shot", "time", "photo", "hole", "px_x", "px_y", "r_px", "rim_points", "rim_rms_px", "desk_x",
          "desk_y", "arm_forward", "arm_left", "lattice_forward", "lattice_left", "rack_forward", "rack_left",
          "rack_angle_deg", "pitch_mm", "column_mm", "lattice_rms_mm"]


def rows_from(placed: dict, shot: int, when: str, photo: str) -> list[dict]:
    """locate_rack_fit の結果から、見つけた穴ごとに 1 行。"""
    rows = []
    for i, hole in enumerate(placed["seen_hole"]):
        rows.append({
            "shot": shot, "time": when, "photo": photo, "hole": hole,
            "px_x": placed["seen_px"][i][0], "px_y": placed["seen_px"][i][1], "r_px": placed["seen_r_px"][i],
            "rim_points": placed["rim_points"][i], "rim_rms_px": placed["rim_rms_px"][i],
            "desk_x": placed["seen_desk"][i][0], "desk_y": placed["seen_desk"][i][1],
            "arm_forward": placed["seen_arm"][i][0], "arm_left": placed["seen_arm"][i][1],
            "lattice_forward": placed["holes"][hole - 1][0], "lattice_left": placed["holes"][hole - 1][1],
            "rack_forward": placed["centre"][0], "rack_left": placed["centre"][1],
            "rack_angle_deg": placed["angle_deg"], "pitch_mm": placed["pitch_mm"],
            "column_mm": placed["column_mm"], "lattice_rms_mm": placed["rms_mm"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shots", type=int, default=10, help="撮る枚数")
    parser.add_argument("--every", type=float, default=10.0, help="撮る間隔[秒]")
    args = parser.parse_args()
    fit = json.loads(pick_tube.CAMERA_ARM_FILE.read_text(encoding="utf-8"))
    start = datetime.now()
    path = pick_tube.ROOT / "data" / "raw" / f"rack_repeat_{start:%Y%m%d_%H%M}.csv"
    folder = pick_tube.LOOKS / f"{start:%Y%m%d}"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"== {args.every:.0f} 秒おきに {args.shots} 枚撮ります。机に触らないでください")
    begun = time.monotonic()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for shot in range(1, args.shots + 1):
            time.sleep(max(0.0, begun + (shot - 1) * args.every - time.monotonic()))
            image = pick_tube.camera_lock.measuring_frame()  # 固定できなければ、続けずに止まる
            now = datetime.now()
            photo = f"{now:%H%M%S}_repeat{shot:02d}.png"
            cv2.imwrite(str(folder / photo), image)
            try:
                placed = pick_tube.locate_rack_fit(image, fit, pick_tube.CAMERA_ARM_FILE.name)
            except SystemExit as stop:  # 棚が読めなかった 1 枚は飛ばして続ける
                print(f"{shot:2d} 枚目（{photo}）：読めませんでした（{stop}）")
                continue
            writer.writerows(rows_from(placed, shot, now.isoformat(timespec="seconds"), photo))
            handle.flush()
            print(f"{shot:2d} 枚目（{photo}）：穴 {len(placed['seen_hole'])} 個")
    print(f"書きました: {path}")


if __name__ == "__main__":
    main()
