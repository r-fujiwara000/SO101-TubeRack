"""記録した 1 回（真上のカメラの画像）から、README に載せる手順の静止画を切り出す。

    python scripts/make_readme_stills.py 記録のフォルダ assets/images/steps

記録のフォルダは pick_tube.py --record が残したもの（frames.csv と images/top/）。リポジトリには入れていない。
切り出す範囲は make_readme_gif.py と同じ。STEPS の番号は、有効な画像（frames.csv の valid が 1）の中での
順番で、README の静止画は run 233538（2026-11-16）の記録から、この番号で作った。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

# README の手順の順。（ファイル名, 有効な画像の中での番号）
STEPS = (
    ("1_start", 260),  # 開始の姿勢（動き出す前。チューブと穴は、録画の前にカメラで読んである）
    ("2_grasp", 430),  # つかむ（経由点「閉じる」）
    ("3_lift", 575),  # 持ち上げて縦に起こしていく（「見せる1」）
    ("4_carry", 630),  # 穴の真上へ運ぶ（「見せる1」の終わり。運ぶ途中はブレが大きい）
    ("5_insert", 720),  # 真下へ下ろして差し込む（「下ろす」）
    ("6_release", 1000),  # 放したあと（「開く」より後）
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="記録のフォルダ（frames.csv がある所）")
    parser.add_argument("out", type=Path, help="書き出すフォルダ")
    parser.add_argument("--width", type=int, default=480, help="静止画の幅 [画素]")
    parser.add_argument("--crop", default="80,0,1100,720", help="切り出す範囲 x0,y0,x1,y1（元の画素）")
    args = parser.parse_args()

    with (args.run / "frames.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["valid"] == "1"]
    x0, y0, x1, y1 = map(int, args.crop.split(","))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, index in STEPS:
        image = cv2.imread(str(args.run / rows[index]["path"]))[y0:y1, x0:x1]
        height = round(image.shape[0] * args.width / image.shape[1])
        image = cv2.resize(image, (args.width, height), interpolation=cv2.INTER_AREA)
        path = args.out / f"{name}.jpg"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{path}（frames.csv の frame_index {rows[index]['frame_index']}）")


if __name__ == "__main__":
    main()
