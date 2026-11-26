"""記録した 1 回（真上のカメラの画像）から、README に載せる GIF を作る。

    python scripts/make_readme_gif.py 記録のフォルダ assets/images/run_20261116_233538.gif

記録のフォルダは pick_tube.py --record が残したもの（frames.csv と images/top/）。リポジトリには入れていない。
画像の時刻（sample_ns）から 1 枚ごとの表示時間を決めるので、再生の速さは --speed 倍になる。
GIF を小さくするため、前の 1 枚から色がほとんど変わらない画素は前の値のまま残し、
--key 枚ごとに全体を描き直す。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="記録のフォルダ（frames.csv がある所）")
    parser.add_argument("out", type=Path, help="書き出す GIF")
    parser.add_argument("--first", type=int, default=60, help="使う最初の画像（有効な画像の番号）")
    parser.add_argument("--last", type=int, default=10**9, help="使う最後の画像")
    parser.add_argument("--step", type=int, default=4, help="何枚に 1 枚使うか")
    parser.add_argument("--speed", type=float, default=2.0, help="再生の速さ（実時間の何倍か）")
    parser.add_argument("--width", type=int, default=480, help="GIF の幅 [画素]")
    parser.add_argument("--crop", default="80,0,1100,720", help="切り出す範囲 x0,y0,x1,y1（元の画素）")
    parser.add_argument("--colors", type=int, default=96, help="色の数")
    parser.add_argument("--still", type=int, default=22,
                        help="前の 1 枚と比べて、この差以下の画素は前の値のまま")
    parser.add_argument("--key", type=int, default=24, help="この枚数ごとに全体を描き直す")
    args = parser.parse_args()

    with (args.run / "frames.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["valid"] == "1"]
    rows = rows[args.first:args.last + 1][::args.step]
    x0, y0, x1, y1 = map(int, args.crop.split(","))
    frames, times = [], []
    for r in rows:
        image = cv2.imread(str(args.run / r["path"]))[y0:y1, x0:x1]
        height = round(image.shape[0] * args.width / image.shape[1])
        image = cv2.resize(image, (args.width, height), interpolation=cv2.INTER_AREA)
        frames.append(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        times.append(int(r["sample_ns"]))

    palette = frames[len(frames) // 2].quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT)
    out, previous = [], None
    for k, frame in enumerate(frames):
        quantized = np.asarray(frame.quantize(palette=palette, dither=Image.Dither.NONE).convert("RGB"))
        quantized = quantized.astype(np.int16)
        if previous is not None and args.still > 0 and k % args.key:
            source = np.asarray(frame).astype(np.int16)
            moving = np.abs(source - previous).max(axis=2) > args.still
            moving = cv2.dilate(moving.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            quantized[~moving] = previous[~moving]
        previous = quantized
        image = Image.fromarray(quantized.astype(np.uint8))
        out.append(image.quantize(palette=palette, dither=Image.Dither.NONE))

    durations = [max(20, round((b - a) / 1e9 * 1000 / args.speed / 10) * 10)
                 for a, b in zip(times, times[1:], strict=False)]
    durations.append(1500)  # 最後の 1 枚を少し長く見せる
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out[0].save(args.out, save_all=True, append_images=out[1:], duration=durations, loop=0, optimize=True,
                disposal=1)
    seconds = sum(durations) / 1000
    print(f"{args.out}：{len(out)} 枚、{seconds:.1f} 秒、{args.out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
