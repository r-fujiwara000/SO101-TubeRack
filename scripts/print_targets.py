"""カメラを確かめるための紙を、実寸の PDF で作る。

- A3 横：格子（1 マス SQUARE_MM、COLS × ROWS マス）。レンズの歪みと、画素から mm への換算を求めるのに使う。
- A4 縦：机に貼る目印（ArUco、1 辺 FIDUCIAL_MM）、爪に付ける小さい目印（1 辺 TIP_MM）、
  印刷の倍率を確かめる 180 mm の物差し。

印刷は必ず実寸（100 %、「用紙に合わせる」は切る）。
刷ったら、物差しの 180 mm と、格子の 10 マス（300 mm）を定規で測る。ずれていたら、測った値を校正のほうで使う。

    python scripts/print_targets.py 出力先のフォルダ
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

SQUARE_MM, COLS, ROWS = 30.0, 13, 9  # 内側の交点は 12 × 8
FIDUCIAL_MM, FIDUCIAL_IDS = 40.0, (0, 1, 2, 3, 4, 5)
TIP_MM, TIP_IDS = 20.0, (10, 11, 12, 13)
DICTIONARY = cv2.aruco.DICT_4X4_50
A3, A4 = (420.0, 297.0), (210.0, 297.0)


def page(size_mm: tuple[float, float]):
    """紙と同じ大きさで、座標が mm の図を作る。左下が原点。"""
    fig = plt.figure(figsize=(size_mm[0] / 25.4, size_mm[1] / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, size_mm[0])
    ax.set_ylim(0, size_mm[1])
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def marker(ax, marker_id: int, x: float, y: float, side: float) -> None:
    """左下が (x, y)、1 辺 side[mm] の目印を描き、下に番号を書く。"""
    image = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICTIONARY), marker_id, 600)
    ax.imshow(image, cmap="gray", vmin=0, vmax=255, extent=(x, x + side, y, y + side),
              interpolation="nearest")
    ax.text(x + side / 2, y - 2.5, f"id {marker_id} / {side:.0f} mm", ha="center", va="top", fontsize=6)


def board(path: Path) -> None:
    fig, ax = page(A3)
    left, bottom = (A3[0] - COLS * SQUARE_MM) / 2, (A3[1] - ROWS * SQUARE_MM) / 2
    for row in range(ROWS):
        for col in range(COLS):
            if (row + col) % 2 == 0:
                corner = (left + col * SQUARE_MM, bottom + row * SQUARE_MM)
                ax.add_patch(Rectangle(corner, SQUARE_MM, SQUARE_MM, facecolor="black", edgecolor="none"))
    note = f"print at 100 %   {SQUARE_MM:.0f} mm x {COLS} x {ROWS}   10 squares = 300 mm"
    ax.text(A3[0] / 2, bottom - 4, note, ha="center", va="top", fontsize=7)
    fig.savefig(path)
    plt.close(fig)


def markers(path: Path) -> None:
    fig, ax = page(A4)
    tile = FIDUCIAL_MM + 20  # 目印のまわりに 10 mm ずつ白を残す
    for k, marker_id in enumerate(FIDUCIAL_IDS):
        col, row = k % 3, k // 3
        marker(ax, marker_id, 15 + col * tile + 10, A4[1] - 25 - (row + 1) * tile + 15, FIDUCIAL_MM)
    small = TIP_MM + 20
    for k, marker_id in enumerate(TIP_IDS):
        marker(ax, marker_id, 25 + k * small + 10, 105, TIP_MM)
    # 印刷の倍率を確かめる物差し（180 mm、10 mm ごとに目盛り）。紙の端は刷れないことがあるので、15 mm 空ける
    x0, y0, length = 15.0, 60.0, 180
    ax.plot([x0, x0 + length], [y0, y0], color="black", linewidth=0.6)
    for k in range(length // 10 + 1):
        ax.plot([x0 + 10 * k] * 2, [y0, y0 + (6 if k % 5 == 0 else 3)], color="black", linewidth=0.6)
    for mm in (0, 50, 100, 150):
        ax.text(x0 + mm, y0 - 3, str(mm), ha="center", va="top", fontsize=7)
    ax.text(x0 + length, y0 - 3, f"{length} mm", ha="center", va="top", fontsize=7)
    note = f"print at 100 %   check: the scale must read {length} mm"
    ax.text(A4[0] / 2, 40, note, ha="center", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    out.mkdir(parents=True, exist_ok=True)
    board(out / "calib_board_A3.pdf")
    markers(out / "markers_A4.pdf")
    print(f"書きました: {out / 'calib_board_A3.pdf'}, {out / 'markers_A4.pdf'}")


if __name__ == "__main__":
    main()
