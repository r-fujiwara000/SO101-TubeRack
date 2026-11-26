"""README の図：真上のカメラの 1 コマに、チューブとラックの穴を見つける処理を重ねて描く。

    python scripts/make_readme_detection.py 記録のフォルダ assets/images/detection.jpg

記録のフォルダは pick_tube.py --record が残したもの（frames.csv と images/top/）。リポジトリには入れていない。
その 1 コマに pick_tube.py と同じ検出をかけ直して描く（腕もカメラも使わない）。
- チューブ（find_tubes）：青い蓋を色（HSV）で切り出す。蓋から伸びる胴を横切る線の上で、明るさが急に変わる
  所（胴の左右の縁）を探し、縁の点に直線を当てはめて、軸の位置と向きを出す。赤い点は、蓋の中心を当てはめた
  軸の上へ寄せた所（Tube.cap_px）。つかむ位置は、この軸の上で計画のときに決めるので、図には描かない。
- ラックの穴（locate_rack_fit）：机の四隅の目印（ArUco）から、この写真でのカメラの位置と向きを求め直す。
  Hough で穴の見当を付け、中心から放射状に引いた線の上で上の板の縁を探し、縁の点に円を当てはめる。
チューブの縁の点のうち外れとして外す点は、_side_line と同じ選び方で選び直す。穴の縁の点は、描くために
show_holes.py の rim_dots（refine_hole と同じ探し方）で、見つけた中心から拾い直したもの（円は検出の結果）。

既定のコマ（有効な画像の 260 番）は、make_readme_stills.py の 1_start と同じ、開始の姿勢のもの。既定の穴
（10 番）は、run 233538 で差し込んだ穴。実際の回では、録画を始める前に腕を真上に立てて撮った写真で、
チューブを見つけ、ラックが保存した位置から動いていないかを確かめている。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_align  # noqa: E402
import camera_calib  # noqa: E402
import pick_tube  # noqa: E402
from plot_summary import japanese_font  # noqa: E402
from show_holes import rim_dots  # noqa: E402

FRAME = 260  # 有効な画像の中での番号（make_readme_stills.py の 1_start と同じ）
CROP = (80, 0, 1100, 720)  # 全体の絵の範囲 x0, y0, x1, y1（元の画素。make_readme_stills.py と同じ）
TUBE_BOX_MM = 72.0  # チューブを広げた絵の、中心から端まで（皿の高さで）
RACK_BOX_MM = 46.0  # 穴を広げた絵の、中心から端まで（上の板の高さで）
MARKER, LID, USED, DROPPED, FIT, RESULT = "#ffd60a", "#ff2d95", "#00e5ff", "#ff9f0a", "#30d158", "#ff3b30"
SURFACE, INK, INK_2, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#c3c2b7"
TAG = {"color": "white", "fontsize": 8.5,
       "bbox": {"boxstyle": "round,pad=0.25", "facecolor": "black", "edgecolor": "none", "alpha": 0.6}}


def load_frame(run: Path, index: int) -> tuple[np.ndarray, str]:
    """有効な画像（frames.csv の valid が 1）の index 番目と、その frame_index。"""
    with (run / "frames.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["valid"] == "1"]
    image = cv2.imread(str(run / rows[index]["path"]))
    if image is None:
        raise SystemExit(f"{run / rows[index]['path']} を読めません")
    return image, rows[index]["frame_index"]


def lid_outline(image: np.ndarray, cap_px: tuple[float, float]) -> np.ndarray:
    """蓋として色で切り出した領域（_caps の最初の 2 段と同じ）のうち、cap_px を含む（なければいちばん近い）
    ものの輪郭（画素）。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.morphologyEx(pick_tube._mask(hsv, pick_tube.CAP), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    close = np.ones((pick_tube.CAP_CLOSE_PX, pick_tube.CAP_CLOSE_PX), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best = max(contours, key=lambda c: cv2.pointPolygonTest(c, (float(cap_px[0]), float(cap_px[1])), True))
    return best.reshape(-1, 2)


def tube_parts(image: np.ndarray, tube: pick_tube.Tube, px_per_mm: float) -> dict:
    """find_tubes が最後に確かめたのと同じ所（当てはめた軸）で縁を読み直した、描くための値（すべて画素）。
    lines：軸を横切る線の両端、used / dropped：縁の点、sides：当てはめた縁の直線の両端、tip：軸の先の端。"""
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    along = -np.array(tube.axis_px)  # 蓋から先へ
    across = np.array([-along[1], along[0]])
    origin = np.array(tube.cap_px)

    def pixel(a, c) -> np.ndarray:
        a, c = np.asarray(a, float)[..., None], np.asarray(c, float)[..., None]
        return origin + (a * along + c * across) * px_per_mm

    angle = math.atan2(along[1], along[0])
    edges = pick_tube._edges(pick_tube._calipers(gray, origin, angle, px_per_mm))
    span = pick_tube.EDGE_ACROSS_MM[[0, -1]]
    lines = [pixel([a, a], span) for a in pick_tube.EDGE_ALONG_MM]
    used, dropped, sides = [], [], []
    for side in (0, 1):
        strong = edges[:, 3 * side] >= pick_tube.EDGE_SNR
        xs, ys = pick_tube.EDGE_ALONG_MM[strong], edges[strong, 3 * side + 1]
        keep = np.ones(len(xs), bool)
        for _ in range(2):  # _side_line と同じ外し方（残差が標準偏差の 3 倍、ただし 0.3 mm 以上）
            if keep.sum() < 4:
                break
            slope, offset = np.polyfit(xs[keep], ys[keep], 1)
            residual = ys - (slope * xs + offset)
            keep &= np.abs(residual) <= max(3 * np.std(residual[keep]), 0.3)
        used.append(pixel(xs[keep], ys[keep]))
        dropped.append(pixel(xs[~keep], ys[~keep]))
        if keep.sum() >= 4:
            slope, offset = np.polyfit(xs[keep], ys[keep], 1)
            ends = pick_tube.EDGE_ALONG_MM[[0, -1]]
            sides.append(pixel(ends, slope * ends + offset))
    return {"lines": lines, "used": np.vstack(used), "dropped": np.vstack(dropped), "sides": sides,
            "tip": pixel(pick_tube.EDGE_ALONG_MM[-1] + 15.0, 0.0)}


def frame_axes(ax, rgb: np.ndarray, box: tuple[float, float, float, float]) -> None:
    """rgb の box（x0, y0, x1, y1。画素）の所だけを見せる枠。"""
    ax.imshow(rgb)
    ax.set_xlim(box[0] - 0.5, box[2] - 0.5)
    ax.set_ylim(box[3] - 0.5, box[1] - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(AXIS)


def draw_rack(ax, found: dict, hole: int, dots=None, numbers: tuple | None = None) -> None:
    """当てはめた円（緑）と中心（赤）。dots があれば縁の点も描き、numbers（x0, y0, x1, y1）が
    あれば、その中の穴の番号も書く。"""
    for points, use in dots or []:
        if len(points):
            ax.scatter(*points[use].T, s=7, color=USED, linewidths=0, zorder=3)
            ax.scatter(*points[~use].T, s=9, color=DROPPED, linewidths=0, zorder=3)
    rows = zip(found["seen_px"], found["seen_r_px"], found["seen_hole"], strict=True)
    for (cx, cy), radius, number in rows:
        ax.add_patch(Circle((cx, cy), radius, fill=False, edgecolor=FIT, zorder=4,
                            linewidth=2.2 if number == hole else 1.0))
        ax.plot(cx, cy, "+", color=RESULT, markersize=6 if dots else 4, mew=1.3, zorder=5)
        if numbers and numbers[0] < cx < numbers[2] and numbers[1] < cy < numbers[3]:
            ax.text(cx + 0.55 * radius, cy - 0.55 * radius, str(number), color="white", fontsize=8,
                    fontweight="bold", zorder=6)


def draw_tube(ax, tube: pick_tube.Tube, lid: np.ndarray, parts: dict, detail: bool) -> None:
    """蓋の輪郭（桃）と、軸と蓋の中心（赤）。detail のときは、軸を横切る線（白）、縁の点、
    当てはめた直線（緑）も描く。"""
    if detail:
        for line in parts["lines"]:
            ax.plot(*line.T, color="white", linewidth=0.7, alpha=0.6, zorder=2)
        for side in parts["sides"]:
            ax.plot(*side.T, color=FIT, linewidth=1.8, zorder=3)
        ax.scatter(*parts["used"].T, s=16, color=USED, edgecolors="black", linewidths=0.3, zorder=4)
        if len(parts["dropped"]):
            ax.scatter(*parts["dropped"].T, s=18, color=DROPPED, edgecolors="black", linewidths=0.3, zorder=4)
    ax.add_patch(Polygon(lid, closed=True, fill=False, edgecolor=LID, linewidth=1.6, zorder=4))
    cap, tip = np.array(tube.cap_px), parts["tip"]
    ax.plot([cap[0], tip[0]], [cap[1], tip[1]], color=RESULT, linewidth=1.8, zorder=5)
    ax.plot(*cap, "o", color=RESULT, markersize=7 if detail else 6, mec="white", mew=1.0, zorder=6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="記録のフォルダ（frames.csv がある所）")
    parser.add_argument("out", type=Path, help="書き出す図（.jpg）")
    parser.add_argument("--frame", type=int, default=FRAME, help="有効な画像の中での番号")
    parser.add_argument("--hole", type=int, default=10, help="太く描く穴の番号（その回で差し込んだ穴）")
    args = parser.parse_args()

    image, frame_index = load_frame(args.run, args.frame)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    camera = pick_tube.camera()  # find_tubes と同じ、皿の高さでの 1 mm あたりの画素
    px_per_mm = camera["focal_px"] / (camera_align.camera_position(camera)[2] - pick_tube.AXIS_HEIGHT_MM)
    missed: list = []
    tubes = pick_tube.find_tubes(image, px_per_mm, missed=missed)
    if len(tubes) != 1 or missed:
        raise SystemExit(f"チューブ {len(tubes)} 本、向きを決められない蓋 {len(missed)} 個"
                         "（1 本だけの写真で描く）")
    tube = tubes[0]
    fit = json.loads(pick_tube.CAMERA_ARM_FILE.read_text(encoding="utf-8"))
    found = pick_tube.locate_rack_fit(image, fit, pick_tube.CAMERA_ARM_FILE.name)
    if args.hole not in found["seen_hole"]:
        raise SystemExit(f"{args.hole} 番の穴に円が当てはまっていません")
    reference = json.loads(pick_tube.CAMERA_POSE_FILE.read_text(encoding="utf-8"))
    seen = camera_calib.find_markers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    markers = [corners for key, corners in seen.items() if str(key) in reference["markers_mm"]]
    lid = lid_outline(image, tube.cap_px)
    parts = tube_parts(image, tube, px_per_mm)

    plt.rcParams.update({"font.family": japanese_font() or "sans-serif", "font.weight": "medium",
                         "axes.titleweight": "medium", "figure.titleweight": "medium"})
    fig = plt.figure(figsize=(11.0, 5.0), facecolor=SURFACE)
    grid = fig.add_gridspec(1, 3, width_ratios=[CROP[2] - CROP[0], CROP[3] - CROP[1], CROP[3] - CROP[1]],
                            left=0.01, right=0.99, top=0.8, bottom=0.17, wspace=0.05)
    whole, near_tube, near_rack = (fig.add_subplot(grid[0, k]) for k in range(3))

    frame_axes(whole, rgb, CROP)
    for corners in markers:
        whole.add_patch(Polygon(corners, closed=True, fill=False, edgecolor=MARKER, linewidth=1.8, zorder=4))
    draw_rack(whole, found, args.hole)
    draw_tube(whole, tube, lid, parts, detail=False)
    k = found["seen_hole"].index(args.hole)
    (hx, hy), hr = found["seen_px"][k], found["seen_r_px"][k]
    whole.annotate(f"{args.hole}番（この回で差し込んだ穴）", xy=(hx, hy + hr),
                   xytext=(hx - 110, hy + 120), ha="left", va="top",
                   arrowprops={"arrowstyle": "-", "color": "white", "linewidth": 1.2}, **TAG)
    gx, gy = tube.cap_px
    whole.text(gx + 16, gy + 6, "蓋の中心と軸", ha="left", va="top", **TAG)
    top_left = min(markers, key=lambda c: c[:, 0].mean() + c[:, 1].mean())
    whole.text(top_left[:, 0].max() + 10, top_left[:, 1].mean(), "机の目印", ha="left", va="center", **TAG)
    whole.set_title("全体（録画の1コマ。静止画①と同じ）", fontsize=9.5, color=INK, loc="left")

    centre = np.array(tube.cap_px) - np.array(tube.axis_px) * 42.0 * px_per_mm
    half = TUBE_BOX_MM * px_per_mm
    frame_axes(near_tube, rgb, (centre[0] - half, centre[1] - half, centre[0] + half, centre[1] + half))
    draw_tube(near_tube, tube, lid, parts, detail=True)
    near_tube.set_title("チューブ（拡大）：軸を横切る線（白）の上で、\n明るさが急に変わる所を胴の縁とし、\n"
                        "左右の縁の点に直線を当てはめて軸を出す", fontsize=9, color=INK, loc="left")

    half = RACK_BOX_MM / found["mm_per_px"]
    box = (hx - half, hy - half, hx + half, hy + half)
    frame_axes(near_rack, rgb, box)
    draw_rack(near_rack, found, args.hole, rim_dots(image, found), box)
    near_rack.set_title("ラックの穴（拡大）：中心から放射状に引いた線の\n上で上の板の縁を探し、縁の点に円を\n"
                        "当てはめて中心を出す。数字は穴の番号", fontsize=9, color=INK, loc="left")

    fig.suptitle("真上のカメラの1コマで、チューブとラックの穴を見つける処理（2026年11月16日、動画の回）",
                 x=0.01, y=0.97, ha="left", fontsize=11, color=INK)
    handles = [
        Line2D([], [], color=MARKER, marker="s", linestyle="none", markerfacecolor="none", markersize=9,
               mew=1.8, label="机の目印（ArUco）：写真ごとにカメラの位置と向きを求め直す（穴の位置に使う）"),
        Line2D([], [], color=LID, linewidth=1.8, label="色（HSV）で切り出した蓋"),
        Line2D([], [], color=USED, marker="o", linestyle="none", markersize=5,
               label="縁の点（当てはめに使った点。穴は、描くために同じ手順で拾い直した点）"),
        Line2D([], [], color=DROPPED, marker="o", linestyle="none", markersize=5,
               label="外れとして外した縁の点"),
        Line2D([], [], color=FIT, linewidth=1.8, label="当てはめた直線（胴の縁）と円（穴の縁）"),
        Line2D([], [], color=RESULT, marker="o", linewidth=1.8, markersize=5,
               label="見つけた位置：穴の中心（＋）、チューブの蓋の中心（●）と軸"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=2, frameon=False,
               fontsize=8.5, labelcolor=INK_2, handlelength=1.8, columnspacing=1.5)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130, facecolor=SURFACE,
                pil_kwargs={"quality": 85, "optimize": True, "progressive": True})
    print(f"frames.csv の frame_index {frame_index}：チューブ 1 本（縁 {tube.sides} 本で軸）、"
          f"円が当てはまった穴 {len(found['seen_px'])} 個（{sorted(found['seen_hole'])}）、"
          f"目印 {len(markers)} 枚")
    print(f"書きました: {args.out}")


if __name__ == "__main__":
    main()
