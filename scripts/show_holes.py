"""真上のカメラの写真に、棚の穴として見つけた円と、その中心を重ねて描く。Pi の上で動かす。腕は動かさない。

棚の読み方は scripts/pick_tube.py --locate-rack と同じ（locate_rack_fit：机の目印でカメラを求め直し、Hough で
見当を付け、上の板の縁の点に円を当てはめ、机の座標で番号を振って、穴を 1 つずつ確かめる）。読めないときは、
同じ理由で止まる。
見つけた中心が、写真に写った穴の縁の真ん中に来ているかを、目で確かめるために使う。
描く中心は、腕の座標に直す計算に渡しているのと同じ数（画素）。番号は、棚の読みが振った番号。
緑の円が当てはめた縁、赤い十字がその中心、水色の点が円に使った縁の点、橙の点が外した点（穴の奥の模様など）。

    python scripts/show_holes.py                今撮って描く
    python scripts/show_holes.py --image 写真     撮ってある写真に描く

~/so101-looks/日付/ に 3 枚残す（部屋が写るので、リポジトリの外）。
- 時刻_holes_raw.png：撮ったまま
- 時刻_holes.png：写真全体に描いたもの
- 時刻_holes_zoom.png：棚の所を 3 倍に広げて描いたもの。元の 1 画素が 3 × 3 の四角に見える
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pick_tube  # noqa: E402

ZOOM = 3
MARGIN_PX = 20  # 広げる範囲に、円の外側へ足す幅
CIRCLE, CENTRE, LABEL = (0, 255, 0), (0, 0, 255), (0, 255, 255)  # 緑の円、赤い十字、黄色の番号（BGR）
USED, DROPPED = (255, 255, 0), (0, 140, 255)  # 円に使った縁の点（水色）、外した点（橙）
FIXED = 16  # 描く座標の小数（1/16 画素）。cv2 の shift=4


def to_zoom(pixel: tuple[float, float], origin: tuple[int, int], scale: int) -> tuple[float, float]:
    """元の画素の座標（画素の真ん中が整数）を、origin から切り出して scale 倍に広げた絵の座標に直す。
    最近傍で広げると、元の画素 u は scale·u から scale·u + scale − 1 までの四角になり、その真ん中に来る。"""
    u, v = pixel
    return scale * (u - origin[0]) + (scale - 1) / 2, scale * (v - origin[1]) + (scale - 1) / 2


def rim_dots(image: np.ndarray, found: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """穴ごとに、縁の点と、それを円に使ったかどうか（locate_rack と同じ探し方を、見つけた中心から
    もう一度）。"""
    green = pick_tube.rim_image(image)
    dots = []
    for centre, radius in zip(found["seen_px"], found["seen_r_px"], strict=True):
        hole = pick_tube.refine_hole(green, centre, radius)
        dots.append((np.zeros((0, 2)), np.zeros(0, bool)) if hole is None else (hole["points"], hole["used"]))
    return dots


def draw(image: np.ndarray, found: dict, origin: tuple[int, int] = (0, 0), scale: int = 1,
         dots: list[tuple[np.ndarray, np.ndarray]] | None = None) -> np.ndarray:
    """見つけた円（緑）、その中心（赤い十字）、穴の番号（黄色）と、あれば縁の点（水色・橙）を描いた写し。"""
    out = image.copy()
    for points, used in dots or []:
        for point, use in zip(points, used, strict=True):
            u, v = to_zoom(tuple(point), origin, scale)
            cv2.circle(out, (round(u * FIXED), round(v * FIXED)), round(0.7 * scale * FIXED),
                       USED if use else DROPPED, -1, cv2.LINE_AA, 4)
    circles = zip(found["seen_px"], found["seen_r_px"], found["seen_hole"], strict=True)
    for (cx, cy), radius, number in circles:
        u, v = to_zoom((cx, cy), origin, scale)
        at = (round(u * FIXED), round(v * FIXED))
        cv2.circle(out, at, round(radius * scale * FIXED), CIRCLE, 1, cv2.LINE_AA, 4)
        arm = 4 * scale
        for du, dv in ((arm, 0), (0, arm)):
            cv2.line(out, (round((u - du) * FIXED), round((v - dv) * FIXED)),
                     (round((u + du) * FIXED), round((v + dv) * FIXED)), CENTRE, 1, cv2.LINE_AA, 4)
        corner = (round(u + 0.7 * radius * scale), round(v - 0.7 * radius * scale))
        cv2.putText(out, str(number), corner, cv2.FONT_HERSHEY_SIMPLEX, 0.35 * scale ** 0.5, LABEL, 1,
                    cv2.LINE_AA)
    return out


def zoomed(image: np.ndarray, found: dict, dots=None) -> np.ndarray:
    """円がすべて入る所を切り出し、最近傍で ZOOM 倍に広げてから描いたもの。"""
    centres, radii = np.array(found["seen_px"]), np.array(found["seen_r_px"])
    low = np.floor(centres.min(axis=0) - radii.max() - MARGIN_PX).astype(int).clip(0)
    high = np.ceil(centres.max(axis=0) + radii.max() + MARGIN_PX).astype(int)
    high = np.minimum(high, [image.shape[1] - 1, image.shape[0] - 1])
    crop = image[low[1]:high[1] + 1, low[0]:high[0] + 1]
    big = cv2.resize(crop, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    return draw(big, found, (int(low[0]), int(low[1])), ZOOM, dots)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, help="撮ってある写真に描く（なければ今撮る）")
    parser.add_argument("--camera-arm", type=Path, default=pick_tube.CAMERA_ARM_FILE,
                        help="腕の座標に直す変換（--locate-rack と同じものが既定）")
    args = parser.parse_args()
    image = cv2.imread(str(args.image)) if args.image else pick_tube.camera_lock.measuring_frame()
    found = pick_tube.locate_rack_fit(image, json.loads(args.camera_arm.read_text(encoding="utf-8")),
                                      args.camera_arm.name)
    now = datetime.now()
    folder = pick_tube.LOOKS / f"{now:%Y%m%d}"
    folder.mkdir(parents=True, exist_ok=True)
    names = {kind: folder / f"{now:%H%M%S}_holes{kind}.png" for kind in ("_raw", "", "_zoom")}
    cv2.imwrite(str(names["_raw"]), image)
    cv2.imwrite(str(names[""]), draw(image, found))
    cv2.imwrite(str(names["_zoom"]), zoomed(image, found, rim_dots(image, found)))
    radii = np.array(found["seen_r_px"])
    print(f"== 縁に円が当てはまった穴 {len(radii)} 個（Hough で見つかった穴 {len(found['hough_px'])} 個）、"
          f"半径 {radii.min():.2f}〜{radii.max():.2f} 画素（ばらつき {radii.std():.2f}、"
          f"1 画素 {found['mm_per_px']:.2f} mm）")
    print(f"== 並び（間隔も向きも合わせる）からのずれ {found['rms_mm']:.2f} mm、列の中の間隔 "
          f"{found['pitch_mm']:.2f} mm（4 つ分 {4 * found['pitch_mm']:.1f} mm）。1 つ抜きの残差は "
          f"{found['hole_gate_mm']:.2f} mm まで許す。机の目印の食い違い "
          + "、".join(f"{key} 番 {value:.2f}" for key, value in found["marker_offsets_mm"].items()) + " mm")
    hough = np.array(found["hough_px"])
    rows = zip(found["seen_px"], radii, found["rim_points"], found["rim_rms_px"], found["hole_loo_mm"],
               found["seen_hole"], strict=True)
    for (cx, cy), radius, points, rms, loo, number in rows:
        gaps = np.linalg.norm(hough - (cx, cy), axis=1)
        moved = f"Hough から {gaps.min():.2f} 画素" if gaps.min() < 6 else "Hough では見つからず"
        print(f"{number:2d} 番：中心 ({cx:7.2f}, {cy:7.2f}) 画素、半径 {radius:.2f}、縁の点 {points}/"
              f"{pick_tube.RIM_RAYS} 本、残差 {rms:.2f} 画素、1 つ抜き {loo:.2f} mm、{moved}")
    print("書きました: " + "、".join(str(path) for path in names.values()))


if __name__ == "__main__":
    main()
