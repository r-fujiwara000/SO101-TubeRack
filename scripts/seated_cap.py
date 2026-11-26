"""手で棚に立てたチューブの、蓋の目印を真上のカメラで読み、その穴の中心と比べる。腕は使わない。

座ったチューブは 2 枚の板の穴でほぼ縦に立つので、蓋の上の目印の中心は、穴の中心の真上から数 mm 以内に来る
（傾き、穴と胴のすき間、目印の貼りずれの分）。高さの違う 2 つの読み（穴の縁は上の板の上面 55 mm、蓋の上は
121 mm）を、腕を使わずに突き合わせる（docs/estimates.md、2026-10-30）。写真ごとに、机の座標で次を出す。
カメラは、写真ごとに机の目印で求め直す（pick_tube.desk_camera）。
- 穴の中心：空の棚で読んだ穴（いちばん新しい data/raw/rack_*.json の seen_desk）を見当に、チューブに隠れない
  穴の縁を読み直し、空の棚からの動き（回転と平行移動）を合わせて、チューブを立てた穴の今の中心を出す
- 蓋：目印（10〜13 番）の 4 つの角の中心を、蓋の上の高さ（--cap-top、定規の値）の面に置いた所
- 目印の 2 辺の長さ（同じ面の上。across は角 0 → 1 の辺、down は角 1 → 2 の辺）。カメラから見ると、高さの
  違う水平な面どうしは相似なので、定規で測った辺と比べると蓋の高さが読める：
  高さ = カメラの高さ −（カメラの高さ − cap_top）× 定規の辺 ÷ 読んだ辺

    python scripts/seated_cap.py --shoot h18     Pi の上で、測る写真を 1 枚（~/so101-looks/日付/ に PNG）
    python scripts/seated_cap.py 写真 ...         写真の名前の seated_h番号 の穴として読み、記録に足す
    python scripts/seated_cap.py --summary --marker 20.0 20.0
                                                 記録をまとめる（目印の辺 across、down は定規の値）

記録は data/raw/seated_cap_日付.csv（写真 1 枚で 1 行。同じ写真は 2 回足さない）。--summary は、目印の貼りずれ
（蓋とともに回るので、目印の向きの座標で一定）と、穴ごとの蓋の軸のずれを、最小二乗で同時に解く。貼りずれを
分けるには、1 つの穴で、チューブを回して 2 枚以上撮る。
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_calib  # noqa: E402
import pick_tube  # noqa: E402

CAP_IDS = (10, 11, 12, 13)  # 蓋に貼る小さい目印（scripts/calib_held.py と同じ）
# 穴の縁の点（72 本の線のうち）がこれより少ない穴は、チューブや腕に一部隠れたとみなして使わない。2026-10-30 の
# 写真で、隠れていない穴は 43〜67 点、一部隠れた穴は 22〜32 点で、空の棚の読みから 0.4 mm までずれた
MIN_RIM_POINTS = 40
FIT_GATE_MM = 0.3  # 空の棚からの動きを合わせたあと、これより外れた穴は使わない
MIN_HOLES = 6  # 動きを合わせるのに使う穴の数の下限
FIELDS = ["photo", "time", "hole", "marker_id", "cap_px_x", "cap_px_y", "cap_top_mm", "cap_x", "cap_y",
          "hole_x", "hole_y", "off_x", "off_y", "off_mm", "eye_x", "eye_y", "eye_z", "r_mm", "radial_mm",
          "tangential_mm", "marker_deg", "across_mm", "down_mm", "holes_used", "fit_rms_mm", "rack_moved_mm",
          "repose_rms_px", "marker_worst_mm"]


def rigid(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """before（N × 2）を after に重ねる、平面の回転と平行移動（最小二乗）。"""
    before_c, after_c = before.mean(axis=0), after.mean(axis=0)
    u, _, vt = np.linalg.svd((before - before_c).T @ (after - after_c))
    turn = vt.T @ np.diag([1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return turn, after_c - turn @ before_c


def eye(camera: dict) -> np.ndarray:
    """カメラの位置（机の座標、mm）。"""
    rotation, _ = cv2.Rodrigues(np.asarray(camera["rvec"], np.float64))
    return -rotation.T @ np.asarray(camera["tvec"], np.float64)


def hole_now(image: np.ndarray, camera: dict, rack: dict, hole: int, cap_top: float) -> dict:
    """チューブを立てた穴の、この写真での中心（机の座標、上の板の上面の高さ）。

    空の棚の穴の見当（画素）のうち、立てたチューブ（穴から蓋の上までの軸を、蓋の太さで太らせたもの）が写る所に
    かからない穴の縁を読み直し、空の棚からの動きを合わせる。合わせから FIT_GATE_MM より外れた穴は、いちばん
    外れたものから 1 つずつ除く。"""
    top = pick_tube.RACK_TOP_MM
    before = np.asarray(rack["seen_desk"], np.float64)
    pixels = camera_calib.to_pixel(np.column_stack([before, np.full(len(before), top)]), camera)
    focal, height = float(np.asarray(camera["matrix"])[0][0]), float(eye(camera)[2])
    hole_px = pick_tube.RACK_HOLE_MM / 2 * focal / (height - top)
    tube_px = pick_tube.TUBE_RADIUS_MM * focal / (height - cap_top)
    k = rack["seen_hole"].index(hole)
    foot, cap = camera_calib.to_pixel(np.array([[*before[k], top], [*before[k], cap_top]]), camera)
    keep = [i for i in range(len(before))
            if i != k and pick_tube._to_segment(pixels[i], foot, cap) > hole_px + tube_px]
    seen = {}
    for rim in pick_tube.rim_holes(image, [pixels[i] for i in keep], hole_px):
        gaps = np.linalg.norm(pixels[keep] - rim["centre"], axis=1)
        j = int(np.argmin(gaps))
        if gaps[j] < hole_px / 2 and int(rim["used"].sum()) >= MIN_RIM_POINTS:
            seen[keep[j]] = rim["centre"]
    index = sorted(seen)
    now = camera_calib.to_table(np.array([seen[i] for i in index]).reshape(-1, 2), top, camera)
    used = list(range(len(index)))
    while len(used) >= MIN_HOLES:
        turn, shift = rigid(before[[index[u] for u in used]], now[used])
        miss = np.linalg.norm(before[[index[u] for u in used]] @ turn.T + shift - now[used], axis=1)
        if miss.max() <= FIT_GATE_MM:
            moved = float(np.linalg.norm(before @ turn.T + shift - before, axis=1).max())
            return {"centre": turn @ before[k] + shift, "holes_used": len(used),
                    "fit_rms_mm": float(np.sqrt(np.mean(miss**2))), "moved_mm": moved}
        used.pop(int(np.argmax(miss)))
    raise SystemExit(f"空の棚の読みに重なる穴が {MIN_HOLES} 個そろいません（隠れていない穴 {len(index)} 個）")


def cap_reading(image: np.ndarray, camera: dict, cap_top: float) -> dict:
    """蓋の目印の中心（画素と、蓋の上の高さの面の上の机の座標）、向き、2 辺の長さ。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found = {key: corners for key, corners in camera_calib.find_markers(gray).items() if key in CAP_IDS}
    if len(found) != 1:
        raise SystemExit(f"蓋の目印が {len(found)} 枚写っています（1 枚のはず）")
    key, corners = next(iter(found.items()))
    on_cap = camera_calib.to_table(corners, cap_top, camera)
    sides = [float(np.linalg.norm(on_cap[(i + 1) % 4] - on_cap[i])) for i in range(4)]
    first = on_cap[1] - on_cap[0]
    centre = corners.mean(axis=0)
    return {"id": key, "px": centre, "desk": camera_calib.to_table(centre[None], cap_top, camera)[0],
            "deg": math.degrees(math.atan2(first[1], first[0])),
            "across_mm": (sides[0] + sides[2]) / 2, "down_mm": (sides[1] + sides[3]) / 2}


def row_for(path: Path, rack: dict, cap_top: float) -> dict:
    """写真 1 枚の読み（記録の 1 行）。"""
    named = re.search(r"seated_h(\d+)", path.name)
    if named is None:
        raise SystemExit(f"{path.name}：名前に seated_h番号 がありません")
    hole = int(named.group(1))
    image = cv2.imread(str(path))
    camera = pick_tube.desk_camera(image)
    centre = hole_now(image, camera, rack, hole, cap_top)
    cap = cap_reading(image, camera, cap_top)
    seen_from = eye(camera)
    off = cap["desk"] - centre["centre"]
    out = centre["centre"] - seen_from[:2]  # カメラの真下から穴へ（外向き）
    r = float(np.linalg.norm(out))
    clock = re.match(r"(\d{6})_", path.name)
    when = (datetime.strptime(path.parent.name + clock.group(1), "%Y%m%d%H%M%S").isoformat()
            if clock and re.fullmatch(r"\d{8}", path.parent.name) else "")
    offsets = camera["marker_offsets_mm"]
    return {"photo": path.name, "time": when, "hole": hole, "marker_id": cap["id"],
            "cap_px_x": round(float(cap["px"][0]), 2), "cap_px_y": round(float(cap["px"][1]), 2),
            "cap_top_mm": cap_top, "cap_x": round(float(cap["desk"][0]), 3),
            "cap_y": round(float(cap["desk"][1]), 3),
            "hole_x": round(float(centre["centre"][0]), 3), "hole_y": round(float(centre["centre"][1]), 3),
            "off_x": round(float(off[0]), 3), "off_y": round(float(off[1]), 3),
            "off_mm": round(float(np.linalg.norm(off)), 3), "eye_x": round(float(seen_from[0]), 2),
            "eye_y": round(float(seen_from[1]), 2), "eye_z": round(float(seen_from[2]), 2),
            "r_mm": round(r, 1),
            "radial_mm": round(float(off @ out / r), 3),
            "tangential_mm": round(float((out[0] * off[1] - out[1] * off[0]) / r), 3),
            "marker_deg": round(cap["deg"], 2), "across_mm": round(cap["across_mm"], 3),
            "down_mm": round(cap["down_mm"], 3), "holes_used": centre["holes_used"],
            "fit_rms_mm": round(centre["fit_rms_mm"], 3), "rack_moved_mm": round(centre["moved_mm"], 3),
            "repose_rms_px": camera["repose_rms_px"], "marker_worst_mm": max(offsets.values())}


def solve(rows: list[dict]) -> dict:
    """目印の貼りずれ（目印の向きの座標、mm）と、穴ごとの蓋の軸のずれ（机の座標、mm）を同時に解く。

    写真 i（穴 k、目印の向き θ）の、蓋の読みと穴の中心の差 = 穴 k の軸のずれ + 回転(θ) × 貼りずれ。
    2 枚以上撮った穴だけを使う（1 枚の穴では、軸のずれが差をすべて吸う）。"""
    counts: dict[int, int] = {}
    for row in rows:
        counts[int(row["hole"])] = counts.get(int(row["hole"]), 0) + 1
    holes = sorted(hole for hole, count in counts.items() if count >= 2)
    used = [row for row in rows if int(row["hole"]) in holes]
    if not used:
        raise SystemExit("2 枚以上撮った穴がありません（貼りずれを分けられない）")
    design, wanted = [], []
    for row in used:
        angle = math.radians(float(row["marker_deg"]))
        k = holes.index(int(row["hole"]))
        turns = ((math.cos(angle), -math.sin(angle)), (math.sin(angle), math.cos(angle)))
        for axis, turn in enumerate(turns):
            line = np.zeros(2 + 2 * len(holes))
            line[:2] = turn
            line[2 + 2 * k + axis] = 1.0
            design.append(line)
            wanted.append(float(row["off_x" if axis == 0 else "off_y"]))
    design, wanted = np.array(design), np.array(wanted)
    found, *_ = np.linalg.lstsq(design, wanted, rcond=None)
    left = (wanted - design @ found).reshape(-1, 2)
    return {"sticker": found[:2], "holes": holes, "axis": found[2:].reshape(-1, 2),
            "left": np.linalg.norm(left, axis=1), "rows": used}


def at_height(row: dict, cap_top: float) -> dict:
    """記録した読みを、蓋の上の高さを cap_top にしたときの読みに直す（カメラから見て相似に縮む）。"""
    seen_from = np.array([float(row["eye_x"]), float(row["eye_y"]), float(row["eye_z"])])
    ratio = (seen_from[2] - cap_top) / (seen_from[2] - float(row["cap_top_mm"]))
    cap = seen_from[:2] + (np.array([float(row["cap_x"]), float(row["cap_y"])]) - seen_from[:2]) * ratio
    off = cap - np.array([float(row["hole_x"]), float(row["hole_y"])])
    return {**row, "cap_top_mm": cap_top, "off_x": off[0], "off_y": off[1],
            "across_mm": float(row["across_mm"]) * ratio, "down_mm": float(row["down_mm"]) * ratio}


def summary(path: Path, cap_top: float | None, marker: list[float] | None) -> None:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if cap_top is not None:
        rows = [at_height(row, cap_top) for row in rows]
    print(f"== {path.name}：写真 {len(rows)} 枚、蓋の上の高さ {rows[0]['cap_top_mm']} mm として読む")
    found = solve(rows)
    sticker = found["sticker"]
    print(f"目印の貼りずれ（目印の向きの座標）：({sticker[0]:+.2f}, {sticker[1]:+.2f}) mm、"
          f"大きさ {np.linalg.norm(sticker):.2f} mm")
    print("穴  真下から[mm]  軸のずれ x, y[mm]  大きさ  外向き  横向き")
    radial, reach = [], []
    for k, hole in enumerate(found["holes"]):
        first = next(row for row in found["rows"] if int(row["hole"]) == hole)
        seen_from = np.array([float(first["eye_x"]), float(first["eye_y"])])
        out = np.array([float(first["hole_x"]), float(first["hole_y"])]) - seen_from
        r = float(np.linalg.norm(out))
        axis = found["axis"][k]
        along = float(axis @ out / r)
        across = float((out[0] * axis[1] - out[1] * axis[0]) / r)
        radial.append(along)
        reach.append(r)
        print(f"{hole:2d}  {r:6.0f}  {axis[0]:+6.2f} {axis[1]:+6.2f}  {np.linalg.norm(axis):5.2f}"
              f"  {along:+6.2f}  {across:+6.2f}")
    left = found["left"]
    print(f"同じ穴の写真どうしで、貼りずれと軸のずれで説明しきれない残り："
          f"rms {np.sqrt(np.mean(left**2)):.2f} mm、最大 {left.max():.2f} mm")
    if len(reach) >= 3:
        slope, base = np.polyfit(reach, radial, 1)
        depth = float(np.mean([float(row["eye_z"]) for row in rows])) - float(rows[0]["cap_top_mm"])
        print(f"外向きのずれの、真下からの距離への傾き：100 mm あたり {slope * 100:+.2f} mm"
              f"（蓋の上の高さを {slope * depth:+.1f} mm 読み違えたときの形。切片 {base:+.2f} mm）")
    if marker:
        heights = []
        for row in rows:
            z = float(row["eye_z"])
            for true, read in zip(marker, (float(row["across_mm"]), float(row["down_mm"])), strict=True):
                heights.append(z - (z - float(row["cap_top_mm"])) * true / read)
        print(f"目印の辺（定規 {marker[0]} × {marker[1]} mm）から読んだ蓋の上の高さ："
              f"平均 {np.mean(heights):.1f} mm、範囲 {min(heights):.1f}〜{max(heights):.1f} mm")


def shoot(label: str) -> None:
    """Pi の上で、測る写真を 1 枚撮って残す（PNG）。"""
    image = pick_tube.camera_lock.measuring_frame()  # 固定できなければ、撮らずに止まる
    now = datetime.now()
    folder = pick_tube.LOOKS / f"{now:%Y%m%d}"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{now:%H%M%S}_seated_{label}.png"
    cv2.imwrite(str(folder / name), image)
    print(name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", nargs="*", type=Path, help="読む写真（名前に seated_h番号）")
    parser.add_argument("--shoot", help="Pi の上で撮る写真の名前（h18、empty など）")
    parser.add_argument("--cap-top", type=float, default=None,
                        help=f"蓋の上の、机からの高さ[mm]（既定 {pick_tube.RACK_CAP_TOP_MM:.0f}、定規の値）")
    parser.add_argument("--summary", nargs="?", const="", default=None,
                        help="記録をまとめる（既定は今日の記録）")
    parser.add_argument("--marker", type=float, nargs=2, help="蓋の目印の 2 辺 across、down[mm]（定規の値）")
    args = parser.parse_args()
    if args.shoot:
        shoot(args.shoot)
        return
    record = pick_tube.ROOT / "data" / "raw" / f"seated_cap_{datetime.now():%Y%m%d}.csv"
    if args.summary is not None:
        summary(Path(args.summary) if args.summary else record, args.cap_top, args.marker)
        return
    rack = pick_tube.rack_state()
    fresh = not record.exists() or record.stat().st_size == 0
    done = set() if fresh else {row["photo"] for row in csv.DictReader(record.open(encoding="utf-8"))}
    cap_top = args.cap_top if args.cap_top is not None else pick_tube.RACK_CAP_TOP_MM
    with record.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if fresh:
            writer.writeheader()
        for path in args.photos:
            if path.name in done:
                print(f"{path.name}：記録済み")
                continue
            row = row_for(path, rack, cap_top)
            writer.writerow(row)
            done.add(path.name)
            print(f"{path.name}：{row['hole']} 番の穴（真下から {row['r_mm']:.0f} mm）、蓋 − 穴 "
                  f"({row['off_x']:+.2f}, {row['off_y']:+.2f}) = {row['off_mm']:.2f} mm（外向き "
                  f"{row['radial_mm']:+.2f}、横向き {row['tangential_mm']:+.2f}）、"
                  f"目印の向き {row['marker_deg']:.0f}°、"
                  f"辺 {row['across_mm']:.2f} × {row['down_mm']:.2f} mm、"
                  f"棚の動き {row['rack_moved_mm']:.2f} mm"
                  f"（穴 {row['holes_used']} 個、残差 {row['fit_rms_mm']:.2f} mm）")
    print(f"書きました: {record}")


if __name__ == "__main__":
    main()
