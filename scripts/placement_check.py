"""チューブを置き直したときの、位置と向きのばらつきを測る。腕は動かさず、サーボも読まない（カメラだけ）。

模倣学習の配置（train / dev / eval）の間をどれだけ離すかを、この実測から決める（2026-11-16 の取り決め）。
Pi の上の端末で流す。腕は待機の場所で、皿を隠していないこと。

    python scripts/placement_check.py --label A          （置き方の名前。同じ印に置き直す回は同じ名前）

Enter で 1 枚撮る（置き直したあと）。s と Enter は、動かさずにもう一度撮る（検出そのものの揺れを見る）。
q と Enter で終わる。1 枚ごとに data/raw/placement_日付.csv に 1 行足し、ここまでのばらつきを出す。
写真は ~/so101-looks/日付/ に残す（部屋が写るので、リポジトリの外）。

検出は scripts/pick_tube.py と同じ（青い蓋と胴の縁。チューブの中心と蓋の向き）。皿の上にチューブが 1 本だけの
ときに値を残し、0 本や 2 本以上なら、本数だけを残す。
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import episode_log as el  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("time", "label", "shot", "kind", "tubes", "forward", "left", "yaw_deg", "photo")
KINDS = {"": "replaced", "s": "still"}  # 押したキー → 撮り方


def row_for(tubes: list[dict], label: str, shot: int, kind: str, photo: str, when: str) -> dict:
    """1 枚の結果の行。チューブが 1 本のときだけ、中心[mm] と蓋の向き[度]を入れる。"""
    one = tubes[0] if len(tubes) == 1 else None
    return {"time": when, "label": label, "shot": shot, "kind": kind, "tubes": len(tubes),
            "forward": "" if one is None else round(float(one["forward"]), 2),
            "left": "" if one is None else round(float(one["left"]), 2),
            "yaw_deg": "" if one is None else round(math.degrees(float(one["yaw"])), 2), "photo": photo}


def spread(rows: list[dict], kind: str) -> dict | None:
    """同じ撮り方の行の、ばらつき（標準偏差と、最大と最小の差）。
    向きは、最初の値のまわりで ±180° に直して見る。"""
    picked = [row for row in rows if row["kind"] == kind and row["forward"] != ""]
    if len(picked) < 2:
        return None
    forward = np.array([float(row["forward"]) for row in picked])
    left = np.array([float(row["left"]) for row in picked])
    yaw = np.array([float(row["yaw_deg"]) for row in picked])
    yaw = (yaw - yaw[0] + 180.0) % 360.0 - 180.0
    return {"n": len(picked),
            "forward_sd": float(forward.std(ddof=1)), "left_sd": float(left.std(ddof=1)),
            "yaw_sd": float(yaw.std(ddof=1)),
            "forward_range": float(np.ptp(forward)), "left_range": float(np.ptp(left)),
            "yaw_range": float(np.ptp(yaw))}


def describe(result: dict | None, kind: str) -> str:
    if result is None:
        return f"{kind}：2 枚以上そろうと、ばらつきを出します"
    return (f"{kind}（{result['n']} 枚）：前 {result['forward_sd']:.2f}、左 {result['left_sd']:.2f} mm、"
            f"向き {result['yaw_sd']:.2f}°（標準偏差）／幅 前 {result['forward_range']:.1f}、"
            f"左 {result['left_range']:.1f} mm、向き {result['yaw_range']:.1f}°")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help="置き方の名前（同じ印に置き直す回は同じ名前）")
    args = parser.parse_args()

    import camera_lock
    import pick_tube

    path = ROOT / "data" / "raw" / f"placement_{datetime.now():%Y%m%d}.csv"
    writer = el.RowWriter(path, FIELDS, flush_every=1)
    rows: list[dict] = []
    print(f"記録：{path}\n置き直したら Enter、動かさずに撮り直すなら s、終わるなら q")
    try:
        while True:
            key = input(f"[{len(rows) + 1} 枚目] ").strip().lower()
            if key == "q":
                break
            if key not in KINDS:
                print("Enter、s、q のどれかを押してください")
                continue
            image = camera_lock.measuring_frame()
            tubes = [pick_tube.in_arm(tube) for tube in pick_tube.find_tubes(image)]
            photo = pick_tube.save_look(image, f"placement_{args.label}")
            row = row_for(tubes, args.label, len(rows) + 1, KINDS[key], photo, f"{datetime.now():%H:%M:%S}")
            writer.write(row)
            rows.append(row)
            if row["tubes"] != 1:
                print(f"  チューブが {row['tubes']} 本に見えます（値は残しません）。写真：{photo}")
                continue
            print(f"  前 {row['forward']:.1f}、左 {row['left']:.1f} mm、"
                  f"向き {row['yaw_deg']:.1f}°（{KINDS[key]}）")
            print("  " + describe(spread(rows, "replaced"), "置き直し"))
            print("  " + describe(spread(rows, "still"), "動かさずに撮り直し"))
    finally:
        writer.close()
    print(f"終わりました：{path}")


if __name__ == "__main__":
    main()
