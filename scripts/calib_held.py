"""縦に持ったチューブの蓋の目印を真上のカメラで見て、差し込む姿勢での腕のずれを測る（データを集めるだけ）。
Pi で動かす。

皿のチューブを、棚へ持っていくときと同じ持ち方（蓋の側へ RACK_SHIFT_MM ずらす）でつかみ、縦に起こして、
工具を水平にしたまま、場所と高さを変えた所で順に止まる。止まるたびに、関節の読みと写真を残し、蓋に貼った
小さい ArUco（10〜13 番）の中心の画素を読む。最後に、起こした所を通って、つかんだ所へ寝かせて戻す。

知りたいのは、差し込むときの爪とチューブの位置（爪の先端の近く）。工具を下に向けた姿勢で見えるグリッパの面に
目印を貼ると、爪の先端から 5〜10 cm 離れ、手首の角度のずれが写らない（2026-10-21）。蓋の目印は
チューブそのものの点で、手首から遠いので、手首のずれもよく写る。傾きは測れない（小さい目印の向きからは
1〜3° の誤差で、要る精度に足りない。2026-10-21 に机の目印で確かめた）。

止まる所は、腕のモデルで縦に持てる所（pick_tube.rack_plan と同じ計算）のうち、持ったチューブの下の端が、
どこでも机から CLEAR_MM 以上ある所。棚の上の板（55 mm）より 25 mm 上なので、棚や皿の場所によらず当たらない
（棚も皿も、腕のモデルにはない）。止まる所の間は、先端がまっすぐ動く（pick_place_run.py）ので、その途中も
同じ高さを保つかを、モデルで確かめてから動く。

    python scripts/calib_held.py              止まる所の一覧と、経路の検査だけ（腕は動かない）
    python scripts/calib_held.py --run        つかんで、順に止まり、撮って、戻す

記録：data/raw/calib_held_日時.csv（止まった所ごとに、関節の読み、指令、目印の画素、机の目印のずれ）と、
data/raw/calib_held_日時_markers.json（写真ごとの、机の目印と蓋の目印の 4 つの角の画素。カメラのゆっくりした
ずれを、写真ごとに直すため）。写真は ~/so101-looks/calib_held_日時/（部屋が写るので、リポジトリの外）。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_calib  # noqa: E402
import pick_tube as pt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAR_MM = 80.0  # 持ったチューブの下の端の、机からの高さの下限（棚の上の板 55 mm ＋ 25 mm）
RADII_MM = (285.0, 315.0, 345.0, 375.0, 400.0)  # 狙いの点の、旋回軸からの距離
BEARINGS_DEG = tuple(range(-70, 51, 10))  # 狙いの点の向き（前から左へ）
HEIGHTS_MM = (165.0, 195.0, 225.0)  # 工具の先端の高さ
WOBBLE_DEG = 8.0  # 1 つおきに、工具の傾きとひねりをこれだけずらす（手首の量を見分けやすくする）
CAP_IDS = (10, 11, 12, 13)  # 蓋に貼る小さい ArUco の番号
# 机の目印の中心が、記録した位置からこれ以上ずれていたら、カメラが動いた（ぶつかった）とみなして止まる。
# 物に触れていなくても、1 時間ほどで 0.2〜0.47 mm ずれていく（2026-10-21）ので、それより大きくとる。
# 写真ごとの目印の角は記録に残すので、ゆっくりしたずれは、解析のときに写真ごとに直せる
DESK_DRIFT_MM = 1.0
IMAGE_MARGIN_PX = 40
POSE_FILE = ROOT / "data" / "raw" / "camera_pose_20261021.json"
FIELDS = ("measured_at", "pose", "label", "target_forward", "target_left", "height", "pitch", "roll",
          *(f"raw{k}" for k in range(1, 7)), *(f"cmd{k}" for k in range(1, 7)),
          "cap_id", "cap_u", "cap_v", "cap_side_px", *(f"c{k}{a}" for k in range(1, 5) for a in "uv"),
          "desk_drift_mm", "image", "use")


def tube_points(forward: float, left: float, height: float, roll: float, pitch: float, shift: float,
                model, data) -> tuple[np.ndarray, np.ndarray]:
    """この工具の姿勢で持ったチューブの、下の端と蓋の上の点（腕の座標 mm、z は机から）。"""
    axis, held, _ = pt._held_axis(forward, left, height, roll, pitch, model, data)
    up = axis if axis[2] > 0 else -axis
    below = pt._grip_from_tip(shift)
    return held - up * below, held + up * (pt.TUBE_LENGTH_MM - below)


def candidate_poses(roll: float, shift: float, model, data, heights=HEIGHTS_MM, radii=RADII_MM,
                    clear: float = CLEAR_MM) -> list[dict]:
    """縦に持てて、チューブの下の端が clear 以上で、蓋が画像に入る所。高さごとに、向きの順に並べる。"""
    camera = pt.camera()
    poses = []
    for height in heights:
        for bearing in BEARINGS_DEG:
            for radius in radii:
                target = (radius * math.cos(math.radians(bearing)), radius * math.sin(math.radians(bearing)))
                placed = pt.rack_plan(target, roll, shift, model, data)
                if placed["lean_deg"] > pt.RACK_LEAN_DEG or placed["residual_mm"] > 1.0:
                    continue
                k = len(poses)
                wobble = WOBBLE_DEG if k % 2 else -WOBBLE_DEG
                pitch = placed["pitch"] + (wobble if k % 4 < 2 else 0.0)
                twist = placed["roll"] + (wobble if k % 4 >= 2 else 0.0)
                at = (placed["forward"], placed["left"], height)
                if not pt.reachable_upright(*at, twist, model, data, pitch):
                    continue
                low, cap = tube_points(*at, twist, pitch, shift, model, data)
                if low[2] < clear:
                    continue
                u, v = pt.camera_align.project(cap[None, :], camera)[0]
                if not (IMAGE_MARGIN_PX <= u <= 1280 - IMAGE_MARGIN_PX
                        and IMAGE_MARGIN_PX <= v <= 720 - IMAGE_MARGIN_PX):
                    continue
                poses.append({"forward": placed["forward"], "left": placed["left"], "height": height,
                              "pitch": round(pitch, 1), "roll": round(twist, 1), "bearing": bearing,
                              "radius": radius, "target": target, "low": float(low[2])})
    return poses


def serpentine(poses: list[dict]) -> list[dict]:
    """高さごとに、向き（と距離）の順に並べ、1 つおきの高さで逆順にする。次の点へ近い所から移る。"""
    ordered = []
    for k, height in enumerate(sorted({p["height"] for p in poses})):
        band = sorted((p for p in poses if p["height"] == height), key=lambda p: (p["bearing"], p["radius"]))
        ordered += band if k % 2 == 0 else band[::-1]
    return ordered


def mark_uses(poses: list[dict], every: int) -> list[dict]:
    """every か所に 1 か所を、当てはめに使わない確かめ用（use = check）にする。残りは fit。every が 0 なら
    全部 fit。確かめ用は並びの中に散らす（高さや向きの片寄りが出ないように、並べた順に等間隔で選ぶ）。"""
    return [{**pose, "use": "check" if every and k % every == every - 1 else "fit"}
            for k, pose in enumerate(poses)]


def with_revisits(poses: list[dict]) -> list[dict]:
    """最初の所に、途中と最後でもう一度戻る（use = revisit）。同じ所で写りが変われば、爪の中でチューブが
    滑ったか、カメラや机が動いた。変わらなければ、その差が、同じ所での純粋なぶれの大きさになる。"""
    if not poses:
        return poses
    again = {**poses[0], "use": "revisit"}
    middle = len(poses) // 2
    return [*poses[:middle], again, *poses[middle:], again]


def thin(poses: list[dict], count: int) -> list[dict]:
    """並びを保ったまま、count 個に間引く（等間隔に選ぶ）。"""
    if len(poses) <= count:
        return poses
    keep = np.linspace(0, len(poses) - 1, count).round().astype(int)
    return [poses[k] for k in sorted(set(keep))]


def path_lowest(a: dict, b: dict, shift: float, model, data, steps: int = 10) -> float:
    """a から b へ、先端がまっすぐ、傾きとひねりも一緒に変わって動く間の、チューブの下の端の最も低い高さ。"""
    lowest = math.inf
    for k in range(steps + 1):
        t = k / steps
        point = {key: a[key] + (b[key] - a[key]) * t
                 for key in ("forward", "left", "height", "pitch", "roll")}
        low, _ = tube_points(point["forward"], point["left"], point["height"], point["roll"], point["pitch"],
                             shift, model, data)
        lowest = min(lowest, float(low[2]))
    return lowest


def commands_in(output: str, label: str) -> dict[int, int]:
    """pick_place_run.py が表に出した、その手順の指令の生値（「1:2603 2:2285 …」）。"""
    for line in output.splitlines():
        if line.startswith(label + " ") or line.startswith(label + "\t"):
            return {int(k): int(v) for k, v in re.findall(r"(\d):(\d+)", line)}
    return {}


def desk_drift(gray: np.ndarray, reference: dict) -> float | None:
    """机の目印の中心が、記録した位置から何 mm ずれて見えるか（見えた目印のうち最大）。なければ None。"""
    seen = camera_calib.find_markers(gray)
    moved = [np.linalg.norm((camera_calib.to_table(seen[int(key)], 0.0, reference)
                             - np.array(before)).mean(axis=0))
             for key, before in reference["markers_mm"].items() if int(key) in seen]
    return float(max(moved)) if moved else None


def quiet_call(args: list[str], log: Path) -> str:
    """pick_place_run.py を呼び、出力は記録のファイルにだけ書く（止まるたびに長い表が出るため）。"""
    env = {**os.environ, "SO101_ON_PI": "1"} if pt.ON_PI else dict(os.environ)
    done = subprocess.run(args, capture_output=True, text=True, env=env)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(done.stdout + done.stderr + "\n")
    if done.returncode != 0:
        raise SystemExit(done.stderr.strip() or done.stdout.strip()[-800:]
                         or "pick_place_run.py が途中で止まりました")
    return done.stdout


def cap_marker(gray: np.ndarray) -> tuple[int, np.ndarray] | None:
    """蓋の目印（CAP_IDS のどれか）の番号と、4 つの角の画素。"""
    for key, corners in camera_calib.find_markers(gray).items():
        if key in CAP_IDS:
            return key, corners
    return None


# つかんだチューブと止まる所（途中で止まったら --resume で続ける）
CONTEXT = pt.LOOKS / "calib_held_context.json"


def plain(value):
    """json に書ける形（numpy の数や tuple を、ふつうの数と list に）。"""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value.item() if isinstance(value, np.generic) else value


def main() -> None:
    import cv2
    import safe_move
    from repeatability import _scene

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="実際に動かす（既定は計画と検査の表示だけ）")
    parser.add_argument("--poses", type=int, default=30, help="止まる所の数（起こす所と戻る所を除く）")
    parser.add_argument("--heights", type=float, nargs="+", default=HEIGHTS_MM, metavar="mm",
                        help="工具の先端の高さ（既定 " + " ".join(f"{h:g}" for h in HEIGHTS_MM)
                             + "）。差し込む高さ（90〜135 mm）まで合わせるときは下げる")
    parser.add_argument("--radii", type=float, nargs="+", default=RADII_MM, metavar="mm",
                        help="狙いの点の、旋回軸からの距離")
    parser.add_argument("--clear", type=float, default=CLEAR_MM, metavar="mm",
                        help=f"持ったチューブの下の端の、机からの高さの下限（既定 {CLEAR_MM:g}。"
                             "棚の上の板 ＋ 25 mm）。下げるときは、棚をどけ、下の端が通る所に物がないことを"
                             "確かめてから")
    parser.add_argument("--check-every", type=int, default=4, metavar="N",
                        help="N か所に 1 か所を、当てはめに使わない確かめ用にする（0 で使わない）")
    parser.add_argument("--no-revisit", action="store_true",
                        help="最初の所へ、途中と最後にもう一度戻るのをやめる")
    parser.add_argument("--resume", action="store_true",
                        help=f"チューブを縦に持ったまま止まっているとき、{CONTEXT.name} から続ける")
    parser.add_argument("--at", type=int, default=1, metavar="N",
                        help="--resume のとき、腕が今いる所（見せるN）。既定は起こした所（1）")
    args = parser.parse_args()
    # Pi の上で関節を読むときは、ssh ではなく、その場で読む（pick_tube の attempt と同じ。
    # 2026-10-21 の 1 回目は、これを忘れて、起こした所で止まった）
    safe_move.ON_PI = pt.ON_PI
    read_raw = safe_move.read_raw

    model, data = _scene()
    recorded = json.loads(POSE_FILE.read_text(encoding="utf-8"))
    image = pt.capture()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    since = desk_drift(gray, recorded)
    if since is None:
        raise SystemExit("机の目印が写っていません")
    # 格子の写真のときからのずれは、目印からカメラの位置と向きを求め直して消す。止まるかどうかは、
    # この実行の始めからのずれで決める（ぶつかったときに気づくため）
    reference = camera_calib.repose(recorded, camera_calib.find_markers(gray))
    height = camera_calib.camera_height(reference)
    print(f"== 机の目印：格子の写真のときから最大 {since:.2f} mm ずれていたので、目印からカメラの位置と向きを"
          f"求め直した（目印 {reference['reposed_markers']} 個、高さ {height:.1f} mm）")
    if args.resume:
        if not args.run:
            raise SystemExit("--resume は --run と一緒に使います（続きを動かす）")
        context = json.loads(CONTEXT.read_text(encoding="utf-8"))
        chosen, place, roll, shift, route = (context[key]
                                             for key in ("chosen", "place", "roll", "shift", "route"))
        poses = route[1:-1]
        print(f"== {CONTEXT} から続ける：止まる所 {len(poses)} か所。"
              "チューブは起こした所で持っているとみなす")
    else:
        missed: list = []
        seen = [pt.in_arm(tube) for tube in pt.find_tubes(image, missed=missed)]
        if missed:  # 位置の分からないチューブがあると、腕の道がそれに当たるかを確かめられない
            raise SystemExit(f"蓋は見えるのに、チューブの向きを決められないものが {len(missed)} 個あります"
                             "（腕に隠れている、蓋同士がくっついている、など）。置き直してください")
        if not seen:
            raise SystemExit("皿の上にチューブが見つかりません")
        shifts = (pt.RACK_SHIFT_MM, pt.RACK_SHIFT_MM + 10.0)
        plans = [pt.plan(tube, [other for other in seen if other is not tube], model, data, shifts)
                 for tube in seen]
        possible = [p for p in plans if p is not None]
        if not possible:
            raise SystemExit("つかめるチューブがありません")
        chosen = min(possible, key=lambda p: math.hypot(p["forward"] - pt.RACK_TILT_POINT[0],
                                                        p["left"] - pt.RACK_TILT_POINT[1]))
        roll = pt.stand_roll(chosen, model, data)
        shift = chosen["shift"]
        print(f"== つかむ：前 {chosen['tube_forward']:.0f} 左 {chosen['tube_left']:.0f} mm のチューブ"
              f"（蓋の側へ {shift:.0f} mm ずらして持つ）。縦に起こすひねり {roll:+.0f}°")
        candidates = candidate_poses(roll, shift, model, data, args.heights, args.radii, args.clear)
        poses = mark_uses(thin(serpentine(candidates), args.poses), args.check_every)
        if len(poses) < 10:
            raise SystemExit(f"止まれる所が {len(poses)} か所しかありません")
        if not args.no_revisit:
            poses = with_revisits(poses)
        first = pt.rack_plan(pt.RACK_TILT_POINT, roll, shift, model, data)
        tilt_point = {"forward": pt.RACK_TILT_POINT[0], "left": pt.RACK_TILT_POINT[1],
                      "height": pt.RACK_APPROACH_HEIGHT, "pitch": first["pitch"], "roll": first["roll"]}
        route = [tilt_point, *poses, tilt_point]  # 起こした所を通って、行きも帰りも同じ道で寝かせる
        # つかんだ所の近くへ寝かせて戻す。つかむと、チューブは固定の爪まで寄る（先端から HELD_OFFSET_MM の
        # 所に来る）ので、その分だけ、放すときの先端をチューブの軸に近づける（pick_tube の --stand と同じ）
        yaw = math.radians(chosen["tube_yaw_deg"])
        held_at = (np.array([chosen["tube_forward"], chosen["tube_left"]])
                   + np.array([math.cos(yaw), math.sin(yaw)]) * shift)
        away = np.array([chosen["forward"], chosen["left"]]) - held_at
        back = held_at + away / np.linalg.norm(away) * pt.HELD_OFFSET_MM
        place = {"forward": float(back[0]), "left": float(back[1]), "roll": chosen["roll"]}
    lowest = min(path_lowest(a, b, shift, model, data) for a, b in zip(route, route[1:], strict=False))
    checks = sum(p.get("use") == "check" for p in poses)
    revisits = sum(p.get("use") == "revisit" for p in poses)
    print(f"== 止まる所 {len(poses)} か所（起こす所の前後を除く。確かめ用 {checks}、戻る所 {revisits}）。"
          f"チューブの下の端の最も低い所は、止まる所の間も含めて机から {lowest:.0f} mm"
          f"（下限 {args.clear:.0f}）")
    if lowest < args.clear - 5.0:
        raise SystemExit("止まる所の間で、チューブの下の端が低くなりすぎます")
    for k, pose in enumerate(poses, start=2):
        print(f"  見せる{k:<3} 狙い 前 {pose['target'][0]:6.1f} 左 {pose['target'][1]:6.1f}  "
              f"工具の高さ {pose['height']:5.0f}  傾き {pose['pitch']:5.1f}  ひねり {pose['roll']:6.1f}  "
              f"チューブの下の端 {pose['low']:5.0f} mm")

    shows = [(p["forward"], p["left"], p["height"], p["pitch"], p["roll"], 0.0) for p in route]

    def command(until: str | None, start_at: str | None, points: list = shows) -> list[str]:
        return pt.command(chosen, run=args.run, place=place, standby=pt.STANDBY, standby_end=pt.STANDBY,
                          shows=points, until=until, start_at=start_at)

    if not args.run:
        pt.call(command(None, None))  # 全部の区間を検査するだけ
        print("== 確認のみです。動かすには --run を付けてください")
        return

    if not args.resume:
        CONTEXT.write_text(json.dumps(plain({"chosen": chosen, "place": place, "roll": roll, "shift": shift,
                                             "route": route}), ensure_ascii=False) + "\n", encoding="utf-8")
    now = datetime.now()
    folder = pt.LOOKS / f"calib_held_{now:%Y%m%d_%H%M}"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "pick_place_run.log"
    path = ROOT / "data" / "raw" / f"calib_held_{now:%Y%m%d_%H%M}.csv"
    rows, stopped, corners_seen = [], False, {}
    first_stop = args.at if args.resume else 1
    if not 1 <= first_stop < len(route):
        raise SystemExit(f"--at は 1〜{len(route) - 1} です")
    try:
        for k in range(first_stop, len(route)):
            label = f"見せる{k}"
            # 1 か所目は、つかんで起こすところから。続きのときは、その所にもういるので、動かずに撮る
            # （pick_place_run.py は、1 つの点だけの区間（--from と --until が同じ）を流せない）
            if args.resume and k == first_stop:
                output = ""
            else:
                output = quiet_call(command(label, None if k == 1 else f"見せる{k - 1}"), log)
            time.sleep(0.5)  # 止まりきるのを待つ
            image = pt.capture()
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            raw = read_raw()
            name = f"pose_{k:02d}.png"
            cv2.imwrite(str(folder / name), image)
            found = cap_marker(gray)
            corners_seen[label] = {str(key): value.round(3).tolist()
                                   for key, value in camera_calib.find_markers(gray).items()}
            commanded = commands_in(output, label)
            drift = desk_drift(gray, reference)
            pose = route[k - 1]
            row = {"measured_at": datetime.now().isoformat(timespec="seconds"), "pose": k, "label": label,
                   "target_forward": round(pose["forward"], 1), "target_left": round(pose["left"], 1),
                   "height": pose["height"], "pitch": pose["pitch"], "roll": pose["roll"],
                   **{f"raw{j}": raw.get(j, "") for j in range(1, 7)},
                   **{f"cmd{j}": commanded.get(j, "") for j in range(1, 7)},
                   "desk_drift_mm": "" if drift is None else round(drift, 3), "image": name,
                   "use": pose.get("use", "tilt")}
            if found is not None:
                key, corners = found
                centre = corners.mean(axis=0)
                side = np.mean([np.linalg.norm(corners[i] - corners[(i + 1) % 4]) for i in range(4)])
                row.update({"cap_id": key, "cap_u": round(float(centre[0]), 2),
                            "cap_v": round(float(centre[1]), 2), "cap_side_px": round(float(side), 1),
                            **{f"c{i + 1}{a}": round(float(corners[i][j]), 2)
                               for i in range(4) for j, a in enumerate("uv")}})
            rows.append(row)
            seen_text = f"{row['cap_id']} 番（一辺 {row['cap_side_px']} 画素）" if found else "見えない"
            print(f"== {label}：目印 {seen_text}、グリッパ {raw.get(6)}", flush=True)
            if k == 1 and (found is None or raw.get(6, 0) < pt.HOLDING_ABOVE):
                why = "つかめていない" if raw.get(6, 0) < pt.HOLDING_ABOVE else "蓋の目印が読めない"
                print(f"== 起こした所で、{why}ので、ここで止めて寝かせて戻します")
                stopped = True
                break
            if drift is not None and drift > DESK_DRIFT_MM:  # 残りの所は撮らずに通り、寝かせて戻す
                print(f"== 机の目印が、この実行の始めから {drift:.2f} mm ずれました。"
                      "カメラが動いたようなので、ここで撮るのをやめます")
                break
    finally:  # 途中で止まっても、それまでの記録は残す（腕は、その所で保持したまま）
        markers_path = path.with_name(path.stem + "_markers.json")
        markers_path.write_text(json.dumps({"camera": POSE_FILE.name, "image_size": [1280, 720],
                                            "start_camera": {key: reference[key] for key in ("rvec", "tvec")},
                                            "photos": corners_seen}, ensure_ascii=False) + "\n",
                                encoding="utf-8")
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    if stopped:  # 起こした所から、ほかの所を通らずに寝かせて戻す
        quiet_call(command(None, "見せる1", points=shows[:1]), log)
    else:
        quiet_call(command(None, rows[-1]["label"]), log)  # 起こした所を通って寝かせて戻し、待機へ
    seen_count = sum(1 for row in rows if row.get("cap_id") not in (None, ""))
    print(f"== {len(rows)} か所で止まり、{seen_count} か所で蓋の目印を読みました。書きました: {path}")


if __name__ == "__main__":
    main()
