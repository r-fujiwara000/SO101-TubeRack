"""棚の穴を jog で教える順番と、教えた結果を、真上の写真に重ねた図と表にする（腕は動かさない）。

棚の置き方（data/raw/rack_*.json）ごとに 1 組を作る（いちばん新しい置き方と、教えた記録のある置き方）。
前の置き方で教えた点があれば、「前の置き方の点だけで当てた値」と正解の差も出す（棚を動かしても当たるか）。
- 図：真上の写真の穴の中心に、教える順番の数字を書く。教え終えた穴は緑、これからの穴は黄、腕が届かない穴は
  灰色の ×。順番は、離れた穴から先に回る（少ない数で、棚の広い範囲の対応が決まる）
- 表：順番ごとに、最初の計算（カメラで読んだ穴と腕のモデルからの狙い）と、jog で教えた正解と、その差

教えられる穴は、次の 2 つを両方満たす穴（どちらもモデルでの計算。実際に動かすときは、その場で検査し直す）。
- 縦に持ったまま、穴の上から底まで届く（pick_tube.py --rack --jog が穴を選ぶ条件と同じ）
- 放したあと、真上へ抜いて待機の場所へ戻る道が検査に通る（scripts/leave_rack.py）

    python scripts/teach_report.py --pull
        Pi から jog の記録と、いちばん新しい真上の写真を写してから作る（PC で流す）
    python scripts/teach_report.py --image ~/so101-looks/20261110/204715_rack_upright.jpg
        写真を指定する。指定しなければ、~/so101-looks/ のいちばん新しい *_rack_upright.jpg
    python scripts/teach_report.py --since 2026-11-10T21:00:00
        これより前の jog の記録は使わない（既定は jog.TAUGHT_SINCE。爪を直す前の記録を外す）

図と表は、既定でリポジトリの外（~/so101-looks/teach_report/）に書く（写真に部屋が写るため）。
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hole_map import POSE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path.home() / "so101-looks" / "teach_report"
# 教えるのをやめる目安：教えた穴から当てた位置と、jog の正解との横の差が、続けて STOP_RUN 穴、STOP_MM 以内
# （放すときの横の許し 8 mm の半分より小さく。2026-11-10）
STOP_MM, STOP_RUN = 3.0, 3
COLOURS = {"taught": (60, 170, 60), "todo": (0, 200, 255), "unusable": (150, 150, 150)}  # BGR


def teach_order(points: dict[int, tuple[float, float]]) -> list[int]:
    """教える順番（穴の番号の並び）。まず、いちばん離れた 2 穴。そのあとは、もう選んだ穴のどれからも
    いちばん遠い穴を足していく。同じ距離なら番号の小さいほう（いつ計算しても同じ順番になる）。"""
    keys = sorted(points)
    if len(keys) < 2:
        return keys

    def apart(a: int, b: int) -> float:
        return math.dist(points[a], points[b])

    pairs = ((a, b) for a in keys for b in keys if a < b)
    first = max(pairs, key=lambda pair: (apart(*pair), -pair[0], -pair[1]))
    order = list(first)
    while len(order) < len(keys):
        rest = [k for k in keys if k not in order]
        order.append(max(rest, key=lambda k: (min(apart(k, done) for done in order), -k)))
    return order


def usable_holes(rack: dict, model, data) -> tuple[dict[int, dict], dict[int, str]]:
    """教えられる穴（0 始まりの番号 → 放す深さの計画）と、教えられない穴（番号 → 理由）。"""
    import leave_rack
    import pick_place_run as runner
    import pick_tube as pt
    from arm import PAN_AXIS_X, TABLE_Z, solve_ik

    empty = {**rack, "filled": []}
    roll, shift = pt.RACK_STAND_ROLL_DEG, pt.RACK_SHIFT_MM
    plans, refused = {}, {}
    for k in range(len(rack["holes"])):
        if pt.rack_hole(empty, roll, shift, model, data, only=k) is None:
            refused[k] = "縦に持ったまま、底まで届かない"
            continue
        place = pt.rack_plan(tuple(rack["holes"][k]), roll, shift, model, data, pt.RACK_RELEASE_DEPTH_MM)
        runner.set_roll(model, data, place["roll"])
        target = [PAN_AXIS_X + place["forward"], place["left"], TABLE_Z + place["height"]]
        angles, _ = solve_ik(model, data, target, pitch_deg=place["pitch"])
        start = runner.to_raw(angles, pt.RACK_OPEN, place["roll"])
        try:
            legs, extra = leave_rack.plan(start, empty, model, data)
            issues = leave_rack.problems(start, legs, extra)
        except ValueError as error:
            issues = [str(error)]
        if issues:
            refused[k] = "戻る道が検査に通らない（" + issues[0] + "）"
        else:
            plans[k] = place
    return plans, refused


def compare(plan: dict, row: dict, model, data) -> dict:
    """最初の計算（plan）と、jog で教えた正解（row の関節の読み）の、工具の先端の位置・高さ・ひねり・傾き。"""
    import pick_tube as pt

    taught = pt.taught_place(plan, row, model, data)
    return {"plan": {key: plan[key] for key in POSE}, "taught": {key: taught[key] for key in POSE},
            "diff": {key: taught[key] - plan[key] for key in POSE}, "measured_at": row["measured_at"]}


def hole_pixels(image: np.ndarray, rack: dict) -> np.ndarray:
    """この写真で、棚の 25 穴の中心が写る所（画素）。写真の机の目印からカメラを求め直し、保存した穴の位置
    （机の座標、上の板の高さ）を写す。目印が読めなければ、棚を読んだときの画素をそのまま使う。"""
    import camera_calib
    import pick_tube as pt

    try:
        camera = pt.desk_camera(image)
    except SystemExit:
        seen = dict(zip(rack["seen_hole"], rack["seen_px"], strict=True))
        if len(seen) < len(rack["holes"]):
            raise SystemExit("写真の机の目印が読めず、棚を読んだときの記録にも見えていない穴が"
                             "あります") from None
        return np.array([seen[k + 1] for k in range(len(rack["holes"]))], float)
    points = [[x, y, pt.RACK_TOP_MM] for x, y in rack["holes_desk"]]
    return camera_calib.to_pixel(np.array(points, float), camera)


def draw(image: np.ndarray, pixels: np.ndarray, order: list[int], taught: set[int],
         refused: set[int]) -> np.ndarray:
    """写真の穴の中心に、教える順番の数字を書く。棚のまわりだけを切り出して、3 倍に拡大して返す。"""
    scale, pad = 3, 30
    x0, y0 = (max(0, int(v) - pad) for v in pixels.min(axis=0))
    x1, y1 = (int(v) + pad for v in pixels.max(axis=0))
    crop = cv2.resize(image[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    number = {hole: index + 1 for index, hole in enumerate(order)}
    for hole, (u, v) in enumerate(pixels):
        centre = (round((u - x0) * scale), round((v - y0) * scale))
        if hole in refused:
            for dx, dy in ((1, 1), (1, -1)):
                cv2.line(crop, (centre[0] - 12 * dx, centre[1] - 12 * dy),
                         (centre[0] + 12 * dx, centre[1] + 12 * dy), COLOURS["unusable"], 3, cv2.LINE_AA)
            continue
        colour = COLOURS["taught" if hole in taught else "todo"]
        cv2.circle(crop, centre, 22, colour, -1, cv2.LINE_AA)
        cv2.circle(crop, centre, 22, (0, 0, 0), 2, cv2.LINE_AA)
        text = str(number[hole])
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.putText(crop, text, (centre[0] - width // 2, centre[1] + height // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 0, 0), 2, cv2.LINE_AA)
    return crop


def table_rows(order: list[int], plans: dict[int, dict], taught: dict[int, list[dict]], model, data,
               guesses: dict[int, list[dict]] | None = None, cross: list[dict] | None = None,
               desk: list | None = None) -> list[dict]:
    """表の 1 行ずつ（順番の順）。教えた穴は、いちばん新しい行の正解と、最初の計算との差。関節の読み
    （最初の計算、正解）も付ける。

    guesses（hole_map.predictions の結果）を渡すと、その穴を教える前に「ほかの穴から当てた値」が残っていれば、
    当てた値（map）、当てた関節（map_raw）、使った穴（map_points）、正解との差（map_diff、横は map_lateral）
    も付ける。使うのは、教えた時刻より前で、いちばん新しい行。

    cross（ほかの置き方で教えた点。hole_map.training の結果）と desk（この棚の穴の机の座標）を渡すと、
    ほかの置き方の点だけで当てた値と正解の差（cross_diff、横は cross_lateral、点の数は cross_points）も
    付ける。こちらは、残してある値ではなく、今ある記録から計算し直した値。"""
    import hole_map

    rows = []
    for index, hole in enumerate(order):
        plan = plans[hole]
        entry = {"order": index + 1, "hole": hole + 1, "count": len(taught.get(hole, [])),
                 "plan": {key: plan[key] for key in POSE},
                 "plan_raw": hole_map.joints(plan, model, data)[0]}
        if hole in taught:
            answer = taught[hole][-1]
            entry.update(compare(plan, answer, model, data))
            entry["taught_raw"] = {sid: int(answer[f"raw{sid}"]) for sid in range(1, 6)}
            before = [g for g in (guesses or {}).get(hole, []) if g["measured_at"] <= answer["measured_at"]]
            if before:
                guess = before[-1]
                entry["map"] = {key: float(guess[f"map_{key}"]) for key in POSE}
                entry["map_raw"] = {sid: int(guess[f"map_raw{sid}"]) for sid in range(1, 6)}
                entry["map_points"] = guess["points"]
                entry["map_diff"] = {key: entry["taught"][key] - entry["map"][key] for key in POSE}
                entry["map_lateral"] = hole_map.lateral(entry["taught"], entry["map"])
            if cross and desk is not None:
                other = hole_map.predict(desk[hole], plan, cross)
                entry["cross_diff"] = {key: entry["taught"][key] - other[key] for key in POSE}
                entry["cross_lateral"] = hole_map.lateral(entry["taught"], other)
                entry["cross_points"] = other["points"]
        rows.append(entry)
    return rows


def stop_run(rows: list[dict]) -> int:
    """教えた順（時刻の順）に見て、いちばん新しい側から続けて、当てた位置と正解の横の差が STOP_MM 以内だった
    穴の数。当てた値のない穴（最初の計算の位置から教えた穴）で途切れる。"""
    count = 0
    for row in sorted((r for r in rows if "taught" in r), key=lambda r: r["measured_at"], reverse=True):
        if row.get("map_lateral", math.inf) > STOP_MM:
            break
        count += 1
    return count


def _cells(values: dict | None, keys=("forward", "left", "height", "roll"),
           signed: bool = False) -> list[str]:
    if values is None:
        return [""] * len(keys)
    return [f"{values[key]:+.1f}" if signed else f"{values[key]:.1f}" for key in keys]


def guess_text(row: dict) -> str:
    """教えた穴から当てた位置と、正解の差の 1 言（当てた値がなければ空）。"""
    if "map_diff" not in row:
        return ""
    diff = row["map_diff"]
    return (f"当てた位置から 横 {row['map_lateral']:.1f} mm（前 {diff['forward']:+.1f} "
            f"左 {diff['left']:+.1f}） 高さ {diff['height']:+.1f} mm ひねり {diff['roll']:+.1f}°")


def cross_text(row: dict) -> str:
    """前の置き方の点だけで当てた値と、正解の差の 1 言（なければ空）。"""
    if "cross_diff" not in row:
        return ""
    diff = row["cross_diff"]
    return (f"前の置き方の {row['cross_points']} 点だけで当てると 横 {row['cross_lateral']:.1f} mm "
            f"高さ {diff['height']:+.1f} mm ひねり {diff['roll']:+.1f}°")


def as_text(rows: list[dict]) -> str:
    """端末に出す表。長さは mm、ひねりは度。"""
    lines = ["順番  穴 | 最初の計算（前  左  高さ  ひねり） | 教えた正解（前  左  高さ  ひねり） |"
             " 差（前  左  高さ  ひねり） | 教えた時刻"]
    for row in rows:
        lines.append(f"{row['order']:>4} {row['hole']:>3} | "
                     + "  ".join(f"{c:>7}" for c in _cells(row["plan"]))
                     + " | " + "  ".join(f"{c:>7}" for c in _cells(row.get("taught")))
                     + " | " + "  ".join(f"{c:>6}" for c in _cells(row.get("diff"), signed=True))
                     + " | " + row.get("measured_at", "まだ")
                     + ("  ← " + guess_text(row) if guess_text(row) else "")
                     + ("  ／ " + cross_text(row) if cross_text(row) else ""))
    return "\n".join(lines)


def joints_html(rows: list[dict]) -> str:
    """関節の読み（カウント）の表：教えた穴ごとに、最初の計算・当てた値・正解。かっこの中は、正解との差。"""
    names = ("旋回", "肩", "肘", "手首", "ひねり")
    head = "<tr><th>順番</th><th>穴</th><th></th>" + "".join(f"<th>{name}</th>" for name in names) + "</tr>"
    body = []
    for row in (r for r in rows if "taught_raw" in r):
        answer = row["taught_raw"]
        kinds = [("最初の計算", row["plan_raw"]), ("教えた穴から当てた値", row.get("map_raw")),
                 ("jog の正解", answer)]
        for label, values in kinds:
            if values is None:
                cells = ["—"] * 5
            elif values is answer:
                cells = [str(values[sid]) for sid in range(1, 6)]
            else:
                cells = [f"{values[sid]}（{values[sid] - answer[sid]:+d}）" for sid in range(1, 6)]
            first = (f"<td rowspan=3>{row['order']}</td><td rowspan=3>{row['hole']}</td>"
                     if label == "最初の計算" else "")
            body.append(f"<tr>{first}<td style='text-align:left'>{label}</td>"
                        + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    return f"<table>{head}{''.join(body)}</table>"


def as_html(rows: list[dict], refused: dict[int, str], picture: str, title: str, notes: list[str]) -> str:
    head = ("<tr><th rowspan=2>順番</th><th rowspan=2>穴</th><th colspan=4>最初の計算</th>"
            "<th colspan=4>教えた穴から当てた値</th><th colspan=4>jog で教えた正解</th>"
            "<th colspan=4>差（正解 − 最初の計算）</th><th colspan=5>差（正解 − 当てた値）</th>"
            "<th colspan=3>差（正解 − 前の置き方の点だけで当てた値）</th>"
            "<th rowspan=2>当てるのに使った穴</th><th rowspan=2>教えた時刻</th>"
            "<th rowspan=2>回数</th></tr><tr>"
            + "<th>前</th><th>左</th><th>高さ</th><th>ひねり</th>" * 4
            + "<th>横</th><th>前</th><th>左</th><th>高さ</th><th>ひねり</th>"
            + "<th>横</th><th>高さ</th><th>ひねり</th></tr>")
    body = []
    for row in rows:
        side = f"{row['map_lateral']:.1f}" if "map_lateral" in row else ""
        cells = [str(row["order"]), str(row["hole"]), *_cells(row["plan"]), *_cells(row.get("map")),
                 *_cells(row.get("taught")), *_cells(row.get("diff"), signed=True), side,
                 *_cells(row.get("map_diff"), signed=True),
                 f"{row['cross_lateral']:.1f}" if "cross_lateral" in row else "",
                 *_cells(row.get("cross_diff"), keys=("height", "roll"), signed=True),
                 row.get("map_points", ""),
                 row.get("measured_at", "まだ"), str(row["count"])]
        style = ' class="done"' if "taught" in row else ""
        body.append(f"<tr{style}>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in cells) + "</tr>")
    skipped = "、".join(f"{hole + 1} 番（{why}）" for hole, why in sorted(refused.items())) or "なし"
    return (f"<!doctype html><meta charset=utf-8><title>{html.escape(title)}</title>"
            "<style>body{font-family:sans-serif;margin:16px}table{border-collapse:collapse;font-size:14px}"
            "td,th{border:1px solid #999;padding:3px 8px;text-align:right}tr.done{background:#dff3df}"
            "img{max-width:100%}</style>"
            f"<h2>{html.escape(title)}</h2>"
            + "".join(f"<p>{html.escape(note)}</p>" for note in notes)
            + f'<p><img src="{html.escape(picture)}"></p>'
            "<p>丸の中の数字は教える順番。緑＝教えた、黄＝これから、灰色の ×＝教えられない穴。"
            "長さは mm（腕の座標：旋回軸から前、左、机からの高さ）、ひねりは度。</p>"
            f"<table>{head}{''.join(body)}</table><p>教えられない穴：{html.escape(skipped)}</p>"
            "<h3>関節の読み（カウント。1 カウントは約 0.09°）</h3>"
            "<p>かっこの中は、jog の正解との差。「教えた穴から当てた値」は、その穴を教える前に、ほかの穴の"
            "正解から計算して残した値（— は、最初の計算の位置から教えた穴）。</p>" + joints_html(rows))


def pull() -> None:
    """Pi から、jog の記録、当てた値の記録、棚の記録、真上の写真を写す（PC で流す）。棚の記録と写真は、
    PC にまだ無いものだけ（PC にある棚の記録は書き換えない）。"""
    import subprocess

    raw = str(ROOT / "data" / "raw") + "/"
    subprocess.run(["scp", "-q", "pi:so101-metrology/data/raw/jog_tube_*.csv", raw], check=True)
    # 当てた値の記録は、まだないことがある
    subprocess.run(["scp", "-q", "pi:so101-metrology/data/raw/map_predict_*.csv", raw], check=False,
                   capture_output=True)
    subprocess.run(["rsync", "-a", "--ignore-existing", "pi:so101-metrology/data/raw/rack_[0-9]*.json", raw],
                   check=True)
    subprocess.run(["rsync", "-am", "--ignore-existing", "--include=[0-9]*/", "--include=*_rack_upright.jpg",
                    "--exclude=*", "pi:so101-looks/", str(Path.home() / "so101-looks") + "/"], check=True)


def _when(name: str) -> str:
    """棚の記録の名前（rack_20261104_2038.json）や、写真の場所（20261110/204715_rack_upright.jpg）から、
    比べられる日時（20261104203800 の形）。"""
    digits = "".join(ch for ch in name if ch.isdigit())
    return digits.ljust(14, "0")[:14]


def photo_for(rack_name: str, rack_names: list[str], looks: Path | None = None) -> Path | None:
    """この棚の置き方のときに真上から撮った写真のうち、いちばん新しいもの。棚を読んだ時刻より後で、次に棚を
    読んだ時刻より前の写真から選ぶ。なければ None。"""
    later = sorted(_when(name) for name in rack_names if _when(name) > _when(rack_name))
    until = later[0] if later else "9" * 14
    photos = sorted((looks or Path.home() / "so101-looks").glob("[0-9]*/*_rack_upright.jpg"),
                    key=lambda path: _when(f"{path.parent.name}/{path.name}"))
    fitting = [path for path in photos
               if _when(rack_name) <= _when(f"{path.parent.name}/{path.name}") < until]
    return fitting[-1] if fitting else None


def main() -> None:
    import hole_map
    import jog
    import pick_tube as pt
    from repeatability import _scene

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path,
                        help="いちばん新しい置き方の、真上から撮った棚の写真。既定は、その置き方のときの"
                             "いちばん新しい *_rack_upright.jpg")
    parser.add_argument("--pull", action="store_true",
                        help="先に、Pi から jog の記録、棚の記録、真上の写真を写す")
    parser.add_argument("--rack", type=Path, help="この棚の記録だけを作る（既定は、いちばん新しい置き方と、"
                                                  "教えた記録のある置き方）")
    parser.add_argument("--since", default=jog.TAUGHT_SINCE, metavar="日時",
                        help=f"これより前の jog の記録は使わない（既定 {jog.TAUGHT_SINCE}）")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw", help="jog と棚の記録がある所")
    parser.add_argument("--out", type=Path, default=OUT, help="図と表を書く所（既定はリポジトリの外）")
    args = parser.parse_args()

    if args.pull:
        pull()
    every = sorted(path.name for path in args.data.glob("rack_[0-9]*.json"))
    everywhere = hole_map.all_taught(args.data, args.since)
    names = [args.rack.name] if args.rack else sorted({every[-1], *(n for n in everywhere if n in every)})
    model, data = _scene()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = args.data / name
        rack = json.loads(path.read_text(encoding="utf-8"))
        photo = args.image if args.image and name == every[-1] else photo_for(name, every)
        if photo is None:
            print(f"{name}：この置き方のときの真上の写真（*_rack_upright.jpg）が ~/so101-looks/ にないので、"
                  "飛ばします（--pull で写せます）")
            continue
        image = cv2.imread(str(photo))
        if image is None:
            raise SystemExit(f"{photo} を読めません")
        plans, refused = usable_holes(rack, model, data)
        order = teach_order({k: tuple(rack["holes"][k]) for k in plans})
        taught = {k: rows for k, rows in everywhere.get(name, {}).items() if k in plans}
        cross = hole_map.training(args.data, pt.RACK_SHIFT_MM, model, data, args.since,
                                  only=set(everywhere) - {name})
        rows = table_rows(order, plans, taught, model, data,
                          hole_map.predictions(args.data, name, args.since), cross, rack["holes_desk"])

        picture = args.out / f"teach_{path.stem}.png"
        cv2.imwrite(str(picture), draw(image, hole_pixels(image, rack), order, set(taught), set(refused)))
        notes = [f"棚の記録：{name}。写真：{photo.parent.name}/{photo.name}。持ち方：蓋の側へ "
                 f"{pt.RACK_SHIFT_MM:.0f} mm、ひねり {pt.RACK_STAND_ROLL_DEG:+.0f}°。",
                 f"教えられる穴 {len(plans)} 個のうち、教えた穴 {len(taught)} 個。"
                 f"ほかの置き方で教えた点 {len(cross)} 個。"
                 + (f"{args.since} より前の記録は使っていない。" if args.since else ""),
                 f"教えるのをやめる目安：教えた穴から当てた位置と正解の横の差が、続けて {STOP_RUN} 穴、"
                 f"{STOP_MM:g} mm 以内。今は、続けて {stop_run(rows)} 穴。"]
        page = args.out / f"teach_{path.stem}.html"
        page.write_text(as_html(rows, refused, picture.name, f"棚の穴を教える順番と結果（{path.stem}）",
                                notes), encoding="utf-8")
        print("\n".join(notes))
        print(as_text(rows))
        print("教えられない穴：" + ("、".join(f"{k + 1} 番" for k in sorted(refused)) or "なし"))
        print(f"書きました: {picture}\n書きました: {page}\n")


if __name__ == "__main__":
    main()
