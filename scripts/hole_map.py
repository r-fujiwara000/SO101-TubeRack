"""jog で教えた穴の正解から、まだ教えていない穴の正解を当てる（補間）。腕は動かさない。

考え方は、産業用の「N 点の合わせ」やパレタイズの教示と同じ：カメラの誤差と腕の誤差を分けずに、点の対応から
直接、変換を求める。
- 入力：カメラで読んだ穴の中心（机の座標。棚の記録の holes_desk）
- 出力：その穴で放すときの、工具の先端の位置・高さと、工具のひねり・傾き
- 当て方：穴ごとの「教えた正解 − 最初の計算」を、机の座標の 1 次式（平面）で表す。教えた穴が 3 つより
  少ないか、ほぼ一直線に並んでいるときは、差の平均を足すだけにする。ひねりと傾きは、いつも差の平均
当てる穴そのものの記録は使わない（教え直すときも、ほかの穴だけから当てる。当てた値と正解の差が、そのまま
「教えていない穴をどれだけ外すか」になる）。
教えた点は、棚の置き方をまたいで使う。点ごとに、教えたときの棚の記録（jog の行の rack）から机の座標を取る。
棚を動かして読み直しても、前の置き方で教えた点は、机の上のその場所の正解として残る。

当てた値は、動かす前に data/raw/map_predict_日付.csv に残す（最初の計算と、当てた値の、位置と関節の読み）。
あとで教えた正解と比べるのは scripts/teach_report.py。
"""

from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAUGHT_LABEL = "放す深さで真上"  # jog.LABELS["2"]。この状態で残した行だけを正解として使う
POSE = ("forward", "left", "height", "roll", "pitch")
MIN_PLANE = 3  # 1 次式を当てはめるのに要る、教えた穴の数
# 教えた穴の並びの、細いほうの広がり ÷ 長いほうの広がりがこれより小さければ、一直線とみなす
LINE_RATIO = 0.15
# 当てた所で放さずに止まるとき（--stop-at-hole）、当てた正解の高さより、これだけ上で止まる[mm]。
# 2026-11-10 の 5 穴で、1 つ抜きで当てた高さは正解より最大 8.8 mm 低かった。教えた深さ（チューブの先が上の板の
# 15〜21 mm 下。腕の計算）から 25 mm 上げれば、先は板の上に残る
CLEAR_MM = 25.0
FIELDS = ("measured_at", "run", "rack", "hole", "points", "method", "clear_mm",
          *(f"plan_{key}" for key in POSE), *(f"plan_raw{sid}" for sid in range(1, 6)),
          *(f"map_{key}" for key in POSE), *(f"map_raw{sid}" for sid in range(1, 6)))


def taught_rows(folder: Path, rack_name: str, since: str = "") -> dict[int, list[dict]]:
    """jog の記録（jog_tube_*.csv）のうち、この棚の置き方で「放す深さで真上」として残した行。穴（0 始まり）
    ごとに、古い順。since（ISO の日時）より前の行は使わない。"""
    found: dict[int, list[dict]] = {}
    for path in sorted(folder.glob("jog_tube_*.csv")):
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("kind") != "mark" or row.get("label") != TAUGHT_LABEL:
                    continue
                if row.get("rack") != rack_name or row["measured_at"] < since:
                    continue
                found.setdefault(int(row["hole"]) - 1, []).append(row)
    return {k: sorted(rows, key=lambda row: row["measured_at"]) for k, rows in found.items()}


def predict(xy, plan: dict, train: list[dict]) -> dict:
    """机の座標 xy の穴の正解を当てる。plan は、その穴の最初の計算。train は、教えた穴ごとの
    {"xy": 机の座標, "plan": 最初の計算, "taught": 教えた正解}。戻り値は、当てた姿勢（POSE の 5 つ）と、
    使った穴の数（points）、当て方（method："plane" か "offset"）。"""
    if not train:
        raise ValueError("教えた穴がないので、当てられません")
    points = np.array([item["xy"] for item in train], float)
    diffs = {key: np.array([item["taught"][key] - item["plan"][key] for item in train]) for key in POSE}
    spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    plane = len(train) >= MIN_PLANE and spread[0] > 0 and spread[1] / spread[0] >= LINE_RATIO
    out = {"points": len(train), "method": "plane" if plane else "offset"}
    design = np.column_stack([points, np.ones(len(points))])
    for key in POSE:
        if plane and key in ("forward", "left", "height"):
            coef, *_ = np.linalg.lstsq(design, diffs[key], rcond=None)
            shift = float(np.array([xy[0], xy[1], 1.0]) @ coef)
        else:
            shift = float(diffs[key].mean())
        out[key] = plan[key] + shift
    return out


def joints(pose: dict, model, data) -> tuple[dict[int, int], float]:
    """この姿勢（先端の位置・高さ、ひねり、傾き）にする関節の生値（1〜5）と、逆運動学の残差[mm]。"""
    import pick_place_run as runner
    from arm import PAN_AXIS_X, TABLE_Z, solve_ik

    runner.set_roll(model, data, pose["roll"])
    target = [PAN_AXIS_X + pose["forward"], pose["left"], TABLE_Z + pose["height"]]
    angles, error = solve_ik(model, data, target, pitch_deg=pose["pitch"])
    raw = runner.to_raw(angles, 0, pose["roll"])
    return {sid: raw[sid] for sid in range(1, 6)}, float(error)


def all_taught(folder: Path, since: str = "") -> dict[str, dict[int, list[dict]]]:
    """jog の記録にある「放す深さで真上」の行を、棚の記録のファイルの名前ごと、穴（0 始まり）ごとに。"""
    names = set()
    for path in sorted(folder.glob("jog_tube_*.csv")):
        with path.open(encoding="utf-8") as handle:
            names |= {row.get("rack", "") for row in csv.DictReader(handle)}
    found = {name: taught_rows(folder, name, since) for name in sorted(names) if name}
    return {name: rows for name, rows in found.items() if rows}


def training(folder: Path, shift: float, model, data, since: str = "",
             leave_out: tuple[str, int] | None = None, only: set[str] | None = None) -> list[dict]:
    """教えた点（置き方をまたいで全部）ごとの、机の座標・最初の計算・教えた正解（いちばん新しい行）。

    棚の記録（rack_*.json）は folder から読む。leave_out（棚の記録の名前, 穴）の点は入れない。only を渡すと、
    その名前の棚の記録で教えた点だけにする。"""
    import json

    import pick_tube as pt

    train = []
    for name, taught in all_taught(folder, since).items():
        if only is not None and name not in only:
            continue
        if not (folder / name).exists():
            continue  # 棚の記録がまだ写されていない置き方の点は、机の座標が分からないので使えない
        rack = json.loads((folder / name).read_text(encoding="utf-8"))
        for hole, rows in sorted(taught.items()):
            if (name, hole) == leave_out:
                continue
            plan = pt.rack_plan(tuple(rack["holes"][hole]), pt.RACK_STAND_ROLL_DEG, shift, model, data,
                                pt.RACK_RELEASE_DEPTH_MM)
            answer = pt.taught_place(plan, rows[-1], model, data)
            train.append({"rack": name, "hole": hole, "xy": rack["holes_desk"][hole],
                          "plan": {key: plan[key] for key in POSE},
                          "taught": {key: answer[key] for key in POSE}})
    return train


def point_names(train: list[dict], here: str) -> str:
    """当てるのに使った点の書き方：同じ置き方の穴は番号だけ、ほかの置き方の穴は「棚の記録の日時/番号」。"""
    return " ".join(str(item["hole"] + 1) if item["rack"] == here
                    else f"{Path(item['rack']).stem.removeprefix('rack_')}/{item['hole'] + 1}"
                    for item in train)


def mapped_place(place: dict, rack: dict, shift: float, model, data, clear: float = 0.0,
                 folder: Path | None = None) -> tuple[dict, dict]:
    """棚の計画（pick_tube.rack_plan の結果に、穴の番号 index を足したもの）の放す所を、ほかの穴に教えた
    正解から当てた姿勢に置き換える。clear を渡すと、当てた高さよりその分だけ上にする（放さずに止まるとき）。

    戻り値：置き換えた計画と、記録に残す行（最初の計算と当てた値の、位置と関節の読み）。教えた穴がほかに
    なければ、または当てた姿勢に届かなければ、SystemExit。"""
    import jog
    import pick_tube as pt

    hole, name = place["index"], Path(rack["path"]).name
    train = training(folder or ROOT / "data" / "raw", shift, model, data, jog.TAUGHT_SINCE,
                     leave_out=(name, hole))
    if not train:
        raise SystemExit(f"{hole + 1} 番のほかに、教えた穴がありません（{jog.TAUGHT_SINCE} より後のもの）")
    plan = pt.rack_plan(tuple(rack["holes"][hole]), pt.RACK_STAND_ROLL_DEG, shift, model, data,
                        pt.RACK_RELEASE_DEPTH_MM)
    guess = predict(rack["holes_desk"][hole], plan, train)
    plan_raw, _ = joints(plan, model, data)
    map_raw, error = joints(guess, model, data)
    if error > 1.0:
        raise SystemExit(f"{hole + 1} 番の、教えた穴から当てた姿勢に届きません（残差 {error:.1f} mm）")
    # 当てた関節の読みを「教えた行」と同じ形にして、教えた位置へ行く計画と同じ作り方にする
    row = {"measured_at": f"ほかの {guess['points']} 穴から", "raw6": pt.GRIP_CLOSE,
           **{f"raw{sid}": map_raw[sid] for sid in map_raw}}
    mapped = pt.taught_place(place, row, model, data)
    mapped.pop("taught")
    mapped.update(height=mapped["height"] + clear, mapped=guess["points"], map_method=guess["method"])
    record = {"rack": name, "hole": hole + 1, "points": point_names(train, name),
              "method": guess["method"], "clear_mm": clear,
              **{f"plan_{key}": round(plan[key], 2) for key in POSE},
              **{f"plan_raw{sid}": value for sid, value in plan_raw.items()},
              **{f"map_{key}": round(guess[key], 2) for key in POSE},
              **{f"map_raw{sid}": value for sid, value in map_raw.items()}}
    return mapped, record


def log_prediction(record: dict, run: str = "", folder: Path | None = None) -> Path:
    """当てた値の 1 行を、その日の表（data/raw/map_predict_日付.csv）に足す。列の違う表には混ぜずに止まる。"""
    now = datetime.now()
    path = (folder or ROOT / "data" / "raw") / f"map_predict_{now:%Y%m%d}.csv"
    if path.exists() and path.read_text(encoding="utf-8").splitlines()[0] != ",".join(FIELDS):
        raise SystemExit(f"{path.name} の列が、今の記録の列と違います。"
                         "古い表の名前を変えてから流してください")
    fresh = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if fresh:
            writer.writeheader()
        writer.writerow({**{key: record.get(key, "") for key in FIELDS}, "run": run,
                         "measured_at": now.isoformat(timespec="seconds")})
    return path


def predictions(folder: Path, rack_name: str, since: str = "") -> dict[int, list[dict]]:
    """残してある「当てた値」の行。穴（0 始まり）ごとに、古い順。"""
    found: dict[int, list[dict]] = {}
    for path in sorted(folder.glob("map_predict_*.csv")):
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("rack") == rack_name and row["measured_at"] >= since:
                    found.setdefault(int(row["hole"]) - 1, []).append(row)
    return {k: sorted(rows, key=lambda row: row["measured_at"]) for k, rows in found.items()}


def lateral(a: dict, b: dict) -> float:
    """2 つの姿勢の、先端の横の距離[mm]。"""
    return math.hypot(a["forward"] - b["forward"], a["left"] - b["left"])
