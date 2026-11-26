"""棚に放した 1 回の結果（見た事実）を、その回の記録の行に足して、data/raw/outcome_日付.csv に 1 行残す。

その回の記録は、pick_tube.py --rack --release が data/raw/rack_trial_日付.csv に書く（狙った穴、カメラで
見つけた穴の位置、狙った先端の位置、放したときの関節）。ここで見た結果を足すので、outcome の表は 1 回が
1 行になり、そのまま統計と学習に使える。その回の記録がある所（ふつうは Pi）で動かす。

成功かどうかの判定は入れず、見た事実だけを残す。成功の基準は docs/success_criteria.md にあり、集計のときに
この表へ当てはめる（基準をあとから結果に合わせない）。

    python scripts/record_outcome.py --run 215141 --result seated
    python scripts/record_outcome.py --run 231647 --result tilted --tilt 8 --how "横から目で"

--run は、その回の始めの時刻（時分秒の 6 桁）。pick_tube.py が最後に表示する。日をまたいで残すときは --date。
--result は、見たこと（docs/success_criteria.md の 4 つ）：
    seated＝下の板の穴に座って、まっすぐ立った　tilted＝傾いて止まった　fell＝倒れた　outside＝穴の外に落ちた
--tilt と --offset は、測った・見積もったときだけ（傾き[度]、穴の中心からのずれ[mm]）。どうやって知ったかは
--how に書く（例：横から目で、真上の写真の蓋の目印から）。
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ("seated", "tilted", "fell", "outside")
OUTCOME_FIELDS = ("recorded_at", "result", "tilt_deg", "offset_mm", "how", "note")


def find_trial(run: str, day: str, folder: Path | None = None) -> tuple[dict, list[str]]:
    """その日の放した回の記録（rack_trial_日付.csv）から、run の行と、表の列。1 行に決まらなければ止まる
    （放していない回や、別の日の回に、結果を付けない）。"""
    if not (run.isdigit() and len(run) == 6):
        raise SystemExit(f"--run は時分秒の 6 桁です（{run}）")
    path = (folder or ROOT / "data" / "raw") / f"rack_trial_{day}.csv"
    if not path.exists():
        raise SystemExit(f"{path.name} がありません。結果を残せるのは、pick_tube.py --rack --release で"
                         "放した回だけです")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [row for row in reader if row["run"] == run]
        fields = list(reader.fieldnames or [])
    if len(rows) != 1:
        raise SystemExit(f"{path.name} に run {run} の行が {len(rows)} 行あります（1 行のはず）")
    return rows[0], fields


def make_row(trial: dict, result: str, tilt: float | None = None, offset: float | None = None,
             how: str = "", note: str = "") -> dict:
    """その回の記録の行に、見た結果を足した行。値が決まった形でなければ止まる（あとで集計できない行を残さない）。"""
    if result not in RESULTS:
        raise SystemExit(f"--result は {' / '.join(RESULTS)} のどれかです（{result}）")
    if (tilt is not None or offset is not None) and not how:
        raise SystemExit("--tilt や --offset を書くときは、どうやって知ったかを --how に書きます")
    return {**trial, "recorded_at": datetime.now().isoformat(timespec="seconds"), "result": result,
            "tilt_deg": "" if tilt is None else tilt, "offset_mm": "" if offset is None else offset,
            "how": how, "note": note}


def save(row: dict, fields: list[str], day: str, folder: Path | None = None) -> Path:
    """outcome_日付.csv に 1 行足す。列の違う表には混ぜず、同じ回の結果を 2 度は残さない（数え直しにならない
    ように。直すときは、表を手で直す）。"""
    path = (folder or ROOT / "data" / "raw") / f"outcome_{day}.csv"
    columns = fields + [key for key in OUTCOME_FIELDS if key not in fields]
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if list(reader.fieldnames or []) != columns:
                raise SystemExit(f"{path.name} の列が、今の記録の列と違います")
            if any(old["run"] == row["run"] for old in reader):
                raise SystemExit(f"run {row['run']} の結果は、もう {path.name} に残してあります")
    fresh = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if fresh:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in columns})
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="その回の始めの時刻（時分秒の 6 桁）")
    parser.add_argument("--result", required=True, choices=RESULTS, help="見たこと（4 つのどれか）")
    parser.add_argument("--tilt", type=float, help="傾き[度]（測った・見積もったときだけ）")
    parser.add_argument("--offset", type=float, help="穴の中心からのずれ[mm]（測った・見積もったときだけ）")
    parser.add_argument("--how", default="", help="傾きやずれを、どうやって知ったか")
    parser.add_argument("--note", default="", help="見たことのメモ")
    parser.add_argument("--date", default=f"{datetime.now():%Y%m%d}", help="その回の日付（既定は今日）")
    args = parser.parse_args()
    trial, fields = find_trial(args.run, args.date)
    row = make_row(trial, args.result, args.tilt, args.offset, args.how, args.note)
    print(f"書きました: {save(row, fields, args.date)}")


if __name__ == "__main__":
    main()
