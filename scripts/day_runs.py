"""日を変えた繰り返しの 1 日分を、決めた順番で流す（PC 側）。

1 日目（--first-day）：補正なしと向きも考慮を交互に各 10 回 → 学習 1 回目を 3 回 → 学習 2 回目を 10 回。
2 日目以降：1 日目に学んだ上乗せを固定し（--trim-date に 1 日目の日付）、
補正なし・向きも考慮・学習 2 回目を交互に各 10 回。交互に流すのは、温まり方の違いを段階の差に混ぜないため。

各回の前にサーボの温度を読み、どの記録をいつ取ったかと一緒に data/raw/day_runs_<日付>.csv に残す。
どれかの温度が STOP_C を超えたら、その時点で止める。
動かすのは scripts/pick_place_run.py（経路の検査はそちらが行う）。

    python scripts/day_runs.py --first-day              順番を見るだけ
    python scripts/day_runs.py --first-day --run        1 日目を流す
    python scripts/day_runs.py --trim-date 20261006 --run
    python scripts/day_runs.py --bulk 20 --run          同じ日に回数を稼ぐ
                                                        （上乗せは 1 日目の 33 回から作ったもので固定）

--bulk は、補正なし・向きも考慮・学習 1 回目・学習 2 回目を交互に N 周流し、記録は名前 e60b で残す。
上乗せは名前 e60・BULK_TRIM_DATE の記録だけから作るので、流すほど上乗せが変わることはない。
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "e60"  # 肘の原点を直した後の対応（angle_mapping_20261003.json）で取る記録
BULK_TAG = "e60b"  # 上乗せを固定して回数を稼ぐときの記録の名前
BULK_TRIM_DATE = "20261006"  # 固定する上乗せを作った日（1 日目）
REPEATS = 10
STOP_C = 55
# 2026-10-06 に流したときの条件（速さの上限 400 で固定、0.06 秒ごと、始まりから一定の速さ、全関節 P 32）。
# 流すときの既定は 10-07 に変えたので、明示して同じ条件で流す
CONDITION = ["--stream", "fixed", "--split", "1", "--profile", "linear", "--keep-gains"]
VARIANTS = {"none": [], "directional": ["--directional"],
            "learn1": ["--learn", "1"], "learn2": ["--learn", "2"]}
TEMPS = """
import glob, json, scservo_sdk as scs
port = scs.PortHandler(sorted(glob.glob("/dev/ttyACM*"))[0]); port.openPort(); port.setBaudRate(1_000_000)
packet = scs.PacketHandler(0)
print(json.dumps({i: packet.read1ByteTxRx(port, i, 63)[0] for i in range(1, 7)}))
port.closePort()
"""


def plan(first_day: bool, bulk: int = 0) -> list[str]:
    if bulk:
        return ["none", "directional", "learn1", "learn2"] * bulk
    if first_day:
        return ["none", "directional"] * REPEATS + ["learn1"] * 3 + ["learn2"] * REPEATS
    return ["none", "directional", "learn2"] * REPEATS


def read_temps() -> dict[int, int]:
    out = subprocess.run(["ssh", "pi", "~/so101-venv/bin/python -"], input=TEMPS, capture_output=True,
                         text=True, check=True)
    return {int(k): v for k, v in json.loads(out.stdout).items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-day", action="store_true")
    parser.add_argument("--trim-date", default="", metavar="YYYYMMDD", help="学習の上乗せを作った日")
    parser.add_argument("--bulk", type=int, default=0, metavar="周", help="同じ日に回数を稼ぐ")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.bulk:
        trim_date = BULK_TRIM_DATE
    else:
        trim_date = f"{date.today():%Y%m%d}" if args.first_day else args.trim_date
    if not trim_date:
        raise SystemExit("2 日目以降は --trim-date に 1 日目の日付を入れてください")
    tag = BULK_TAG if args.bulk else TAG
    order = plan(args.first_day, args.bulk)
    print(f"{len(order)} 回: " + " ".join(order) + f"\n学習の上乗せは {trim_date} の記録から作る")
    if not args.run:
        print("確認のみです。実行するには --run を付けてください")
        return

    log = ROOT / "data" / "raw" / f"day_runs_{date.today():%Y%m%d}.csv"
    fresh = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if fresh:
            writer.writerow(["started_at", "order", "variant", "trim_date", "file"]
                            + [f"temp{i}" for i in range(1, 7)])
        for number, variant in enumerate(order, 1):
            temps = read_temps()
            if max(temps.values()) > STOP_C:
                print(f"温度が {STOP_C} ℃ を超えたので止めます: {temps}")
                return
            command = [sys.executable, str(ROOT / "scripts" / "pick_place_run.py"), "--run", "--smooth",
                       "--tag", tag, "--trim-tag", TAG, "--trim-date", trim_date, *VARIANTS[variant],
                       *CONDITION]
            started = datetime.now().isoformat(timespec="seconds")
            result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
            written = [line.split("書きました: ", 1)[1].strip() for line in result.stdout.splitlines()
                       if "書きました: " in line]
            if result.returncode != 0 or not written:
                print(f"{number} 回目（{variant}）で止まりました:")
                print(result.stdout[-1500:], result.stderr[-1500:], sep="\n")
                return
            writer.writerow([started, number, variant, trim_date, Path(written[0]).name]
                            + [temps[i] for i in range(1, 7)])
            handle.flush()
            errors = [line for line in result.stdout.splitlines() if line.startswith(("閉じる", "開く"))]
            summary = " / ".join(e.split()[1] for e in errors)
            print(f"{number:2d} {variant:12s} 温度 {max(temps.values())} ℃  {summary}")
    print(f"書きました: {log}")


if __name__ == "__main__":
    main()
