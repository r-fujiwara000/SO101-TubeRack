"""肩と肘の P ゲインを変えて、流している最中の滑らかさと止まる位置のずれを測る（PC 側）。

順番は 32, 48, 64, 64, 48, 32。往復させて、時間とともに変わるもの（温まり方など）を打ち消す。
各回、scripts/set_gain.py で ID=2 と ID=3 の P を書き（ロックは 1 のまま。電源を切れば元に戻る）、
読み直して確かめてから、向きも考慮した指令で 1 回流す（scripts/pick_place_run.py、流しながら位置を記録）。
重力の沈みも摩擦の幅も P に反比例するとして、補正量は 32/P 倍にする。

止まる点の待ちの後半に、位置が OSC_COUNTS 以上の幅で 2 回以上行き来していたら、
震えとみなしてその場で止める。着いた直後の揺れ戻し（すぐ収まる）は震えとしない。
終わったときも、途中で止まったときも、必ず P=32 に戻して読み直す。

    python scripts/gain_sweep.py          順番を見るだけ
    python scripts/gain_sweep.py --run
    python scripts/gain_sweep.py --joints 1 2 3 4 --design 32:1,64:1,64:3,32:3 --run
        --design は「P:点の割り数[:進み方]」の並び。割り数 3 なら 0.02 秒ごとに流す。進み方は linear か scurve
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pick_place_run as runner  # noqa: E402
from day_runs import STOP_C, read_temps  # noqa: E402
from pick_place_run import DT, DWELL_S, dense_wanted  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ORDER = (32, 48, 64, 64, 48, 32)
JOINTS = (2, 3)
BASE_P = 32
OSC_COUNTS = 2


def set_p(value: int, joints=JOINTS) -> None:
    for sid in joints:
        out = subprocess.run(["ssh", "pi", f"~/so101-venv/bin/python ~/set_gain.py {sid} --p {value}"],
                             capture_output=True, text=True)
        record = json.loads(out.stdout) if out.stdout.strip().startswith("{") else {}
        if out.returncode != 0 or record.get("after", {}).get("P") != value:
            raise SystemExit(f"ID={sid} の P を {value} にできませんでした: {out.stdout} {out.stderr}")


def oscillating(trace: Path, joints=JOINTS, split: int = 1, profile: str = "linear") -> list[str]:
    """止まる点の待ちの間に、行き来している関節を返す。"""
    runner.PROFILE = profile
    dense_wanted.cache_clear()
    _, stops = dense_wanted()
    stops = [(index * split, label) for index, label in stops]
    dwell = max(1, round(DWELL_S / DT)) * split
    positions: dict[tuple[int, int], list[int]] = {}
    rows = list(csv.DictReader(trace.open(encoding="utf-8")))
    for index, _ in stops:
        for sid in joints:
            # 待ちの後半だけを見る。着いた直後は行き過ぎて戻る（揺れ戻し）ことがあり、それは収まる
            values = [int(r["position"]) for r in rows
                      if r["joint"] == str(sid) and index - dwell // 2 < int(r["step"]) <= index
                      and r["position"] not in ("", "None")]
            positions[(index, sid)] = values
    found = []
    for (index, sid), values in positions.items():
        steps = [b - a for a, b in zip(values, values[1:], strict=False) if b != a]
        reversals = sum(1 for a, b in zip(steps, steps[1:], strict=False) if (a > 0) != (b > 0))
        if values and max(values) - min(values) >= OSC_COUNTS and reversals >= 2:
            found.append(f"{index} 番目の点で ID={sid} が {min(values)}〜{max(values)} を行き来")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joints", type=int, nargs="+", default=list(JOINTS))
    parser.add_argument("--design", default=",".join(f"{g}:1" for g in ORDER), help="P:割り数 の並び")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    joints = tuple(args.joints)
    design = []
    for item in args.design.split(","):
        parts = item.split(":")
        design.append((int(parts[0]), int(parts[1]), parts[2] if len(parts) > 2 else "linear"))
    print(f"順番: (P, 割り数) = {design}（ID={joints}）、補正量は 32/P 倍")
    if not args.run:
        print("確認のみです。実行するには --run を付けてください")
        return

    header = ["started_at", "order", "p", "split", "profile", "joints", "comp_scale", "file", "trace",
              "oscillation"] + [f"temp{i}" for i in range(1, 7)]
    log = ROOT / "data" / "raw" / f"gain_sweep_{date.today():%Y%m%d}.csv"
    if log.exists() and log.read_text(encoding="utf-8").splitlines()[0] != ",".join(header):
        log = log.with_name(f"{log.stem}_v2.csv")  # 書式の違う記録に足さない
    fresh = not log.exists()
    try:
        with log.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if fresh:
                writer.writerow(header)
            for number, (gain, split, profile) in enumerate(design, 1):
                temps = read_temps()
                if max(temps.values()) > STOP_C:
                    print(f"温度が {STOP_C} ℃ を超えたので止めます: {temps}")
                    return
                set_p(gain, joints)
                scale = round(BASE_P / gain, 4)
                tag = (f"pg{gain}" if joints == JOINTS and split == 1 and profile == "linear"
                       else f"p{gain}j{''.join(map(str, joints))}s{split}"
                       + ("c" if profile == "scurve" else ""))
                command = [sys.executable, str(ROOT / "scripts" / "pick_place_run.py"), "--run", "--smooth",
                           "--directional", "--tag", tag, "--stream", "matched", "--stream-log",
                           "--split", str(split), "--profile", profile, "--keep-gains",
                           "--comp-scale", *[f"{sid}={scale}" for sid in joints]]
                started = datetime.now().isoformat(timespec="seconds")
                result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
                written = [line.split("書きました: ", 1)[1].strip() for line in result.stdout.splitlines()
                           if "書きました: " in line]
                if result.returncode != 0 or len(written) < 2:
                    print(f"{number} 回目（P={gain}）で止まりました:")
                    print(result.stdout[-1500:], result.stderr[-1500:], sep="\n")
                    return
                shaking = oscillating(Path(written[1]), joints, split, profile)
                writer.writerow([started, number, gain, split, profile, " ".join(map(str, joints)), scale,
                                 Path(written[0]).name, Path(written[1]).name, "; ".join(shaking)]
                                + [temps[i] for i in range(1, 7)])
                handle.flush()
                errors = [line.split()[1] for line in result.stdout.splitlines()
                          if line.startswith(("閉じる", "開く"))]
                print(f"{number} P={gain:2d} 割り数 {split} {profile}  温度 {max(temps.values())} ℃  "
                      f"つかむ / 置く {' / '.join(errors[-2:])} mm"
                      + (f"  震え: {shaking}" if shaking else ""))
                if shaking:
                    print("震えたので、ここで止めます")
                    return
    finally:
        set_p(BASE_P, joints)
        print(f"ID={joints} の P を {BASE_P} に戻しました")
    print(f"書きました: {log}")


if __name__ == "__main__":
    main()
