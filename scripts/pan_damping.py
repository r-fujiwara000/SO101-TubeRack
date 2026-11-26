"""旋回（ID=1）の D ゲインを変えて、首振りの脈打ちを測る（PC 側、docs/estimates.md ㊴）。

肩と肘の P を 64 にし（手首と旋回の P は 32）、旋回の D を DESIGN の順に変えながら、
向きも考慮した指令を 0.02 秒ごと・両端なめらかで流す。
書き込みはすべてロックを 1 のまま行う（電源を切れば元に戻る）。
各回、運ぶ区間で旋回が一定の速さで動く間の、速さの揺れ（標準偏差 ÷ 平均）、揺れの周期、指令との差の幅を出す。
待ちの後半まで行き来が続いたら、震えとみなして止める。終わったとき・途中で止まったときは、必ず元の値に戻す。

    python scripts/pan_damping.py          順番を見るだけ
    python scripts/pan_damping.py --run
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day_runs import STOP_C, read_temps  # noqa: E402
from gain_sweep import oscillating  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DESIGN = (32, 48, 64, 64, 48, 32)  # 旋回の D
STIFF = {2: 64, 3: 64}  # 肩と肘の P
BASE = {"P": 32, "D": 32}


def set_register(sid: int, name: str, value: int) -> None:
    flag = {"P": "--p", "D": "--d", "max_acc": "--max-acc"}[name]
    out = subprocess.run(["ssh", "pi", f"~/so101-venv/bin/python ~/set_gain.py {sid} {flag} {value}"],
                         capture_output=True, text=True)
    record = json.loads(out.stdout) if out.stdout.strip().startswith("{") else {}
    if out.returncode != 0 or record.get("after", {}).get(name) != value:
        raise SystemExit(f"ID={sid} の {name} を {value} にできませんでした: {out.stdout} {out.stderr}")


def pan_surge(trace: Path) -> dict[str, float]:
    """旋回がいちばん長く一定の速さ（毎秒 100 カウント以上）で動いた間の、速さの揺れ・周期・指令との差の幅。

    周期は、速さの揺れの自己相関の最初の山（0.2 より高いもの）。強さはその山の高さ（1 に近いほど規則正しい）。
    """
    rows = sorted((float(r["t"]), int(r["goal"]), int(r["position"]))
                  for r in csv.DictReader(trace.open(encoding="utf-8"))
                  if r["joint"] == "1" and r["position"] not in ("", "None"))
    t = np.array([r[0] for r in rows])
    goal = np.array([r[1] for r in rows])
    position = np.array([r[2] for r in rows])
    fast = np.abs(np.gradient(goal, t)) >= 100
    best, run, start = (0, 0), 0, 0
    for i, flag in enumerate(fast):
        run = run + 1 if flag else 0
        if run == 1:
            start = i
        if run and i + 1 - start > best[1] - best[0]:
            best = (start, i + 1)
    a, b = best
    speed = np.gradient(position, t)[a:b]
    wobble = speed - speed.mean()
    corr = np.correlate(wobble, wobble, "full")[len(wobble) - 1:]
    corr = corr / corr[0] if corr[0] else corr
    peaks = [k for k in range(3, len(corr) - 1)
             if corr[k] > corr[k - 1] and corr[k] > corr[k + 1] and corr[k] > 0.2]
    lag = (goal - position)[a:b]
    return {"seconds": round((b - a) * 0.02, 2),
            "ripple": round(float(np.std(speed) / abs(speed.mean())), 3),
            "period": round(peaks[0] * 0.02, 2) if peaks else 0.0,
            "strength": round(float(corr[peaks[0]]), 2) if peaks else 0.0,
            "lag_range": int(lag.max() - lag.min()), "lag_max": int(np.abs(lag).max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    print(f"旋回の D: {DESIGN}、肩と肘の P: 64")
    if not args.run:
        print("確認のみです。実行するには --run を付けてください")
        return
    log = ROOT / "data" / "raw" / f"pan_damping_{date.today():%Y%m%d}.csv"
    fresh = not log.exists()
    try:
        for sid, gain in STIFF.items():
            set_register(sid, "P", gain)
        with log.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if fresh:
                writer.writerow(["started_at", "order", "pan_d", "file", "trace", "seconds", "ripple",
                                 "period", "strength", "lag_range", "lag_max", "oscillation"]
                                + [f"temp{i}" for i in range(1, 7)])
            for number, damping in enumerate(DESIGN, 1):
                temps = read_temps()
                if max(temps.values()) > STOP_C:
                    print(f"温度が {STOP_C} ℃ を超えたので止めます: {temps}")
                    return
                set_register(1, "D", damping)
                command = [sys.executable, str(ROOT / "scripts" / "pick_place_run.py"), "--run", "--smooth",
                           "--directional", "--tag", f"pd{damping}", "--stream", "matched", "--stream-log",
                           "--split", "3", "--profile", "scurve", "--keep-gains",
                           "--comp-scale", "2=0.5", "3=0.5"]
                started = datetime.now().isoformat(timespec="seconds")
                result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
                written = [line.split("書きました: ", 1)[1].strip() for line in result.stdout.splitlines()
                           if "書きました: " in line]
                if result.returncode != 0 or len(written) < 2:
                    print(f"{number} 回目（D={damping}）で止まりました:")
                    print(result.stdout[-1500:], result.stderr[-1500:], sep="\n")
                    return
                trace = Path(written[1])
                surge = pan_surge(trace)
                shaking = oscillating(trace, (1, 2, 3, 4), 3, "scurve")
                writer.writerow([started, number, damping, Path(written[0]).name, trace.name,
                                 *surge.values(), "; ".join(shaking)] + [temps[i] for i in range(1, 7)])
                handle.flush()
                print(f"{number} D={damping:2d}  速さの揺れ {surge['ripple']:.2f}  "
                      f"周期 {surge['period']:.2f} 秒（強さ {surge['strength']:.2f}）  "
                      f"差の幅 {surge['lag_range']}  遅れ最大 {surge['lag_max']}"
                      + (f"  震え: {shaking}" if shaking else ""))
                if shaking:
                    print("震えたので、ここで止めます")
                    return
    finally:
        set_register(1, "D", BASE["D"])
        for sid in STIFF:
            set_register(sid, "P", BASE["P"])
        print("旋回の D と、肩・肘の P を 32 に戻しました")
    print(f"書きました: {log}")


if __name__ == "__main__":
    main()
