"""LeRobot（SO-101 の公式のソフト）と同じ設定で流し、首振りの脈打ちと止まる位置を測る（PC 側、㊵・㊶）。

LeRobot はサーボに P / I / D = 16 / 0 / 32、加速度 254、加速度の上限（85 番）254 を書き、目標位置だけを流す
（速さは書かない。0 は上限なし）。出どころは lerobot/robots/so_follower/so_follower.py と
lerobot/motors/feetech/feetech.py。
送り方（今 / LeRobot）と旋回（ID=1）の P（32 / 16）を DESIGN の順に組み合わせる。肩・肘は P 64、手首は P 32。
補正量は 32/P 倍にする。書き込みはすべてロックを 1 のまま行う（電源を切れば元に戻る）。
各回、運ぶ区間の旋回の速さの揺れと周期（scripts/pan_damping.py の pan_surge）と、つかむ・置く点のずれを出す。
待ちの後半まで行き来が続いたら、震えとみなして止める。終わったとき・途中で止まったときは、必ず元の値に戻す。

    python scripts/lerobot_drive.py          順番を見るだけ
    python scripts/lerobot_drive.py --run
"""

from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day_runs import STOP_C, read_temps  # noqa: E402
from gain_sweep import oscillating  # noqa: E402
from motion_quality import quality  # noqa: E402
from pan_damping import pan_surge, set_register  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DESIGN = (("now", 32), ("lerobot", 32), ("lerobot", 16), ("now", 16),
          ("now", 16), ("lerobot", 16), ("lerobot", 32), ("now", 32))  # （送り方, 旋回の P）
STREAM = {"now": "matched", "lerobot": "free"}
MAX_ACC = {"now": 50, "lerobot": 254}  # 加速度の上限（85 番）。工場出荷は 50
STIFF = {2: 64, 3: 64}  # 肩と肘の P
JOINTS = range(1, 7)
BASE = {"P": 32, "max_acc": 50}


def stops(path: Path) -> dict[str, tuple[float, int]]:
    """つかむ・置く点ごとに（先端のずれ[mm], 旋回の 実測 − 狙い[カウント]）。"""
    found = {}
    for r in csv.DictReader(path.open(encoding="utf-8")):
        if r["label"] in ("閉じる", "開く") and r["joint"] == "1":
            found[r["label"]] = (float(r["tip_error_mm"]), int(r["arrived"]) - int(r["wanted"]))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    print("（送り方, 旋回の P）: " + ", ".join(f"({d}, {p})" for d, p in DESIGN) + "、肩と肘の P: 64")
    if not args.run:
        print("確認のみです。実行するには --run を付けてください")
        return
    log = ROOT / "data" / "raw" / f"lerobot_drive_{date.today():%Y%m%d}.csv"
    fresh = not log.exists()
    max_acc = BASE["max_acc"]
    try:
        for sid, gain in STIFF.items():
            set_register(sid, "P", gain)
        with log.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if fresh:
                writer.writerow(["started_at", "order", "drive", "pan_p", "max_acc", "file", "trace",
                                 "seconds", "ripple", "period", "strength", "lag_range", "lag_max",
                                 "overshoot", "settle", "shoulder_stall", "stop_error_mm",
                                 "pan_close", "pan_open", "oscillation"] + [f"temp{i}" for i in JOINTS])
            for number, (drive, gain) in enumerate(DESIGN, 1):
                temps = read_temps()
                if max(temps.values()) > STOP_C:
                    print(f"温度が {STOP_C} ℃ を超えたので止めます: {temps}")
                    return
                if MAX_ACC[drive] != max_acc:
                    for sid in JOINTS:
                        set_register(sid, "max_acc", MAX_ACC[drive])
                    max_acc = MAX_ACC[drive]
                set_register(1, "P", gain)
                scale = {1: round(BASE["P"] / gain, 4), 2: 0.5, 3: 0.5}
                command = [sys.executable, str(ROOT / "scripts" / "pick_place_run.py"), "--run", "--smooth",
                           "--directional", "--tag", f"{drive}p{gain}", "--stream", STREAM[drive],
                           "--stream-log", "--split", "3", "--profile", "scurve", "--keep-gains",
                           "--comp-scale", *[f"{sid}={factor}" for sid, factor in scale.items()]]
                started = datetime.now().isoformat(timespec="seconds")
                result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
                written = [line.split("書きました: ", 1)[1].strip() for line in result.stdout.splitlines()
                           if "書きました: " in line]
                if result.returncode != 0 or len(written) < 2:
                    print(f"{number} 回目（{drive}, P={gain}）で止まりました:")
                    print(result.stdout[-1500:], result.stderr[-1500:], sep="\n")
                    return
                file, trace = Path(written[0]), Path(written[1])
                surge = pan_surge(trace)
                moved = quality(trace, "scurve", 3)
                stopped = stops(file)
                shaking = oscillating(trace, (1, 2, 3, 4), 3, "scurve")
                error = statistics.fmean(e for e, _ in stopped.values())
                pan = [stopped.get(label, ("", ""))[1] for label in ("閉じる", "開く")]
                writer.writerow([started, number, drive, gain, max_acc, file.name, trace.name,
                                 *surge.values(), moved["overshoot"], moved["settle"],
                                 round(moved["shoulder_stall"], 3), round(error, 2), *pan, "; ".join(shaking)]
                                + [temps[i] for i in JOINTS])
                handle.flush()
                print(f"{number} {drive:7s} P={gain:2d}  速さの揺れ {surge['ripple']:.2f}  "
                      f"周期 {surge['period']:.2f} 秒（強さ {surge['strength']:.2f}）  "
                      f"遅れ最大 {surge['lag_max']}  収まるまで {moved['settle']:.2f} 秒  "
                      f"先端のずれ {error:.2f} mm  旋回 " + " / ".join(f"{v[1]:+d}" for v in stopped.values())
                      + (f"  震え: {shaking}" if shaking else ""))
                if shaking:
                    print("震えたので、ここで止めます")
                    return
    finally:
        set_register(1, "P", BASE["P"])
        for sid in STIFF:
            set_register(sid, "P", BASE["P"])
        for sid in JOINTS:
            set_register(sid, "max_acc", BASE["max_acc"])
        print("旋回・肩・肘の P を 32 に、全関節の加速度の上限を 50 に戻しました")
    print(f"書きました: {log}")


if __name__ == "__main__":
    main()
