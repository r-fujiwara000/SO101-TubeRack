"""指先をゆっくり机に下ろし、当たった瞬間を検知して止め、上に逃がす。Pi の上で動かす。

机に当たるまでは、関節は指令についてくる（位置のずれは姿勢ごとにほぼ一定）。
当たると、指令は下がり続けるのに関節は止まり、指令との差が広がっていく。
下ろしている向きへの広がりが決めた量を 2 刻み続けて超えたら、当たったとみなして止める。
指令との差の基準は、関節が指令に安定してついてくるようになってから取る（それまでは判定しない）。
検知はこの Pi の上で行い、PC とのやりとりの遅れを挟まない。

経路（刻んだ姿勢の列）と安全の判断は、PC 側（scripts/touch_calib.py）が済ませている。
ここは最後の砦として、可動範囲の端から 80 カウント以内に入らないことと、力が上がりすぎないことを見る。

    python touch.py plan.json
        plan.json = {"path": [{"1": ..., "6": ...}, ...], "dt": 0.15, "torque": {"2": 450, ...},
                     "threshold": 8, "baseline": [3, 12], "stable": 6, "retract": 40, "load_abort": 600,
                     "watched": [2]}
"""

from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import scservo_sdk as scs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from move_to import MARGIN, _range_file, read  # noqa: E402

BAUDRATE = 1_000_000
WATCHED = (2, 3, 4)  # 既定で見張る関節。計画で "watched" を指定すればそちらを使う
# 複数の関節を同時に動かすと、摩擦で止まっている関節の「指令との差」が変わるだけで当たりと取り違える
# （2026-10-01 の 1 回目）。下ろすのを1関節にし、その関節だけを見張るのがよい


def signed_load(value: int | None) -> int:
    """負荷の読みは、10 ビット目が向き。符号つきの値に直す。"""
    if value is None:
        return 0
    return -(value & 0x3FF) if value & 0x400 else value


def main() -> None:
    plan = json.loads(Path(sys.argv[1]).read_text())
    path = [{int(k): int(v) for k, v in p.items()} for p in plan["path"]]
    dt, threshold = plan["dt"], plan["threshold"]
    first, last = plan["baseline"]
    torque = {int(k): v for k, v in plan["torque"].items()}
    watched = tuple(plan.get("watched", WATCHED))
    stable = plan.get("stable", 6)
    # 下へ押し込んでいる力の読みの下限。基準が取れないまま当たっても、ここで止める
    push_load = {int(k): v for k, v in plan.get("push_load", {}).items()}
    window_size = last - first + 1
    # 下ろしている向き。当たると、指令との差はこの向きに広がる
    direction = {sid: (path[-1][sid] > path[0][sid]) - (path[-1][sid] < path[0][sid]) for sid in watched}

    limits = json.loads(_range_file().read_text())["joints"]
    for point in path:
        for sid, goal in point.items():
            low, high = limits[str(sid)]["min"] + MARGIN, limits[str(sid)]["max"] - MARGIN
            if not low <= goal <= high:
                raise SystemExit(f"ID={sid}: 目標 {goal} は安全範囲 {low}〜{high} の外です")

    port = scs.PortHandler(sorted(glob.glob("/dev/ttyACM*"))[0])
    port.openPort()
    port.setBaudRate(BAUDRATE)
    packet = scs.PacketHandler(0)
    joints = sorted(path[0])
    for sid in joints:
        packet.write1ByteTxRx(port, sid, 41, 20)
        packet.write2ByteTxRx(port, sid, 46, 200)
        packet.write2ByteTxRx(port, sid, 48, torque.get(sid, 300))
    for sid in joints:  # 出発点へ（PC 側で、この点まではすでに運んである）
        packet.write2ByteTxRx(port, sid, 42, path[0][sid])
        packet.write1ByteTxRx(port, sid, 40, 1)
    time.sleep(1.0)

    steps, baseline, over, contact, reason = [], None, 0, None, "経路の終わりまで当たらなかった"
    for i, point in enumerate(path):
        for sid in joints:
            packet.write2ByteTxRx(port, sid, 42, point[sid])
        time.sleep(dt)
        pos = {sid: read(packet, port, sid, 56) for sid in joints}
        load = {sid: signed_load(read(packet, port, sid, 60)) for sid in (2, 3, 4)}
        if any(v is None for v in pos.values()):
            reason = f"{i} 刻み目で位置を読めなかった"
            break
        lag = {sid: point[sid] - pos[sid] for sid in watched}
        steps.append({"i": i, "goal": point, "pos": pos, "load": load, "lag": lag})
        if any(abs(v) > plan["load_abort"] for v in load.values()):
            contact, reason = i, f"{i} 刻み目で負荷が上限を超えた {load}"
            break
        if any(load[sid] <= limit for sid, limit in push_load.items() if sid in load):
            contact, reason = i, f"{i} 刻み目で押し込みの力が下限を超えた {load}"
            break
        if baseline is None and i >= last:
            window = steps[-window_size:]
            spread = max(max(s["lag"][sid] for s in window) - min(s["lag"][sid] for s in window)
                         for sid in watched)
            if spread <= stable:
                baseline = {sid: sum(s["lag"][sid] for s in window) / len(window) for sid in watched}
                steps[-1]["baseline_set"] = True
                continue
        if baseline is not None:
            deviation = sum(max(0.0, (lag[sid] - baseline[sid]) * (direction[sid] or 1)) for sid in watched)
            steps[-1]["deviation"] = round(deviation, 1)
            over = over + 1 if deviation > threshold else 0
            if over >= 2:
                contact, reason = i - 1, f"{i - 1} 刻み目で当たりを検知した（ずれの広がり {deviation:.1f}）"
                break

    # 上に逃がす。まず少し戻し、それから出発点へ
    back = path[max(0, len(steps) - 1 - plan["retract"])]
    for target in (back, path[0]):
        for sid in joints:
            packet.write2ByteTxRx(port, sid, 42, target[sid])
        time.sleep(1.0)
    after = {sid: read(packet, port, sid, 56) for sid in joints}
    port.closePort()
    print(json.dumps({"contact": contact, "reason": reason, "baseline": baseline,
                      "steps": steps, "after": after}, ensure_ascii=False))


if __name__ == "__main__":
    main()
