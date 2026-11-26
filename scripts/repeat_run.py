"""同じ目標へ、上から・下から交互に戻る動作を繰り返し、着地点を記録する。Pi の上で動かす。

繰り返し性（同じ指令で同じ位置に止まるか）と、
ヒステリシス（近づく向きで着地点がずれるか＝バックラッシの効き方）を測る。

安全の判断は PC 側の scripts/repeatability.py が済ませている。
ここは最後の砦として、可動範囲の端から 80 カウント以内に入らないことだけを見る。

    python repeat_run.py 3 1200 150 10          ID=3、目標1200、±150、各向き10回
    python repeat_run.py 2 1700 150 10 --torque 700
    python repeat_run.py 3 1200 150 20 --from 下から   下からだけ20回（片側位置決め）
"""

from __future__ import annotations

import glob
import json
import sys
import time

import scservo_sdk as scs

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from move_to import MARGIN, _range_file, read  # noqa: E402

BAUDRATE = 1_000_000
SPEED = 250  # カウント/秒
ACCELERATION = 10
SETTLE_S = 1.0  # 目標到達後、読むまでの待ち
SAMPLES = 5  # 1回の着地につき読む回数（中央値を採る）


def goto(packet, port, servo_id: int, goal: int, travel: int) -> None:
    packet.write2ByteTxRx(port, servo_id, 42, goal)
    time.sleep(min(15.0, travel / SPEED + SETTLE_S))


def median(values: list[int]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return float(ordered[mid]) if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def main() -> None:
    servo_id, target, delta, cycles = (int(sys.argv[i]) for i in (1, 2, 3, 4))
    # I ゲインを入れると、止まってからゆっくり寄っていく。そのときは長く待ってから読む
    global SETTLE_S
    if "--settle" in sys.argv:
        SETTLE_S = float(sys.argv[sys.argv.index("--settle") + 1])
    torque_limit = 300
    if "--torque" in sys.argv:
        torque_limit = max(100, min(900, int(sys.argv[sys.argv.index("--torque") + 1])))

    limits = json.loads(_range_file().read_text())["joints"][str(servo_id)]
    low, high = limits["min"] + MARGIN, limits["max"] - MARGIN
    for value in (target, target - delta, target + delta):
        if not low <= value <= high:
            raise SystemExit(f"ID={servo_id}: {value} は安全範囲 {low}〜{high} の外です")

    port = scs.PortHandler(sorted(glob.glob("/dev/ttyACM*"))[0])
    port.openPort()
    port.setBaudRate(BAUDRATE)
    packet = scs.PacketHandler(0)

    packet.write1ByteTxRx(port, servo_id, 41, ACCELERATION)
    packet.write2ByteTxRx(port, servo_id, 46, SPEED)
    packet.write2ByteTxRx(port, servo_id, 48, torque_limit)
    packet.write1ByteTxRx(port, servo_id, 40, 1)

    goto(packet, port, servo_id, target, abs(target - (read(packet, port, servo_id, 56) or target)))

    approaches = [("下から", target - delta), ("上から", target + delta)]
    if "--from" in sys.argv:
        wanted = sys.argv[sys.argv.index("--from") + 1]
        approaches = [a for a in approaches if a[0] == wanted]
        if not approaches:
            raise SystemExit(f"--from は 下から / 上から のどちらかです（受け取った値: {wanted}）")

    records = []
    for cycle in range(cycles):
        for direction, away in approaches:
            goto(packet, port, servo_id, away, delta)
            goto(packet, port, servo_id, target, delta)
            samples = [read(packet, port, servo_id, 56) for _ in range(SAMPLES)]
            samples = [s for s in samples if s is not None]
            records.append(
                {
                    "cycle": cycle,
                    "direction": direction,
                    "target": target,
                    "arrived": median(samples) if samples else None,
                    "spread": (max(samples) - min(samples)) if samples else None,
                    "load": read(packet, port, servo_id, 60),
                }
            )

    temp, _, _ = packet.read1ByteTxRx(port, servo_id, 63)
    port.closePort()
    print(json.dumps({"id": servo_id, "target": target, "delta": delta,
                      "torque_limit": torque_limit, "temp": temp, "records": records},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
