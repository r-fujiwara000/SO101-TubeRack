"""1関節を小さく一歩動かし、止まるまでの位置の時間変化を記録する。Pi の上で動かす。

見るもの: 行き過ぎ（オーバーシュート）、止まるまでの時間（整定時間）、止まった後の揺れ、最後のずれ。
上りと下りの両方を記録する（荷重に逆らう向きと、荷重と同じ向き）。
安全の判断は PC 側（scripts/safe_move.py の check_path）が済ませている。

    python step_response.py 2 2600 150 3.0     ID=2 を 2600 から ±150、各 3 秒記録
"""

from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import scservo_sdk as scs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from move_to import MARGIN, _range_file  # noqa: E402
from pose_to import DEFAULT_TORQUE, TORQUE_LIMITS  # noqa: E402

BAUDRATE = 1_000_000
SPEED = 250
ACCELERATION = 10


def record(packet, port, servo_id: int, goal: int, seconds: float) -> list[tuple[float, int]]:
    packet.write2ByteTxRx(port, servo_id, 42, goal)
    began, samples = time.time(), []
    while time.time() - began < seconds:
        value, comm, _ = packet.read2ByteTxRx(port, servo_id, 56)
        if comm == scs.COMM_SUCCESS:
            samples.append((round(time.time() - began, 4), value))
    return samples


def main() -> None:
    servo_id, center, step = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0

    limits = json.loads(_range_file().read_text())["joints"][str(servo_id)]
    low, high = limits["min"] + MARGIN, limits["max"] - MARGIN
    for value in (center - step, center + step):
        if not low <= value <= high:
            raise SystemExit(f"ID={servo_id}: {value} は安全範囲 {low}〜{high} の外です")

    port = scs.PortHandler(sorted(glob.glob("/dev/ttyACM*"))[0])
    port.openPort()
    port.setBaudRate(BAUDRATE)
    packet = scs.PacketHandler(0)
    packet.write1ByteTxRx(port, servo_id, 41, ACCELERATION)
    packet.write2ByteTxRx(port, servo_id, 46, SPEED)
    packet.write2ByteTxRx(port, servo_id, 48, TORQUE_LIMITS.get(servo_id, DEFAULT_TORQUE))
    packet.write1ByteTxRx(port, servo_id, 40, 1)

    record(packet, port, servo_id, center - step, seconds)  # 出発点へ
    runs = {"上り": record(packet, port, servo_id, center + step, seconds),
            "下り": record(packet, port, servo_id, center - step, seconds)}
    record(packet, port, servo_id, center, seconds)  # 真ん中に戻しておく
    temp, _, _ = packet.read1ByteTxRx(port, servo_id, 63)
    port.closePort()
    print(json.dumps({"id": servo_id, "center": center, "step": step, "temp": temp,
                      "runs": {k: {"goal": center + (step if k == "上り" else -step), "samples": v}
                               for k, v in runs.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
