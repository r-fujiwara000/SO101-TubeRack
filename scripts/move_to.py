"""指定した関節を、指定した生値まで動かす。Pi の上で動かす。

可動範囲の端から 80 カウント以内には入らない（最後の砦）。速度・加速度・力の上限は低く固定。

    python move_to.py 3 2200            ID=3 を生値 2200 へ
    python move_to.py 3 2200 --off      動作後にトルクを切る
    python move_to.py 2 2363 --torque 700  力の上限を上げる（腕を持ち上げる関節用）
"""

from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import scservo_sdk as scs

BAUDRATE = 1_000_000
SPEED = 250
ACCELERATION = 10
TORQUE_LIMIT = 300
MARGIN = 80  # 最後の砦。判断は scripts/safe_move.py（余裕100）が行う


def _range_file() -> Path:
    name = "joint_range_20260930.json"
    for base in (Path(__file__).resolve().parents[1], Path.home()):
        path = base / "data" / "raw" / name
        if path.exists():
            return path
    raise SystemExit(f"{name} が見つかりません")


def read(packet, port, servo_id, addr, tries=8):
    for _ in range(tries):
        try:
            value, comm, _ = packet.read2ByteTxRx(port, servo_id, addr)
            if comm == scs.COMM_SUCCESS:
                return value
        except Exception:  # noqa: BLE001  通信失敗は再試行する
            pass
        time.sleep(0.08)
    return None


def main() -> None:
    servo_id, goal = int(sys.argv[1]), int(sys.argv[2])
    torque_limit = TORQUE_LIMIT
    if "--torque" in sys.argv:
        torque_limit = max(100, min(900, int(sys.argv[sys.argv.index("--torque") + 1])))
    limits = json.loads(_range_file().read_text())["joints"][str(servo_id)]
    low, high = limits["min"] + MARGIN, limits["max"] - MARGIN
    if not low <= goal <= high:
        raise SystemExit(f"ID={servo_id}: 目標 {goal} は安全範囲 {low}〜{high} の外です")

    port = scs.PortHandler(sorted(glob.glob("/dev/ttyACM*"))[0])
    port.openPort()
    port.setBaudRate(BAUDRATE)
    packet = scs.PacketHandler(0)

    before = read(packet, port, servo_id, 56)
    packet.write1ByteTxRx(port, servo_id, 41, ACCELERATION)
    packet.write2ByteTxRx(port, servo_id, 46, SPEED)
    packet.write2ByteTxRx(port, servo_id, 48, torque_limit)
    packet.write2ByteTxRx(port, servo_id, 42, goal)
    packet.write1ByteTxRx(port, servo_id, 40, 1)

    # 上限は、可動域いっぱい（約2700カウント）を動いても足りる長さにする。
    # 移動より短いと、動き終わる前に読んでしまい「大きくずれた」と誤報告する（2026-09-27）
    travel = abs(goal - (before or goal))
    time.sleep(min(15.0, 1.0 + travel / SPEED))

    after = read(packet, port, servo_id, 56)
    load = read(packet, port, servo_id, 60)
    temp, _, _ = packet.read1ByteTxRx(port, servo_id, 63)
    if "--off" in sys.argv:
        packet.write1ByteTxRx(port, servo_id, 40, 0)
    port.closePort()

    result = {
        "id": servo_id,
        "torque_limit": torque_limit,
        "before": before,
        "goal": goal,
        "after": after,
        "diff": (after - goal) if after is not None else None,
        "load": load,
        "temp": temp,
    }
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
