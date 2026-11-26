"""1関節だけを小さく動かして、指令値と実際の位置の差を記録する。Pi の上で動かす。

安全側の設定（速度・加速度を低く、力の上限を制限）で動かす。
可動範囲の外には出さない。

    python move_test.py 3 5        ID=3 を ±5° 動かす
"""

from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import scservo_sdk as scs

BAUDRATE = 1_000_000
ADDR_TORQUE_ENABLE = 40
ADDR_ACCELERATION = 41
ADDR_GOAL_POSITION = 42
ADDR_GOAL_SPEED = 46
ADDR_TORQUE_LIMIT = 48
ADDR_PRESENT_POSITION = 56
ADDR_PRESENT_LOAD = 60
ADDR_PRESENT_TEMPERATURE = 63

SPEED = 200  # ステップ/秒（約 18°/秒）
ACCELERATION = 10
TORQUE_LIMIT = 300  # 最大 1000 のうち 3割
MARGIN = 100  # 可動範囲の端から、これだけ内側までしか動かさない

def _range_file() -> Path:
    """可動範囲のファイルを、リポジトリ内と Pi のホーム配下の両方から探す。"""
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
        except Exception:  # noqa: BLE001  通信の失敗は再試行する
            pass
        time.sleep(0.1)
    return None


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("使い方: python move_test.py <ID> <動かす角度[deg]>")
    servo_id, delta_deg = int(sys.argv[1]), float(sys.argv[2])
    delta = round(delta_deg * 4096 / 360)

    limits = json.loads(_range_file().read_text())["joints"][str(servo_id)]
    low, high = limits["min"] + MARGIN, limits["max"] - MARGIN

    ports = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    port = scs.PortHandler(ports[0])
    if not port.openPort() or not port.setBaudRate(BAUDRATE):
        raise SystemExit("接続できませんでした")
    packet = scs.PacketHandler(0)

    start = read(packet, port, servo_id, ADDR_PRESENT_POSITION)
    if start is None:
        raise SystemExit("位置を読めませんでした")
    targets = [start, start + delta, start - delta, start]
    if any(not (low <= t <= high) for t in targets):
        raise SystemExit(f"可動範囲（{low}〜{high}）を外れるので中止します。目標: {targets}")

    print(f"ID={servo_id} {limits['name']}  現在 {start}  可動範囲 {low}〜{high}")
    packet.write1ByteTxRx(port, servo_id, ADDR_ACCELERATION, ACCELERATION)
    packet.write2ByteTxRx(port, servo_id, ADDR_GOAL_SPEED, SPEED)
    packet.write2ByteTxRx(port, servo_id, ADDR_TORQUE_LIMIT, TORQUE_LIMIT)
    packet.write2ByteTxRx(port, servo_id, ADDR_GOAL_POSITION, start)  # 今の位置を保持
    packet.write1ByteTxRx(port, servo_id, ADDR_TORQUE_ENABLE, 1)
    time.sleep(0.5)

    print("\n指令値   到達値   差     負荷   温度")
    log = []
    for target in targets:
        packet.write2ByteTxRx(port, servo_id, ADDR_GOAL_POSITION, target)
        time.sleep(2.0)
        actual = read(packet, port, servo_id, ADDR_PRESENT_POSITION)
        load = read(packet, port, servo_id, ADDR_PRESENT_LOAD)
        temp, _, _ = packet.read1ByteTxRx(port, servo_id, ADDR_PRESENT_TEMPERATURE)
        diff = actual - target if actual is not None else None
        print(f"{target:6d}  {actual:6}  {diff:+5}  {load:5}  {temp:3d}℃")
        log.append({"target": target, "actual": actual, "diff": diff, "load": load, "temp": temp})

    print("\n動作を終えました。トルクは入れたままです（手を離しても保持します）")
    port.closePort()


if __name__ == "__main__":
    main()
