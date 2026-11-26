"""全サーボを可動範囲の中央（2048 ＝ 180°）へゆっくり動かす。Pi の上で動かす。

組み立て前に実行して、この位置でホーンを取り付ける。
こうしておくと、関節の可動範囲が 0/4095 の境目をまたがなくなる。

    python servo_center.py            ID 1〜6 を中央へ
    python servo_center.py 3          ID=3 だけ中央へ
"""

from __future__ import annotations

import glob
import sys
import time

import scservo_sdk as scs

BAUDRATE = 1_000_000
CENTER = 2048  # 0〜4095 の中央

ADDR_TORQUE_ENABLE = 40
ADDR_ACCELERATION = 41
ADDR_GOAL_POSITION = 42
ADDR_GOAL_SPEED = 46
ADDR_PRESENT_POSITION = 56

SPEED = 400  # ステップ/秒。約 35°/秒
ACCELERATION = 20


def main() -> None:
    ids = [int(a) for a in sys.argv[1:]] or list(range(1, 7))

    ports = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    if not ports:
        raise SystemExit("サーボ基板が見つかりません")
    port = scs.PortHandler(ports[0])
    if not port.openPort() or not port.setBaudRate(BAUDRATE):
        raise SystemExit("接続できませんでした")
    packet = scs.PacketHandler(0)

    try:
        for servo_id in ids:
            _, comm, _ = packet.ping(port, servo_id)
            if comm != scs.COMM_SUCCESS:
                print(f"ID={servo_id}: 応答なし。飛ばします")
                continue
            before, _, _ = packet.read2ByteTxRx(port, servo_id, ADDR_PRESENT_POSITION)
            packet.write1ByteTxRx(port, servo_id, ADDR_ACCELERATION, ACCELERATION)
            packet.write2ByteTxRx(port, servo_id, ADDR_GOAL_SPEED, SPEED)
            packet.write1ByteTxRx(port, servo_id, ADDR_TORQUE_ENABLE, 1)
            packet.write2ByteTxRx(port, servo_id, ADDR_GOAL_POSITION, CENTER)
            print(f"ID={servo_id}: {before} → {CENTER} へ移動中")
            time.sleep(1.5)

        time.sleep(1.0)
        print("\n--- 結果 ---")
        for servo_id in ids:
            pos, comm, _ = packet.read2ByteTxRx(port, servo_id, ADDR_PRESENT_POSITION)
            if comm == scs.COMM_SUCCESS:
                mark = "OK" if abs(pos - CENTER) <= 30 else "ずれ"
                print(f"ID={servo_id}: 現在 {pos}（{pos * 360 / 4096:.1f}°） {mark}")
    finally:
        port.closePort()


if __name__ == "__main__":
    main()
