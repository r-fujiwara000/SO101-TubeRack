"""アームの現在の生値を読んで JSON で出す。Pi の上で動かす。

    python read_pose.py          → {"1": 1918, "2": 1399, ...}
"""

from __future__ import annotations

import glob
import json
import time

import scservo_sdk as scs


def main() -> None:
    ports = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    port = scs.PortHandler(ports[0])
    port.openPort()
    port.setBaudRate(1_000_000)
    packet = scs.PacketHandler(0)

    result = {}
    for servo_id in range(1, 7):
        for _ in range(8):
            try:
                value, comm, _ = packet.read2ByteTxRx(port, servo_id, 56)
                if comm == scs.COMM_SUCCESS:
                    result[servo_id] = value
                    break
            except Exception:  # noqa: BLE001  通信失敗は再試行する
                pass
            time.sleep(0.1)
    port.closePort()
    print(json.dumps(result))


if __name__ == "__main__":
    main()
