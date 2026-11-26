"""複数の関節を同時に、指定した生値まで動かす。Pi の上で動かす。

1関節ずつ動かすと動作の形が見えないので、まとめて指令する。
さらに、**全関節が同時に到着する**ように、関節ごとに速度を割り振る。

移動量の大きい関節に合わせて時間を決め、他の関節の速度をその時間に合わせる。
（速度指令が出力軸の単位であることは 2026-09-27 に実測で確かめた。scripts/gear_check.py）

    python pose_to.py '{"1": 1990, "2": 2446}' 150     いちばん遠い関節を速度150で
    python pose_to.py '{"1": 1990, "2": 2446}' 150 --log   動いている間、0.02 秒ごとに全関節の位置を読んで返す

目標は 1 回だけ送り、そこまでの動きはサーボ自身の加減速に任せる（区間の中で目標を書き換えない）。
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
ACCELERATION = 10
# 出力軸の速さ ÷ 速度指令。2026-09-27 に6関節すべてで実測したところ、
# 速度指令 100 に対して出力軸は 99〜107 カウント/秒で、関節による差はなかった。
# つまり速度指令は出力軸の単位であり、減速比の違いはサーボ内部で吸収されている。
# 補正は要らないが、後から必要になったときのために仕組みだけ残す
GEAR_SCALE: dict[int, float] = {}
MIN_SPEED, MAX_SPEED = 20, 1000
TORQUE_LIMITS = {2: 700, 3: 500}
DEFAULT_TORQUE = 300
SETTLE_S = 0.6
LOG_INTERVAL = 0.02


def main() -> None:
    goals = {int(k): int(v) for k, v in json.loads(sys.argv[1]).items()}
    speed = int(sys.argv[2]) if len(sys.argv) > 2 else 150

    limits = json.loads(_range_file().read_text())["joints"]
    for servo_id, goal in goals.items():
        low = limits[str(servo_id)]["min"] + MARGIN
        high = limits[str(servo_id)]["max"] - MARGIN
        if not low <= goal <= high:
            raise SystemExit(f"ID={servo_id}: 目標 {goal} は安全範囲 {low}〜{high} の外です")

    port = scs.PortHandler(sorted(glob.glob("/dev/ttyACM*"))[0])
    port.openPort()
    port.setBaudRate(BAUDRATE)
    packet = scs.PacketHandler(0)

    before = {i: read(packet, port, i, 56) for i in goals}
    travel = {i: abs(goals[i] - (before[i] or goals[i])) for i in goals}
    # 減速比の違いを吸収し、全関節を同時に到着させる。
    # いちばん遠い関節を指定速度で動かし、他はその所要時間に合わせて遅くする
    # 基準は「移動量が最大」ではなく「所要時間が最長」の関節。減速比の違いを踏まえる
    slowest = max(goals, key=lambda i: travel[i] / GEAR_SCALE.get(i, 1.0))
    duration = max(travel[slowest] / (speed * GEAR_SCALE.get(slowest, 1.0)), 0.05)
    speeds = {i: max(MIN_SPEED, min(MAX_SPEED, round(travel[i] / GEAR_SCALE.get(i, 1.0) / duration)))
              for i in goals}

    for servo_id in goals:
        packet.write1ByteTxRx(port, servo_id, 41, ACCELERATION)
        packet.write2ByteTxRx(port, servo_id, 46, speeds[servo_id])
        packet.write2ByteTxRx(port, servo_id, 48, TORQUE_LIMITS.get(servo_id, DEFAULT_TORQUE))
    for servo_id, goal in goals.items():  # 目標は続けて書き、ほぼ同時に動き出させる
        packet.write2ByteTxRx(port, servo_id, 42, goal)
    for servo_id in goals:
        packet.write1ByteTxRx(port, servo_id, 40, 1)

    trace = []
    if "--log" in sys.argv:
        reader = scs.GroupSyncRead(port, packet, 56, 2)
        for servo_id in goals:
            reader.addParam(servo_id)
        started = time.time()
        while time.time() - started < min(15.0, duration + SETTLE_S):
            if reader.txRxPacket() == scs.COMM_SUCCESS:
                trace.append([round(time.time() - started, 4),
                              {str(i): reader.getData(i, 56, 2) if reader.isAvailable(i, 56, 2) else None
                               for i in goals}])
            time.sleep(max(0.0, started + len(trace) * LOG_INTERVAL - time.time()))
    else:
        time.sleep(min(15.0, duration + SETTLE_S))

    after = {i: read(packet, port, i, 56) for i in goals}
    loads = {i: read(packet, port, i, 60) for i in goals}
    port.closePort()
    print(json.dumps({"goals": goals, "speeds": speeds, "before": before, "after": after,
                      "diff": {i: (after[i] - goals[i]) if after[i] is not None else None for i in goals},
                      "load": loads, "duration": round(duration, 3), "trace": trace}, ensure_ascii=False))


if __name__ == "__main__":
    main()
