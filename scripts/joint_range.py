"""各関節を手で動かして、可動範囲（最小・最大）を記録する。Pi の上で動かす。

トルクを切った状態で、人がゆっくり各関節を端から端まで動かす。
その間の生値を読み続け、関節ごとの最小・最大と、境目（0/4095）をまたいだかを記録する。

    python joint_range.py 120        120秒間記録する（既定は90秒）

結果は ~/calib/joint_range.json に保存する。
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
ADDR_PRESENT_POSITION = 56
JOINTS = {1: "肩の旋回", 2: "肩の上下", 3: "肘", 4: "手首の上下", 5: "手首の回転", 6: "グリッパ"}
OUT = Path.home() / "calib" / "joint_range.json"


def main() -> None:
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0

    ports = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    if not ports:
        raise SystemExit("サーボ基板が見つかりません")
    port = scs.PortHandler(ports[0])
    if not port.openPort() or not port.setBaudRate(BAUDRATE):
        raise SystemExit("接続できませんでした")
    packet = scs.PacketHandler(0)

    # 手で動かせるように、トルクを切る
    for servo_id in JOINTS:
        packet.write1ByteTxRx(port, servo_id, ADDR_TORQUE_ENABLE, 0)

    stats = {i: {"min": None, "max": None, "wrap": False, "last": None, "samples": 0} for i in JOINTS}
    start = time.time()
    print(f"{duration:.0f} 秒間、記録します。各関節をゆっくり端から端まで動かしてください")

    while time.time() - start < duration:
        for servo_id in JOINTS:
            pos, comm, _ = packet.read2ByteTxRx(port, servo_id, ADDR_PRESENT_POSITION)
            if comm != scs.COMM_SUCCESS:
                continue
            s = stats[servo_id]
            s["samples"] += 1
            s["min"] = pos if s["min"] is None else min(s["min"], pos)
            s["max"] = pos if s["max"] is None else max(s["max"], pos)
            if s["last"] is not None and abs(pos - s["last"]) > 2048:
                s["wrap"] = True  # 0/4095 の境目をまたいだ
            s["last"] = pos
        time.sleep(0.05)

    for servo_id in JOINTS:
        packet.write1ByteTxRx(port, servo_id, ADDR_TORQUE_ENABLE, 0)
    port.closePort()

    print("\nID 関節        最小   最大   範囲     中央   境目またぎ")
    result = {}
    for servo_id, name in JOINTS.items():
        s = stats[servo_id]
        if s["min"] is None:
            print(f"{servo_id}  {name}: 記録なし")
            continue
        span = s["max"] - s["min"]
        center = (s["max"] + s["min"]) // 2
        wrap = "あり" if s["wrap"] else "なし"
        print(
            f"{servo_id}  {name:<10s} {s['min']:5d}  {s['max']:5d}  "
            f"{span:5d} ({span * 360 / 4096:5.1f}°)  {center:5d}   {wrap}"
        )
        result[servo_id] = {
            "name": name,
            "min": s["min"],
            "max": s["max"],
            "center": center,
            "span_deg": round(span * 360 / 4096, 2),
            "wrapped": s["wrap"],
            "samples": s["samples"],
        }

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\n保存しました: {OUT}")


if __name__ == "__main__":
    main()
