"""関節の減速比を、出力軸の速さから見分ける。Pi の上で動かす。

速度指令はモータ側の単位なので、同じ値を書いても減速比が違えば出力軸の速さが変わる。
1:345 を基準にすると、1:191 は 1.81 倍、1:147 は 2.35 倍になる。この差は十分大きい。

動かしながら位置を読み続け、加速と減速を除いた区間の傾きを出力軸の速さとする。
安全の判断は PC 側（scripts/safe_move.py の check_path）が済ませている。

速度上限の内側では、どの減速比でも指令どおりに動く（2026-09-27 に6関節で確認）。
減速比が現れるのは、速度指令がその関節の出せる最高速度を超えたとき。
そこで速度指令を段階的に上げ、出力が指令についてこなくなる点（頭打ち）を探す。
頭打ちの速度は「モータの無負荷回転数 ÷ 減速比」に比例するので、
1:147 は 1:345 の 2.35 倍の速度までついてくる。

    python gear_check.py 3 150 100         ID=3 を 150 カウント、速度指令 100 で
    python gear_check.py 1 400 --ramp      ID=1 を 400 カウント、速度を段階的に上げる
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
from pose_to import DEFAULT_TORQUE, TORQUE_LIMITS  # noqa: E402

BAUDRATE = 1_000_000
ACCELERATION = 10
TIMEOUT_S = 8.0
RATIOS = {"1:345": 1.00, "1:191": 345 / 191, "1:147": 345 / 147}


def slope(samples: list[tuple[float, int]]) -> float:
    """(時刻, 位置) の並びから、最小二乗で傾き[カウント/秒]を出す。"""
    n = len(samples)
    mean_t = sum(t for t, _ in samples) / n
    mean_p = sum(p for _, p in samples) / n
    denominator = sum((t - mean_t) ** 2 for t, _ in samples)
    return sum((t - mean_t) * (p - mean_p) for t, p in samples) / denominator if denominator else 0.0


RAMP = (300, 600, 900, 1200, 1600, 2000, 2600, 3200)


def measure(packet, port, servo_id, start, goal, speed, acceleration):
    """1往復ぶん動かし、加速・減速を除いた区間の出力軸の速さ[カウント/秒]を返す。"""
    packet.write1ByteTxRx(port, servo_id, 41, acceleration)
    packet.write2ByteTxRx(port, servo_id, 46, speed)
    samples, began = [], time.time()
    packet.write2ByteTxRx(port, servo_id, 42, goal)
    while time.time() - began < TIMEOUT_S:
        value, comm, _ = packet.read2ByteTxRx(port, servo_id, 56)
        if comm == scs.COMM_SUCCESS:
            samples.append((time.time() - began, value))
            if abs(value - goal) <= 3:
                break
    span = max(1, abs(goal - start))
    moving = [(t, p) for t, p in samples if 0.3 <= abs(p - start) / span <= 0.7]
    return (abs(slope(moving)) if len(moving) >= 4 else float("nan")), len(samples)


def main() -> None:
    servo_id, travel = int(sys.argv[1]), int(sys.argv[2])
    ramp = "--ramp" in sys.argv or "--speeds" in sys.argv
    speeds = RAMP
    if "--speeds" in sys.argv:  # 例: --speeds 300,600,900（荷重のかかる関節は、見分けに足る所まで）
        speeds = tuple(int(v) for v in sys.argv[sys.argv.index("--speeds") + 1].split(","))
    speed = 100 if ramp else int(sys.argv[3])

    limits = json.loads(_range_file().read_text())["joints"][str(servo_id)]
    low, high = limits["min"] + MARGIN, limits["max"] - MARGIN

    port = scs.PortHandler(sorted(glob.glob("/dev/ttyACM*"))[0])
    port.openPort()
    port.setBaudRate(BAUDRATE)
    packet = scs.PacketHandler(0)

    start = read(packet, port, servo_id, 56)
    if start is None:
        raise SystemExit(f"ID={servo_id}: 位置を読めませんでした")
    # 可動範囲の広いほうへ動かす
    direction = 1 if (high - start) >= (start - low) else -1
    goal = start + direction * travel
    if not low <= goal <= high:
        raise SystemExit(f"ID={servo_id}: 目標 {goal} は安全範囲 {low}〜{high} の外です")

    packet.write2ByteTxRx(port, servo_id, 48, TORQUE_LIMITS.get(servo_id, DEFAULT_TORQUE))
    packet.write1ByteTxRx(port, servo_id, 40, 1)

    results = []
    for command in (speeds if ramp else (speed,)):
        # 加速度は指令速度に届く程度まで上げる。低いままだと加速し切る前に着いてしまう
        acceleration = min(150, max(10, round(command / 12)))
        for target in (goal, start):  # 往って復る。荷重のかかる関節は、重力で往きと復りの速さが変わる
            achieved, count = measure(packet, port, servo_id, start if target == goal else goal,
                                      target, command, acceleration)
            results.append({"speed_command": command, "acceleration": acceleration,
                            "leg": "往き" if target == goal else "復り",
                            "output_counts_per_s": round(achieved, 1),
                            "ratio_to_command": round(achieved / command, 3),
                            "samples": count})
        time.sleep(0.2)
    port.closePort()
    print(json.dumps({"id": servo_id, "start": start, "goal": goal, "steps": results},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
