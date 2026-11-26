"""全関節を、いまいる場所で保持する。何かを動かす前に、必ずこれを通す。Pi の上で動かす。

電源を入れ直すと、サーボの目標位置レジスタ（addr 42）は 0 に戻る。
その状態でトルクだけ入れると、関節は生値 0 を目指して突き当たりに全力で押し付ける。
ここでは「現在位置を目標として書いてから」トルクを入れるので、動かない。

トルクが切れた関節は、他の関節を動かした瞬間に自重で落ちる。
つまり scripts/safe_move.py の「指令しない関節はその場に留まる」という前提は、
全関節が保持されているときにしか成り立たない。この順序はそのための保証である。

すでにトルクが入っていて、目標と今の位置の差が KEEP_WITHIN 以内の関節は、目標を書き換えない。
重力で沈んで止まっているだけなので、今の位置を目標にすると、沈んだ分だけ目標が下がる。
1 関節ずつ動かすたびにこれを通すと、手を重ねるごとに肩が沈んでいった（2026-10-08、4 手で約 5°）。
差がそれより大きいとき（何かに押し付けているなど）は、これまでどおり今の位置を目標にして力を抜く。

    python hold.py          全関節を保持する
    python hold.py --off    全関節のトルクを切る（切った後に沈んだ量も報告する）
    python hold.py --off-arm  腕（1〜5）のトルクだけを切り、グリッパ（6）は今の位置で保つ。
                              人が腕を手で持って動かすとき（scripts/teach_point.py）。動く爪がぶらつかない
    python hold.py --keep-gripper  腕（1〜5）だけを保持し、グリッパ（6）には触らない。
                              物を持ったまま人が腕を動かしたあと（scripts/teach_holes.py --tube）。
                              物を握っているグリッパは、目標が今の位置より閉じた側にあり、その差で
                              握っている。差が KEEP_WITHIN を超えるので、ほかの関節と同じに扱うと、
                              目標が今の位置に書き換わり、握る力が抜けて物を落とす
"""

from __future__ import annotations

import glob
import json
import sys
import time

import scservo_sdk as scs

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from move_to import read  # noqa: E402

BAUDRATE = 1_000_000
JOINTS = (1, 2, 3, 4, 5, 6)
SPEED = 250
ACCELERATION = 10
HOLD_TORQUE = {2: 700, 3: 500}  # 腕の重さを支える関節は高め
DEFAULT_TORQUE = 300
SETTLE_S = 3.0  # トルクを切った後、沈み切るのを待つ時間
KEEP_WITHIN = 80  # 目標を残す、目標と今の位置の差の上限[カウント]。重力で沈む量（P=32 で 30〜60）より大きく


def main() -> None:
    release = "--off" in sys.argv
    arm_only = "--off-arm" in sys.argv
    keep_gripper = "--keep-gripper" in sys.argv
    port = scs.PortHandler(sorted(glob.glob("/dev/ttyACM*"))[0])
    port.openPort()
    port.setBaudRate(BAUDRATE)
    packet = scs.PacketHandler(0)

    result = {}
    for servo_id in JOINTS:
        if keep_gripper and servo_id == 6:
            continue
        if release or (arm_only and servo_id != 6):
            before = read(packet, port, servo_id, 56)
            packet.write1ByteTxRx(port, servo_id, 40, 0)
            result[servo_id] = {"torque": 0, "before": before}
            continue

        position = read(packet, port, servo_id, 56)
        if position is None:
            result[servo_id] = {"error": "位置を読めませんでした"}
            continue
        torque, comm, _ = packet.read1ByteTxRx(port, servo_id, 40)
        goal = read(packet, port, servo_id, 42) if comm == scs.COMM_SUCCESS and torque == 1 else None
        keep = goal is not None and abs(goal - position) <= KEEP_WITHIN
        packet.write1ByteTxRx(port, servo_id, 41, ACCELERATION)
        packet.write2ByteTxRx(port, servo_id, 46, SPEED)
        packet.write2ByteTxRx(port, servo_id, 48, HOLD_TORQUE.get(servo_id, DEFAULT_TORQUE))
        if not keep:
            packet.write2ByteTxRx(port, servo_id, 42, position)  # 先に目標＝現在位置
        packet.write1ByteTxRx(port, servo_id, 40, 1)  # そのあとトルク
        result[servo_id] = {"held_at": position, "goal": goal if keep else position, "kept": keep,
                            "torque_limit": HOLD_TORQUE.get(servo_id, DEFAULT_TORQUE)}

    # トルクを切ると腕は自重で沈む。切る前の値を「そこにある」と報告しないよう、
    # 落ち着くまで待ってから読み直す（2026-09-28 に、沈んだ後の姿勢を誤って報告した）
    time.sleep(SETTLE_S if release or arm_only else 0.3)
    for servo_id in JOINTS:
        entry = result.get(servo_id, {})
        key = "held_at" if "held_at" in entry else ("before" if "before" in entry else None)
        if key is None or entry[key] is None:
            continue
        now = read(packet, port, servo_id, 56)
        entry["after"] = now
        entry["moved"] = None if now is None else now - entry[key]
    port.closePort()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
