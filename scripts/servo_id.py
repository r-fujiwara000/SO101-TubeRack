"""サーボ（Feetech STS3215）の番号（ID）を1個ずつ設定する。Pi の上で動かす。

組み立てる前に、サーボを1個だけ基板につないだ状態で使う。
全部のサーボは工場出荷時 ID=1 なので、つないだまま設定すると混線する。

    python servo_id.py scan        つながっているサーボを探す
    python servo_id.py check       つながっているサーボの情報を表示
    python servo_id.py set 3       つながっている1個に ID=3 を書き込む

SO-101 の割り当て:
    1 肩の旋回 / 2 肩の上下 / 3 肘 / 4 手首の上下 / 5 手首の回転 / 6 グリッパ
"""

from __future__ import annotations

import glob
import sys
import time

import scservo_sdk as scs

BAUDRATE = 1_000_000  # SO-101 の標準
ADDR_ID = 5
ADDR_BAUD = 6
ADDR_LOCK = 55  # 0 を書くと EEPROM に書き込めるようになる
ADDR_PRESENT_POSITION = 56


def open_port() -> tuple[scs.PortHandler, object]:
    """USB につながったサーボ基板を開く。"""
    candidates = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    if not candidates:
        raise SystemExit("サーボ基板が見つかりません。USB ケーブルと電源を確認してください")
    if len(candidates) > 1:
        print(f"複数見つかりました: {candidates} → 最初のものを使います")

    port = scs.PortHandler(candidates[0])
    if not port.openPort():
        raise SystemExit(f"{candidates[0]} を開けませんでした")
    if not port.setBaudRate(BAUDRATE):
        raise SystemExit("通信速度を設定できませんでした")
    print(f"接続: {candidates[0]}  通信速度 {BAUDRATE}")
    return port, scs.PacketHandler(0)


def find_servos(port, packet, id_range=range(1, 21)) -> list[int]:
    """応答するサーボの ID を返す。"""
    found = []
    for servo_id in id_range:
        _, comm, _ = packet.ping(port, servo_id)
        if comm == scs.COMM_SUCCESS:
            found.append(servo_id)
    return found


def read_position(port, packet, servo_id) -> int | None:
    value, comm, _ = packet.read2ByteTxRx(port, servo_id, ADDR_PRESENT_POSITION)
    return value if comm == scs.COMM_SUCCESS else None


def cmd_scan(port, packet) -> None:
    print("ID 1〜20 を探しています...")
    found = find_servos(port, packet)
    if not found:
        print("見つかりませんでした。電源、配線、通信速度を確認してください")
        return
    for servo_id in found:
        pos = read_position(port, packet, servo_id)
        angle = f"{pos * 360 / 4096:6.1f}°" if pos is not None else "読めず"
        print(f"  ID={servo_id:3d}  現在角度 {angle}（生値 {pos}）")


def cmd_set(port, packet, new_id: int) -> None:
    found = find_servos(port, packet)
    if len(found) == 0:
        raise SystemExit("サーボが見つかりません")
    if len(found) > 1:
        raise SystemExit(f"{len(found)} 個つながっています（{found}）。1個だけにしてください")

    old_id = found[0]
    if old_id == new_id:
        print(f"すでに ID={new_id} です。何もしません")
        return

    print(f"ID を {old_id} → {new_id} に変更します")
    comm, _ = packet.write1ByteTxRx(port, old_id, ADDR_LOCK, 0)  # EEPROM への書き込みを許可
    if comm != scs.COMM_SUCCESS:
        raise SystemExit(f"書き込みロックを外せませんでした: {packet.getTxRxResult(comm)}")
    time.sleep(0.05)

    # ID を書いた瞬間にサーボの番号が変わるため、古い番号宛ての返事は返ってこない。
    # 応答を待たずに送り、新しい番号で生きているかで判定する。
    packet.write1ByteTxOnly(port, old_id, ADDR_ID, new_id)
    time.sleep(0.1)

    comm, _ = packet.write1ByteTxRx(port, new_id, ADDR_LOCK, 1)  # 書き込みロックを戻す
    if comm != scs.COMM_SUCCESS:
        raise SystemExit("ロックを戻せませんでした。電源を入れ直して確認してください")

    time.sleep(0.1)
    if new_id in find_servos(port, packet, [new_id]):
        print(f"完了: ID={new_id} で応答しました")
    else:
        raise SystemExit("新しい ID で応答しません。電源を入れ直して scan で確認してください")


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] not in {"scan", "check", "set"}:
        raise SystemExit(__doc__)

    port, packet = open_port()
    try:
        if args[0] in {"scan", "check"}:
            cmd_scan(port, packet)
        else:
            if len(args) != 2:
                raise SystemExit("使い方: python servo_id.py set 3")
            new_id = int(args[1])
            if not 1 <= new_id <= 253:
                raise SystemExit("ID は 1〜253 の範囲です")
            cmd_set(port, packet, new_id)
    finally:
        port.closePort()


if __name__ == "__main__":
    main()
