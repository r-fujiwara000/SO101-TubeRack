"""サーボの制御ゲイン（P, D, I）と最小起動力を書き換え、読み直して確かめる。Pi の上で動かす。

ゲインはサーボの EEPROM 領域（addr 21〜23）にある。書き込みロック（addr 55）が 1 のまま書くと、
値は効くが電源を切ると元に戻る（Feetech の仕様）。実験ではロックを外さずに書き、
終わったら必ず元の値（P=32, D=32, I=0）に書き戻す。

    python set_gain.py 2              ID=2 のゲインを読むだけ
    python set_gain.py 2 --i 4        ID=2 の I を 4 にする
    python set_gain.py 2 --i 0        元に戻す
    python set_gain.py 1 --min-force 16   ID=1 の最小起動力（addr 24、2バイト）を 16 にする
    python set_gain.py 1 --max-acc 254    ID=1 の加速度の上限（addr 85）を 254 にする

最小起動力は、位置のずれが不感帯を超えているときの出力の下限。摩擦に負けて手前で止まるのを減らす。
ID=1（C044）だけ工場出荷で 0、他の C001 は 16 だった（2026-09-29）。
加速度の上限は、全関節とも工場出荷で 50 だった（2026-10-07）。LeRobot は接続のたびに 254 に書き換えている。
"""

from __future__ import annotations

import glob
import json
import sys

import scservo_sdk as scs

BAUDRATE = 1_000_000
ADDR = {"P": 21, "D": 22, "I": 23, "min_force": 24, "max_acc": 85, "lock": 55}
WIDE = {"min_force"}  # 2バイトのもの
LIMITS = {"P": (1, 64), "D": (0, 64), "I": (0, 32), "min_force": (0, 64),
          "max_acc": (50, 254)}  # 実験で使ってよい範囲


def read_all(packet, port, servo_id: int) -> dict[str, int | None]:
    values = {}
    for name, addr in ADDR.items():
        reader = packet.read2ByteTxRx if name in WIDE else packet.read1ByteTxRx
        value, comm, _ = reader(port, servo_id, addr)
        values[name] = value if comm == scs.COMM_SUCCESS else None
    return values


def main() -> None:
    servo_id = int(sys.argv[1])
    changes = {}
    for name in ("P", "D", "I", "min_force", "max_acc"):
        flag = "--" + name.lower().replace("_", "-")
        if flag in sys.argv:
            value = int(sys.argv[sys.argv.index(flag) + 1])
            low, high = LIMITS[name]
            if not low <= value <= high:
                raise SystemExit(f"{name}={value} は実験で使う範囲 {low}〜{high} の外です")
            changes[name] = value

    port = scs.PortHandler(sorted(glob.glob("/dev/ttyACM*"))[0])
    port.openPort()
    port.setBaudRate(BAUDRATE)
    packet = scs.PacketHandler(0)

    before = read_all(packet, port, servo_id)
    if changes and before["lock"] != 1:
        port.closePort()
        raise SystemExit(f"書き込みロックが {before['lock']} です。"
                         "電源を切っても残る書き込みになるので中止します")
    for name, value in changes.items():
        writer = packet.write2ByteTxRx if name in WIDE else packet.write1ByteTxRx
        writer(port, servo_id, ADDR[name], value)
    after = read_all(packet, port, servo_id)
    port.closePort()

    wrong = {name: after[name] for name, value in changes.items() if after[name] != value}
    print(json.dumps({"id": servo_id, "before": before, "after": after, "not_applied": wrong},
                     ensure_ascii=False))
    if wrong:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
