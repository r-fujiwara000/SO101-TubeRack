"""棚の穴の位置を、腕で教える。キーボードに触らずに済むように、止まったら読む。Pi の上で動かす。

人が両手で腕を持つので、キーボードは使わない。教え方は 2 つある。

爪の先で教える（既定）
  1. 腕を手で持って軽く押す（どれかの関節が 4 カウント動く）と、腕（1〜5）のトルクが切れる。グリッパは
     閉じたまま保つ。人が持っているときにしか切れない。120 秒押されなければ、何もせずに終わる
  2. 固定側の爪の先を角の穴の真ん中に、上の板の上面の高さで当てて、3 つ数える間止める。合図は返さない
     （爪を開くと、動く爪の先が横に振れて板に当たる。15° で約 17 mm、穴の半径は 14.5 mm）。どの角の穴かは、
     カメラで読んだ棚の位置（data/raw/rack_*.json）から近いもので決める。順番は自由
  3. 終わったら、グリッパを高く（爪の先が机から 15 cm 以上）上げて 2 秒止める。そこで 2 回ぱくぱくして、
     その姿勢のままトルクが入る（~/hold.py）。6 分たっても終わらなければ、その姿勢でトルクを入れる

持ったチューブで教える（--tube）
  チューブを縦に持った腕を人が手で動かし、チューブを穴に底まで入れる。入った姿勢の関節の読みが、その穴の
  正解になる（学習の答えに使う）。真上のカメラでは、差し込むときのチューブの中心も、チューブの下に隠れた
  穴の中心も見えない。底まで入れば、すき間（片側 1 mm）と 2 枚の板がチューブの位置と傾きを決めるので、
  目で中心を合わせるより確か。
  1. 腕がチューブを縦に持って、穴の手前で止まっている（scripts/pick_tube.py --rack --once --teach --run）
  2. 腕を手で持って軽く押すと、腕（1〜5）のトルクが切れる。グリッパは閉じたまま（チューブは持ったまま）
  3. チューブを穴の真上に持っていき、押し込まずに下ろす。すっと入って底に着いたら、3 つ数える間止める。
     押し込むと、爪の中でチューブが回って、正解がずれる。どの穴でもよい（カメラで読んだ穴から 18 mm 以内）
  4. 別の穴も教えるなら、上の板より上まで抜いてから、同じように入れる。同じ穴にもう一度入れてもよい
  5. 終わったら、チューブの先を上の板より 8 cm 以上上げて、2 秒止める。腕のトルクが入ってから、手首が
     2 回小さくひねる。それまで腕から手を離さない。グリッパは開けない（チューブが落ちる）。
     6 分たっても終わらなければ、その姿勢でトルクを入れる（ひねらない）
  入れる途中で止まっても構わない。穴の中（上の板より下）で止まった所をすべて残し、その回でいちばん低い所を
  正解にする（底に着くと、それより下がらない）。穴の中かどうかは、上の板の上面の高さ（机から 55 mm。
  pick_tube.plate_top。差し込む計画と同じ基準）と比べて決める。
  手で全関節を動かすと、チューブを真下に下ろせず、入れる途中で傾く（2026-10-22 の観察）。

持ったチューブを上から落とす（--drop）
  2 までは --tube と同じ。チューブを穴の真上に合わせて 3 秒止めると、爪を一気に開いて落とす（キーボードに
  触れないので、止まったことを合図にする。迷って一瞬止まっただけで開かないよう、教えるときより長くする）。
  落としてよいのは、軸が穴から 18 mm 以内で、チューブの先が上の板の上面の 40 mm 下〜30 mm 上のとき。
  落としたあとも腕を持ったまま、高く上げて 3 秒止めると、腕のトルクが入り、手首が 2 回小さくひねる
  （穴の近くで手を離さない）。爪の近くに指を置かない（動く爪が 2 cm ほど振れる）。

読んだ点は data/raw/teach_日付.csv（爪の先）、data/raw/teach_tube_日付.csv（チューブ）、
data/raw/drop_tube_日付.csv（落とした所）に足す。止まったかの判定をあとでやり直せるように、読んだ関節の値は
すべて data/raw/teach_stream_日付_時刻.csv にも残す。

    ~/so101-venv/bin/python scripts/teach_holes.py           爪の先で、角の穴を教える
    ~/so101-venv/bin/python scripts/teach_holes.py --tube    持ったチューブで、近くの穴を教える
    ~/so101-venv/bin/python scripts/teach_holes.py --drop    持ったチューブを、穴の真上から落とす
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from teach_point import FIELDS, jaw_tip  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CORNERS = {"穴1": 0, "穴5": 4, "穴21": 20, "穴25": 24}  # rack_layout の番号（0 始まり）
# カメラで読んだ穴からこの内なら、その穴とみなす（隣の穴は 36 mm 先。カメラは 10 mm ほど外れうる）
NEAR_MM = 18.0
HEIGHT_MM = (30.0, 90.0)  # 穴に当てたとみなす爪の先の高さ（上の板の上面は 55 mm）
END_HEIGHT_MM = 150.0  # これより高く上げて止めたら、終わり
STILL_COUNTS, STILL_S, RATE_HZ = 8, 1.5, 10.0  # 止まった：1.5 秒の間、どの関節も 8 カウント以内
# 押した判定：保持の P=32 は固く、手で軽く押しても旋回が 6 カウントしか動かなかった（2026-10-15）。
# 止まっている間の読みのゆれは 1〜2 カウント
LIMIT_S, PUSH_WAIT_S, PUSH_COUNTS = 360.0, 120.0, 4
GRIP_HELD, GRIP_TWITCH = 2023, 2200
# 持ったチューブで教えるとき（--tube）。高さは机からの値で、上の板の上面（pick_tube.plate_top）から測る
SEAT_BELOW_MM = 30.0  # チューブの先がこれより下なら、穴の中（底に着くと約 51 mm 下）
END_ABOVE_MM = 80.0  # チューブの先をこれより上げて止めたら、終わり（穴の手前で待つ所は約 48 mm 上）
GRIP_SLIP_COUNTS = 10  # トルクを切ったときからグリッパの読みがこれより変わったら、爪の中でチューブが動いた
WIGGLE_COUNTS = 30  # 終わりの合図に、手首をひねる量（2.6°）
TUBE_FIELDS = ("measured_at", "session", "visit", "hole", "chosen", *(f"raw{sid}" for sid in range(1, 7)),
               "grip_start", "axis_forward", "axis_left", "miss_mm", "tip_height", "below_plate_mm",
               "photo", "rack", "shift")
HOLD_SCRIPT = Path.home() / "hold.py"  # Pi の上で、トルクを入れ直すのに使う（scripts/hold.py の写し）
# 上から落とすとき（--drop）
DROP_STILL_S = 3.0  # 穴の真上でこれだけ止まったら、爪を開く。終わり（高く上げて止める）も同じ長さ
DROP_BAND_MM = (-40.0, 30.0)  # 落としてよい、チューブの先の高さ（上の板の上面から。負は穴の中）
DROP_OPEN = 2300  # 開く所（pick_tube.RACK_OPEN と同じ。爪の間が蓋より広くなり、蓋が爪に掛からない）
DROP_FIELDS = ("measured_at", "session", "hole", *(f"raw{sid}" for sid in range(1, 7)), "grip_start",
               "axis_forward", "axis_left", "miss_mm", "tip_height", "above_plate_mm", "photo_after",
               "rack", "shift")


class Teacher:
    """関節の読みを 1 回ずつ受け取り、止まった所で、記録する（"record"）か終わる（"end"）かを決める。"""

    def __init__(self, targets: dict[str, tuple[float, float]], tip):
        self.targets, self.tip = targets, tip
        self.window: deque = deque(maxlen=round(STILL_S * RATE_HZ))
        self.done: dict[str, tuple[float, float, float]] = {}

    def step(self, raw: dict[int, int]) -> tuple | None:
        self.window.append(raw)
        if len(self.window) < self.window.maxlen:
            return None
        spread = max(max(r[s] for r in self.window) - min(r[s] for r in self.window) for s in (1, 2, 3, 4, 5))
        if spread > STILL_COUNTS:
            return None
        mean = {s: round(sum(r[s] for r in self.window) / len(self.window)) for s in raw}
        self.window.clear()  # 同じ所で止まり続けても、次の判定まで 1.5 秒あける
        forward, left, height = self.tip(mean)
        if height >= END_HEIGHT_MM:
            return ("end", mean, (forward, left, height))
        if not HEIGHT_MM[0] <= height <= HEIGHT_MM[1]:
            return None
        for label, (hole_forward, hole_left) in self.targets.items():
            if label not in self.done and math.hypot(forward - hole_forward, left - hole_left) <= NEAR_MM:
                self.done[label] = (forward, left, height)
                return ("record", label, mean, (forward, left, height))
        return None


class TubeTeacher:
    """持ったチューブで教えるときの判定。関節の読みを 1 回ずつ受け取る。

    position(raw) は、上の板の高さでのチューブの軸の位置（前, 左）と、チューブの先の高さを返す
    （腕の座標 mm）。上の板より SEAT_BELOW_MM 下で止まった所を「穴の中で止まった」としてその回に足し、
    上の板より上に抜けたら（か、別の穴に入ったら）その回を締める。高く上げて止まったら、終わり。
    """

    def __init__(self, holes: dict[int, tuple[float, float]], plate: float, position):
        self.holes, self.plate, self.position = holes, plate, position
        self.window: deque = deque(maxlen=round(STILL_S * RATE_HZ))
        self.visit: list[dict] = []  # 今の回（穴に入れてから抜くまで）に止まった所
        self.finished: list[list[dict]] = []

    def step(self, raw: dict[int, int]) -> tuple | None:
        if self.visit and self.position(raw)[1] > self.plate:  # 上の板より上に抜けた
            self.finished.append(self.visit)
            self.visit = []
        self.window.append(raw)
        if len(self.window) < self.window.maxlen:
            return None
        spread = max(max(r[s] for r in self.window) - min(r[s] for r in self.window) for s in (1, 2, 3, 4, 5))
        if spread > STILL_COUNTS:
            return None
        mean = {s: round(sum(r[s] for r in self.window) / len(self.window)) for s in raw}
        self.window.clear()  # 同じ所で止まり続けても、次の判定まで 1.5 秒あける
        axis, tip = self.position(mean)
        if tip >= self.plate + END_ABOVE_MM:
            return ("end", mean, axis, tip)
        if tip > self.plate - SEAT_BELOW_MM or not self.holes:
            return None
        hole, miss = min(((index, math.hypot(axis[0] - x, axis[1] - y))
                          for index, (x, y) in self.holes.items()), key=lambda item: item[1])
        if miss > NEAR_MM:
            return None
        if self.visit and self.visit[0]["hole"] != hole:  # 腕の計算の高さのずれで、抜けたのを見落とした
            self.finished.append(self.visit)
            self.visit = []
        seat = {"hole": hole, "raw": mean, "axis": axis, "tip": tip, "miss": miss}
        self.visit.append(seat)
        return ("seat", seat)

    def take_finished(self) -> list[list[dict]]:
        """締めた回を返して、手元から消す。"""
        done, self.finished = self.finished, []
        return done

    def close(self) -> list[list[dict]]:
        """まだ締めていない回も締めて、締めた回をすべて返す。"""
        if self.visit:
            self.finished.append(self.visit)
            self.visit = []
        return self.take_finished()


class DropTeacher:
    """上から落とすときの判定。関節の読みを 1 回ずつ受け取る（position は TubeTeacher と同じ）。

    穴の真上（軸が穴から NEAR_MM 以内、先が上の板から DROP_BAND_MM の高さ）で DROP_STILL_S 止まったら、
    落とす（"drop"。1 回だけ）。高く上げて止まったら、終わり（"end"）。
    """

    def __init__(self, holes: dict[int, tuple[float, float]], plate: float, position):
        self.holes, self.plate, self.position = holes, plate, position
        self.window: deque = deque(maxlen=round(DROP_STILL_S * RATE_HZ))
        self.dropped = False

    def step(self, raw: dict[int, int]) -> tuple | None:
        self.window.append(raw)
        if len(self.window) < self.window.maxlen:
            return None
        spread = max(max(r[s] for r in self.window) - min(r[s] for r in self.window) for s in (1, 2, 3, 4, 5))
        if spread > STILL_COUNTS:
            return None
        mean = {s: round(sum(r[s] for r in self.window) / len(self.window)) for s in raw}
        self.window.clear()
        axis, tip = self.position(mean)
        if tip >= self.plate + END_ABOVE_MM:
            return ("end", mean, axis, tip)
        if self.dropped or not self.holes or not DROP_BAND_MM[0] <= tip - self.plate <= DROP_BAND_MM[1]:
            return None
        hole, miss = min(((index, math.hypot(axis[0] - x, axis[1] - y))
                          for index, (x, y) in self.holes.items()), key=lambda item: item[1])
        if miss > NEAR_MM:
            return None
        self.dropped = True
        return ("drop", {"hole": hole, "raw": mean, "axis": axis, "tip": tip, "miss": miss})


def tube_position(raw: dict[int, int], model, data, shift: float,
                  plate: float) -> tuple[tuple[float, float], float]:
    """持ったチューブの、上の板の高さでの軸の位置（前, 左）と、チューブの先の高さ（腕の座標 mm）。

    チューブは、つかんだ所で爪にまっすぐ持たれているとする（pick_tube.held_from_raw と同じ）。
    shift は、つかんだ所の、真ん中から蓋の側へのずれ[mm]。
    """
    from pick_tube import _grip_from_tip, held_from_raw

    up, held = held_from_raw(raw, model, data)
    tip = held - up * _grip_from_tip(shift)
    crossing = held + up * ((plate - held[2]) / up[2])
    return (float(crossing[0]), float(crossing[1])), float(tip[2])


def corner_targets() -> dict[str, tuple[float, float]]:
    latest = sorted((ROOT / "data" / "raw").glob("rack_[0-9]*.json"))[-1]  # rack_pitch_*.json は除く
    rack = json.loads(latest.read_text(encoding="utf-8"))
    return {label: tuple(rack["holes"][index]) for label, index in CORNERS.items()}


def save(label: str, raw: dict[int, int], tip: tuple[float, float, float]) -> Path:
    now = datetime.now()
    path = ROOT / "data" / "raw" / f"teach_{now:%Y%m%d}.csv"
    fresh = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if fresh:
            writer.writeheader()
        writer.writerow({"measured_at": now.isoformat(timespec="seconds"), "label": label,
                         **{f"raw{sid}": raw.get(sid, "") for sid in range(1, 7)},
                         **{key: round(value, 1) for key, value in zip(("forward", "left", "height"), tip,
                                                                     strict=True)}})
    return path


def save_visit(visit: list[dict], session: str, number: int, grip_start: int, rack: dict,
               shift: float) -> tuple[Path, dict]:
    """教えた 1 回（穴に入れてから抜くまで）に止まった所を、すべて data/raw/teach_tube_日付.csv に足す。

    いちばん低く止まった所に chosen=1 を付け、それを返す。hole は 1 始まり（pick_tube.py の --hole と同じ）。
    """
    chosen = min(visit, key=lambda seat: seat["tip"])
    plate = _plate()
    path = ROOT / "data" / "raw" / f"teach_tube_{datetime.now():%Y%m%d}.csv"
    fresh = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TUBE_FIELDS)
        if fresh:
            writer.writeheader()
        for seat in visit:
            writer.writerow({"measured_at": seat.get("at", ""), "session": session, "visit": number,
                             "hole": seat["hole"] + 1, "chosen": int(seat is chosen),
                             **{f"raw{sid}": seat["raw"].get(sid, "") for sid in range(1, 7)},
                             "grip_start": grip_start, "axis_forward": round(seat["axis"][0], 1),
                             "axis_left": round(seat["axis"][1], 1), "miss_mm": round(seat["miss"], 1),
                             "tip_height": round(seat["tip"], 1),
                             "below_plate_mm": round(plate - seat["tip"], 1), "photo": seat.get("photo", ""),
                             "rack": Path(rack.get("path", "")).name, "shift": shift})
    return path, chosen


def save_drop(seat: dict, session: str, grip_start: int, rack: dict, shift: float) -> Path:
    """落とした所を data/raw/drop_tube_日付.csv に 1 行足す。hole は 1 始まり。"""
    plate = _plate()
    path = ROOT / "data" / "raw" / f"drop_tube_{datetime.now():%Y%m%d}.csv"
    fresh = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DROP_FIELDS)
        if fresh:
            writer.writeheader()
        writer.writerow({"measured_at": seat.get("at", ""), "session": session, "hole": seat["hole"] + 1,
                         **{f"raw{sid}": seat["raw"].get(sid, "") for sid in range(1, 7)},
                         "grip_start": grip_start, "axis_forward": round(seat["axis"][0], 1),
                         "axis_left": round(seat["axis"][1], 1), "miss_mm": round(seat["miss"], 1),
                         "tip_height": round(seat["tip"], 1), "above_plate_mm": round(seat["tip"] - plate, 1),
                         "photo_after": seat.get("photo_after", ""), "rack": Path(rack.get("path", "")).name,
                         "shift": shift})
    return path


def _open_fast(packet, port) -> None:
    """爪を一気に開く（DROP_OPEN へ、加速度と速さの上限を上げて）。ゆっくり開くと、離れかけの爪の摩擦で
    チューブが傾く。開き終わったら、加速度と速さを元に戻す。"""
    acceleration, _, _ = packet.read1ByteTxRx(port, 6, 41)
    speed, _, _ = packet.read2ByteTxRx(port, 6, 46)
    packet.write1ByteTxRx(port, 6, 41, 254)
    packet.write2ByteTxRx(port, 6, 46, 1000)  # 1:345 の最高速度（約 650 カウント/秒）で頭打ちになる
    packet.write2ByteTxRx(port, 6, 42, DROP_OPEN)
    time.sleep(0.6)
    packet.write1ByteTxRx(port, 6, 41, acceleration)
    packet.write2ByteTxRx(port, 6, 46, speed)


def _connect():
    import scservo_sdk as scs

    port = scs.PortHandler(sorted(glob.glob("/dev/ttyACM*"))[0])
    port.openPort()
    port.setBaudRate(1_000_000)
    return scs, port, scs.PacketHandler(0)


def _reader(scs, port, packet):
    def read_all() -> dict[int, int] | None:
        values = {}
        for sid in range(1, 7):
            value, comm, _ = packet.read2ByteTxRx(port, sid, 56)
            if comm != scs.COMM_SUCCESS:
                return None
            values[sid] = value
        return values

    return read_all


def _wait_for_push(read_all) -> bool:
    """腕が手で押されるまで待つ（0.3 秒続けて、どれかの関節が PUSH_COUNTS 以上動いた）。

    PUSH_WAIT_S 秒のうちに押されなければ False。
    """
    print("腕を手で持って、軽く押してください（押されたら、腕のトルクを切ります）", flush=True)
    start, pushed, waited = None, 0, time.monotonic()
    while pushed < 3:  # 0.3 秒続けて押されていたら
        if time.monotonic() - waited > PUSH_WAIT_S:
            return False
        time.sleep(1.0 / RATE_HZ)
        raw = read_all()
        if raw is None:
            continue
        start = start or raw
        moved = max(abs(raw[sid] - start[sid]) for sid in (1, 2, 3, 4))
        pushed = pushed + 1 if moved >= PUSH_COUNTS else 0
    return True


def _arm_torque_off(packet, port) -> None:
    """腕（1〜5）のトルクを切る。グリッパ（6）は、閉じたまま保つ。"""
    for sid in (1, 2, 3, 4, 5):
        packet.write1ByteTxRx(port, sid, 40, 0)


def _open_stream():
    path = ROOT / "data" / "raw" / f"teach_stream_{datetime.now():%Y%m%d_%H%M}.csv"
    handle = path.open("w", newline="", encoding="utf-8")
    writer = csv.writer(handle)
    writer.writerow(["t", *(f"raw{sid}" for sid in range(1, 7))])
    return path, handle, writer


def _hold(*options: str) -> str:
    held = subprocess.run([sys.executable, str(HOLD_SCRIPT), *options], capture_output=True, text=True)
    return held.stdout.strip() or held.stderr.strip()


def _plate() -> float:
    """上の板の上面の高さ（机から）。差し込む計画と同じ基準（pick_tube.plate_top）。"""
    from pick_tube import plate_top

    return plate_top()


def check_ready_for_tube(rack: dict) -> None:
    """持ったチューブで教えられるかを、腕を動かす前に確かめる。だめなら止まる。

    Pi の ~/hold.py が --keep-gripper を知っていること。古い hold.py はこの指定を黙って無視し、グリッパの
    目標を今の位置に書き換える。チューブを握っているときは目標（2020）と今の位置（2130 前後）の差が
    80 カウントを超えるので、書き換わって握る力が抜け、チューブが落ちる（2026-10-21 の 12 番の記録の値）。
    """
    known = HOLD_SCRIPT.exists() and "--keep-gripper" in HOLD_SCRIPT.read_text(encoding="utf-8")
    if not known:
        raise SystemExit(f"{HOLD_SCRIPT} が --keep-gripper を知りません（古い写しです）。"
                         "scripts/hold.py を写してから、もう一度始めてください")


def _snap(snap) -> str:
    """真上から撮る。撮れなくても止まらない（腕のトルクが切れている間に、このスクリプトを終わらせない）。"""
    if snap is None:
        return ""
    try:
        return snap()
    except (Exception, SystemExit) as error:
        print(f"写真を撮れませんでした（{error}）。教えるのは続けます", flush=True)
        return ""


def _wiggle(times: int = 2) -> None:
    """腕のトルクが入ったことを、手首を小さくひねって知らせる。グリッパは開けない（持ったチューブが落ちる）。

    手首のひねり（5）を、保持している目標から WIGGLE_COUNTS だけ往復させ、目標に戻して終わる。
    可動範囲の端に近くて往復できないときは、ひねらない。
    """
    from safe_move import MARGIN, RANGES

    scs, port, packet = _connect()
    try:
        goal, comm, _ = packet.read2ByteTxRx(port, 5, 42)
        low, high = RANGES["5"]["min"] + MARGIN, RANGES["5"]["max"] - MARGIN
        if comm != scs.COMM_SUCCESS or not low <= goal + WIGGLE_COUNTS <= high:
            return
        for _ in range(times):
            for target in (goal + WIGGLE_COUNTS, goal):
                packet.write2ByteTxRx(port, 5, 42, target)
                time.sleep(0.4)
    finally:
        port.closePort()


def teach_corners() -> None:
    """爪の先で、角の穴を教える（既定）。"""
    from repeatability import _scene

    model, data = _scene()
    teacher = Teacher(corner_targets(), lambda raw: jaw_tip(raw, model, data))
    scs, port, packet = _connect()
    read_all = _reader(scs, port, packet)

    def twitch(times: int) -> None:
        packet.write1ByteTxRx(port, 6, 41, 100)  # 速く開け閉めしないと、0.4 秒では開き切らず、見えない
        packet.write2ByteTxRx(port, 6, 46, 1000)
        for _ in range(times):
            packet.write2ByteTxRx(port, 6, 42, GRIP_TWITCH)
            time.sleep(0.4)
            packet.write2ByteTxRx(port, 6, 42, GRIP_HELD)
            time.sleep(0.5)

    if not _wait_for_push(read_all):
        port.closePort()
        print(f"{PUSH_WAIT_S:.0f} 秒、押されなかったので、トルクは入れたまま終わります", flush=True)
        return
    _arm_torque_off(packet, port)
    print("押されたので、腕のトルクを切りました", flush=True)
    stream_path, stream, writer = _open_stream()
    began = time.monotonic()
    try:
        while time.monotonic() - began < LIMIT_S:
            time.sleep(1.0 / RATE_HZ)
            raw = read_all()
            if raw is None:
                continue
            writer.writerow([round(time.monotonic() - began, 2), *(raw[sid] for sid in range(1, 7))])
            action = teacher.step(raw)
            if action is None:
                continue
            if action[0] == "end":
                print(f"終わりの合図（爪の先の高さ {action[2][2]:.0f} mm）", flush=True)
                twitch(2)  # 高く上げた所でだけ開く（穴の所で開くと、動く爪が板に当たる）
                break
            _, label, mean, tip = action
            path = save(label, mean, tip)
            print(f"{label}：爪の先 前 {tip[0]:.1f} 左 {tip[1]:.1f} mm、高さ {tip[2]:.1f} mm。"
                  f"書きました: {path}", flush=True)
        else:
            print("6 分たったので、今の姿勢でトルクを入れます（どこにいるか分からないので、開かない）",
                  flush=True)
    finally:
        stream.close()
        port.closePort()
        print(f"書きました: {stream_path}", flush=True)
        print("トルクを入れました：" + _hold(), flush=True)
    print(f"読んだ穴：{', '.join(teacher.done) or 'なし'}", flush=True)


def teach_tube(rack: dict, shift: float, snap=None) -> list[dict]:
    """持ったチューブで、近くの穴を教える（--tube）。教えた回ごとの正解（いちばん低く止まった所）を返す。

    rack は棚の記録（pick_tube.rack_state() の形）。腕の座標の穴の位置と上の板の高さを使う。立っている穴
    （filled）は教えない。snap は、穴の中で止まったときに真上から撮る関数（写真の名前を返す）。
    腕のトルクを戻すときは、グリッパに触らない（hold.py --keep-gripper。握る力が抜けると、チューブが落ちる）。
    """
    from repeatability import _scene

    check_ready_for_tube(rack)
    model, data = _scene()
    plate = _plate()
    holes = {index: (float(hole[0]), float(hole[1])) for index, hole in enumerate(rack["holes"])
             if index not in rack.get("filled", [])}
    teacher = TubeTeacher(holes, plate, lambda raw: tube_position(raw, model, data, shift, plate))
    scs, port, packet = _connect()
    read_all = _reader(scs, port, packet)
    if not _wait_for_push(read_all):
        port.closePort()
        print(f"{PUSH_WAIT_S:.0f} 秒、押されなかったので、トルクは入れたまま終わります", flush=True)
        return []
    first = next((raw for raw in (read_all() for _ in range(20)) if raw is not None), None)
    if first is None:
        port.closePort()
        raise SystemExit("関節を読めないので、トルクは入れたまま終わります")
    grip_start = first[6]
    _arm_torque_off(packet, port)
    print(f"押されたので、腕のトルクを切りました（グリッパは閉じたまま。読み {grip_start}）", flush=True)
    session = f"{datetime.now():%H%M%S}"
    stream_path, stream, writer = _open_stream()
    labels: list[dict] = []
    ended = False

    def close_visits(visits: list[list[dict]]) -> None:
        for visit in visits:
            path, chosen = save_visit(visit, session, len(labels) + 1, grip_start, rack, shift)
            labels.append(chosen)
            print(f"{len(labels)} 回目の正解：{chosen['hole'] + 1} 番、"
                  f"先は上の板の {plate - chosen['tip']:.0f} mm 下"
                  f"（穴の中で {len(visit)} 回止まったうち、いちばん低い所）。書きました: {path}", flush=True)

    began = time.monotonic()
    try:
        while time.monotonic() - began < LIMIT_S:
            time.sleep(1.0 / RATE_HZ)
            raw = read_all()
            if raw is None:
                continue
            writer.writerow([round(time.monotonic() - began, 2), *(raw[sid] for sid in range(1, 7))])
            action = teacher.step(raw)
            close_visits(teacher.take_finished())
            if action is None:
                continue
            if action[0] == "end":
                print(f"終わりの合図（チューブの先は上の板の {action[3] - plate:.0f} mm 上）", flush=True)
                ended = True
                break
            seat = action[1]
            seat["at"] = datetime.now().isoformat(timespec="seconds")
            seat["photo"] = _snap(snap)
            slip = seat["raw"][6] - grip_start
            note = (f"。グリッパの読みが {slip:+d} 変わった（チューブが爪の中で動いたかもしれない）"
                    if abs(slip) > GRIP_SLIP_COUNTS else "")
            print(f"{seat['hole'] + 1} 番の穴の中で止まった：先は上の板の {plate - seat['tip']:.0f} mm 下、"
                  f"板の高さで、カメラで読んだ穴から {seat['miss']:.1f} mm{note}", flush=True)
        else:
            print("6 分たったので、今の姿勢でトルクを入れます（ひねらない）", flush=True)
    finally:
        close_visits(teacher.close())
        stream.close()
        port.closePort()
        print(f"書きました: {stream_path}", flush=True)
        print("腕のトルクを入れました：" + _hold("--keep-gripper"), flush=True)
    if ended:
        _wiggle()
    print("教えた回：" + ("、".join(f"{seat['hole'] + 1} 番" for seat in labels) or "なし"), flush=True)
    return labels


def drop_tube(rack: dict, shift: float, snap=None) -> dict | None:
    """持ったチューブを、人が穴の真上に合わせ、そこから爪を一気に開いて落とす（--drop）。落とした所を返す
    （落とさなかったら None）。

    腕のトルクを戻すのは、落としたあと人が高く上げて止めたとき（か、6 分たったとき）。グリッパには触らない
    （hold.py --keep-gripper。落とす前に終わったときは、チューブを持ったまま）。終わったら真上から 1 枚撮る。
    """
    from repeatability import _scene

    check_ready_for_tube(rack)
    model, data = _scene()
    plate = _plate()
    holes = {index: (float(hole[0]), float(hole[1])) for index, hole in enumerate(rack["holes"])
             if index not in rack.get("filled", [])}
    teacher = DropTeacher(holes, plate, lambda raw: tube_position(raw, model, data, shift, plate))
    scs, port, packet = _connect()
    read_all = _reader(scs, port, packet)
    if not _wait_for_push(read_all):
        port.closePort()
        print(f"{PUSH_WAIT_S:.0f} 秒、押されなかったので、トルクは入れたまま終わります", flush=True)
        return None
    first = next((raw for raw in (read_all() for _ in range(20)) if raw is not None), None)
    if first is None:
        port.closePort()
        raise SystemExit("関節を読めないので、トルクは入れたまま終わります")
    grip_start = first[6]
    _arm_torque_off(packet, port)
    print(f"押されたので、腕のトルクを切りました（グリッパは閉じたまま。読み {grip_start}）。"
          f"穴の真上に合わせて {DROP_STILL_S:.0f} 秒止めると、爪を開いて落とします", flush=True)
    session = f"{datetime.now():%H%M%S}"
    stream_path, stream, writer = _open_stream()
    dropped, ended = None, False
    began = time.monotonic()
    try:
        while time.monotonic() - began < LIMIT_S:
            time.sleep(1.0 / RATE_HZ)
            raw = read_all()
            if raw is None:
                continue
            writer.writerow([round(time.monotonic() - began, 2), *(raw[sid] for sid in range(1, 7))])
            action = teacher.step(raw)
            if action is None:
                continue
            if action[0] == "end":
                print(f"終わりの合図（チューブの先にあたる所は上の板の {action[3] - plate:.0f} mm 上）",
                      flush=True)
                ended = True
                break
            dropped = action[1]
            _open_fast(packet, port)
            dropped["at"] = datetime.now().isoformat(timespec="seconds")
            print(f"{dropped['hole'] + 1} 番の真上で爪を開きました："
                  f"先は上の板の {dropped['tip'] - plate:+.0f} mm、"
                  f"板の高さで、カメラで読んだ穴から {dropped['miss']:.1f} mm。腕を持ったまま高く上げて、"
                  f"{DROP_STILL_S:.0f} 秒止めてください", flush=True)
        else:
            print("6 分たったので、今の姿勢でトルクを入れます（ひねらない）", flush=True)
    finally:
        stream.close()
        port.closePort()
        print(f"書きました: {stream_path}", flush=True)
        print("腕のトルクを入れました：" + _hold("--keep-gripper"), flush=True)
    if ended:
        _wiggle()
    if dropped is not None:
        dropped["photo_after"] = _snap(snap)
        print(f"書きました: {save_drop(dropped, session, grip_start, rack, shift)}", flush=True)
    else:
        print("落としませんでした（チューブは持ったまま）", flush=True)
    return dropped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tube", action="store_true", help="持ったチューブを、穴に底まで入れて教える")
    parser.add_argument("--drop", action="store_true", help="持ったチューブを、穴の真上から落とす")
    parser.add_argument("--shift", type=float, default=20.0, metavar="mm",
                        help="--tube：つかんだ所の、真ん中から蓋の側へのずれ"
                             "（棚へ持っていく持ち方は 20 か 30）")
    parser.add_argument("--no-photo", action="store_true", help="--tube：穴の中で止まっても、写真を撮らない")
    args = parser.parse_args()
    if not (args.tube or args.drop):
        teach_corners()
        return
    from camera_align import capture
    from pick_tube import rack_state, save_look

    if args.drop:
        after = None if args.no_photo else (lambda: save_look(capture(), "drop_after"))
        drop_tube(rack_state(), args.shift, after)
        return
    snap = None if args.no_photo else (lambda: save_look(capture(), "teach_seat"))
    teach_tube(rack_state(), args.shift, snap)


if __name__ == "__main__":
    main()
