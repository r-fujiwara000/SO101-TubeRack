"""持ったチューブを、爪の向きを保ったまま、キーで少しずつ動かす（ティーチングペンダントの直交ジョグ）。
Pi の上で動かす。

なぜ：腕のトルクを切って手で動かすと、腕がだらりとして、チューブを真下に下ろせず、爪の向きも保てない
（2026-10-22 の観察）。ここでは腕のトルクを入れたまま、工具の傾きとひねりを計画の値に固定し、
チューブの位置と高さだけを動かす。正解（穴に入った姿勢）を残すのにも、上から落とすのにも使う。

使い方（キーを押すので、自分の端末で動かす）
    ssh -t pi 'cd ~/so101-metrology && ~/so101-venv/bin/python scripts/pick_tube.py \
               --rack --once --jog --hole 14 --run'
        皿のチューブを拾って穴の手前まで運び、そこからジョグになる
    ssh -t pi 'cd ~/so101-metrology && ~/so101-venv/bin/python scripts/jog.py'
        穴の手前まで運んで止まった所の計画（~/so101-looks/jog_context.json）から、ジョグだけを始め直す
    ssh -t pi 'cd ~/so101-metrology && ~/so101-venv/bin/python scripts/jog.py --pad-test'
        コントローラーの練習。押したボタンが何のキーになったかと、スティックの速さを出すだけ（腕は動かない）
    ssh -t pi 'cd ~/so101-metrology && ~/so101-venv/bin/python scripts/jog.py --pad'
        キーの代わりに、Pi に USB でつないだ PS4 か PS5 のコントローラーで動かす（PAD_BUTTONS。机のそばで、
        チューブを見ながら動かせる）。ボタンは下のキーに読み替える。左スティックで前後・左右、右スティックの
        上下で上げ下げを、倒した量に比例した速さで続けて動かす（離すと止まり、止まった所で合わせ直す）。
        穴の中で遅くしたり、当たったら止めたりはしない（見ている人が操作で決める）

キー
    w / s   前 / 後（腕の座標の「前」。腕から遠ざかる向き）
    a / d   左 / 右
    r / f   上 / 下（チューブの先の高さ）
    1 2 3   1 回に動かす量：5 mm / 1 mm / 0.5 mm（始めは 1 mm）
    i / k   工具の傾きを 0.5° ずつ変える（チューブが前後に傾く）。使わなければ、向きは計画のまま固定
    j / l   手首のひねりを 0.5° ずつ変える（チューブが左右に傾く）。どちらも計画の向きから 10° まで
    m       今の姿勢を正解として残す（data/raw/jog_tube_日付.csv。真上から 1 枚撮る）。続けて、そのときの
            状態を 1〜4 で選ぶ（LABELS。ほかのキーなら取り消し）。選んだ状態は同じ行の label に残る
    o → y   爪を一気に開いて落とす（o のあとの y で確定。ほかのキーなら取り消し）
    q       終わる（腕は、その姿勢のまま保持）

動かす仕組み：scripts/probe_rack.py の部品（TouchProbe、ProbeArm）で、逆運動学の狙いを出し、最後の指令から
補間して動く。指令には、本番の流れと同じ式で、重さの先回りの補正と、関節ごとに動く向きの摩擦の半分を足す
（compensated）。P は本番の流れと同じ値にする。止まったあとに関節を狙いへ足し直すことはしない（操作して
いないのに腕が動いて見え、1 歩に 0.6〜2 秒かかっていた。記録に残すのは実際の関節の読みなので、足し直しは
データに要らない。2026-11-09）。動く前に、その姿勢に届くか、関節が範囲の端から 100 カウント以上
内側かを確かめる。チューブの先は、上の板の 52 mm 下（底まで入った所のすぐ下）より下げない。
穴の中（先が上の板より下）では、横には 1 mm ずつしか動かさない（棚を押さないように）。
表示は、いちばん近い穴の番号と、先の高さ（上の板から）。カメラで読んだ穴の中心とのずれ（前、左）は、
正解を残すときは出さない（人がその数字に合わせると、正解がカメラの読みに引っ張られる）。調べるときだけ
--show-offset で出す。どちらでも、記録には残す（offset_shown に、出したかどうか）。
"""

from __future__ import annotations

import csv
import json
import math
import select
import struct
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = Path.home() / "so101-looks" / "jog_context.json"  # 穴の手前まで運んだ所の計画（pick_tube.py --jog）
STEPS_MM = {"1": 5.0, "2": 1.0, "3": 0.5}
MOVES = {"w": (1.0, 0.0, 0.0), "s": (-1.0, 0.0, 0.0), "a": (0.0, 1.0, 0.0), "d": (0.0, -1.0, 0.0),
         "r": (0.0, 0.0, 1.0), "f": (0.0, 0.0, -1.0)}
FLOOR_BELOW_MM = 52.0  # チューブの先を、上の板の上面からこれより下げない（底まで入ると約 51 mm 下）
# 爪の下の縁も、上の板から JAW_CLEAR_MM 以上離す。爪の下の縁は、つかんだ所から JAW_HALF_MM 下
# （爪の幅 27 mm の半分）。真ん中をつかんだ（ずらし 0）チューブを底まで下げると、爪の下の縁が板に
# ほぼ着く（2026-10-14 の計算で余裕 0.5 mm）
JAW_HALF_MM, JAW_CLEAR_MM = 13.5, 5.0
CEILING_ABOVE_MM = 120.0  # これより上げない
IN_HOLE_STEP_MM = 1.0  # 穴の中では、横にこれより大きく動かさない
# 向きを直すキー：つかんだときにチューブが爪の中で回っていると（2026-10-22 は +6.4°）、爪を計画の向きに
# 保ってもチューブはまっすぐ立たない。目で見て、まっすぐになるように直す
TILTS = {"i": ("pitch", 0.5), "k": ("pitch", -0.5), "l": ("roll", 0.5), "j": ("roll", -0.5)}
TILT_LIMIT_DEG = 10.0
# 計画の穴の位置（ずらし 0）から、工具の先端をこれより外へは動かさない（外にいるときは、戻る向きにだけ
# 動かす）。
# 2026-11-09、腕を伸ばしきった所（旋回軸から約 40 cm）で、肩が重さを支えきれず、どのキーでも同じ向きに
# 動いた（見立て。負荷は読んでいない）
JOG_REACH_MM = 40.0
# 残した正解の位置へ行くとき（g、コントローラーは PS）の速さ[mm/s]（横、上げ下げ）と、横に動く高さの下限
# （チューブの先が上の板からこれだけ上。穴の中で横に動かさない）
GO_MM_S, GO_RISE_MM_S, GO_ABOVE_MM = 10.0, 5.0, 5.0
# m で残すときの状態。あとから見て、どの行を正解として使えるかが分かるように、記録と同じ行に残す
# （2026-10-30 の記録は状態を残しておらず、別の表 data/raw/jog_tube_20261030_labels.csv で補った）
LABELS = {"1": "板の上で真上", "2": "放す深さで真上", "3": "座った（持ったまま）", "4": "そのほか"}
# 落としたあとに、見た結果を 1〜4 で選んで同じ行に残す（scripts/record_outcome.py と同じ 4 つの言葉）
OUTCOMES = {"1": "seated", "2": "tilted", "3": "fell", "4": "outside"}
OUTCOME_NAMES = {"seated": "座ってまっすぐ立った", "tilted": "傾いて止まった", "fell": "倒れた",
                 "outside": "穴の外に落ちた"}
# これより前に残した正解は使わない。2026-11-10 の夜に爪を直し、爪の中でのチューブの位置が変わった
# （docs/decisions.md）
TAUGHT_SINCE = "2026-11-10T21:00:00"
# PS4 か PS5 のコントローラー（--pad）。Linux の joystick の並び（hid-playstation：ボタン 0 × 1 ○ 2 △ 3 □
# 4 L1 5 R1 6 L2 7 R2 8 SHARE（PS5 は CREATE） 9 OPTIONS 10 PS 11 L3 12 R3、軸 3/4 右スティック、
# 6/7 十字キー）を、キー 1 文字に読み替える。並びは PS4 と PS5 で同じ（2026-11-09 に Pi で読んで確かめた）。
# 十字キーは 1 歩ずつ、△ ×で 1 歩ずつ上下、○で残す、□で終わる。R2/R1/L1 は 1 歩の量 5/1/0.5 mm（残すときの
# 状態を選ぶ間は 1/2/3、R3 は 4）。落とすのは SHARE（o）のあと OPTIONS（y）。L2 を押しながら十字キーで傾き
# （i k j l）。L3 で十字キーと左スティックの向きを 90° 回す。左スティック（軸 0/1）で前後・左右、
# 右スティックの上下（軸 4）で上げ下げを、続けて動かす
PAD_NAMES = ("Sony Interactive Entertainment Wireless Controller",  # PS4（DualShock 4）
             "Sony Interactive Entertainment DualSense Wireless Controller")  # PS5（DualSense）
PAD_BUTTONS = {0: "f", 1: "m", 2: "r", 3: "q", 4: "3", 5: "2", 7: "1", 8: "o", 9: "y", 10: "g", 12: "4"}
PAD_VIEW_BUTTON, PAD_TILT_BUTTON, PAD_DPAD_AXES = 11, 6, (6, 7)
PAD_TILTS = ("i", "l", "k", "j")  # L2 を押しながらの十字キーの上・右・下・左
PAD_SIDE_AXIS, PAD_AHEAD_AXIS, PAD_RISE_AXIS = 0, 1, 4
PAD_TOP_MM_S, PAD_TOP_RISE_MM_S = 10.0, 5.0  # スティックをいっぱいに倒したときの速さ（横、上下）[mm/s]
PAD_DEAD = 0.25  # スティックの真ん中のあそび（いっぱいに倒した量に対する割合）。そこから先は 2 乗で速くする
PAD_STEP_S = 0.1  # 続けて動かすとき、1 回に流す時間[秒]（この間に、速さ × 時間 だけ進める）
# これより遅い速さは、止まっているとみなす[mm/s]。スティックは離しても、真ん中のあそびの縁に残ることがあり
# （2026-11-04 の練習で、離したあとに 0.05 mm/s ほどの速さが出たり消えたりした）、そのままだとごく遅く動き
# 続けたり、止まって合わせ直すのを繰り返したりする
PAD_MIN_MM_S = 0.2
STEP_S = 0.15  # 1 歩（十字キー・△ ×・傾き）を動かす時間[秒]。止まるのを待って、足し直しはしない
KEY_VECTORS = {"w": (1.0, 0.0), "s": (-1.0, 0.0), "a": (0.0, 1.0), "d": (0.0, -1.0)}  # 腕の座標の前、左
# 十字キーの上・右・下・左を、腕の座標のどのキーにするか（向き 0：腕の後ろに立ち、腕と同じ向きを見る）。
# 向き 1〜3 は 90° ずつ回したもの。腕の向かいに立つなら 2
PAD_VIEWS = ("wdsa", "awds", "sawd", "dsaw")
PAD_HELD_KEYS = "wasdrf"  # 押し続けると、1 歩ずつ続けて動くもの
PAD_REPEAT_S, PAD_REPEAT_EVERY_S = 0.35, 0.1  # 押し続けてから続け始めるまで、続けるときの間
FIELDS = ("measured_at", "session", "kind", "hole", *(f"raw{sid}" for sid in range(1, 7)),
          *(f"command{sid}" for sid in range(1, 6)), "axis_forward", "axis_left", "hole_forward",
          "hole_left", "miss_mm", "tip_height", "below_plate_mm", "offset_forward", "offset_left",
          "place_forward", "place_left", "pitch", "roll", "photo", "rack", "shift", "offset_shown", "label",
          "nearest_hole", *(f"before{sid}" for sid in range(1, 7)), "outcome")
HELP = ("キー：w/s 前/後、a/d 左/右、r/f 上/下、1/2/3 で 5/1/0.5 mm、i/k 前後の傾き、j/l 左右の傾き、"
        "m 正解として残す（続けて状態を 1〜4 で選ぶ）、g 残した正解の位置へ行く、o→y 爪を開いて落とす"
        "（続けて結果を 1〜4 で選ぶ）、q 終わる")


def leaves_reach(moved: np.ndarray, offset: np.ndarray) -> bool:
    """ずらしを offset から moved に変えると、計画の穴の位置から JOG_REACH_MM より外へ出ていくか（外にいて、
    さらに離れる向きも含む）。戻る向きなら False。"""
    far = float(np.linalg.norm(moved))
    return far > JOG_REACH_MM and far >= float(np.linalg.norm(offset))


def taught_row(hole: int, roll: float, folder: Path | None = None, rack: str | None = None,
               since: str = TAUGHT_SINCE) -> dict | None:
    """jog の記録（jog_tube_*.csv。日をまたいで全部）のうち、この穴（1 始まり）を「放す深さで真上」として
    残した、いちばん新しい行。なければ None。

    使わない行：since より前の行、ひねりが roll から 10° より違う行（反対のひねりで教えた行）、rack
    （棚の記録のファイルの名前）を渡したときは、別の置き方の棚で残した行（棚を置き直すと、同じ番号の穴は
    別の場所になる）。"""
    rows = []
    for path in sorted((folder or ROOT / "data" / "raw").glob("jog_tube_*.csv")):
        with path.open(encoding="utf-8") as handle:
            rows += [row for row in csv.DictReader(handle)
                     if row.get("kind") == "mark" and row.get("label") == LABELS["2"]
                     and row.get("hole") == str(hole) and abs(float(row["roll"]) - roll) < 10.0
                     and row.get("measured_at", "") >= since and (rack is None or row.get("rack") == rack)]
    return max(rows, key=lambda row: row["measured_at"]) if rows else None


def go_path(offset: np.ndarray, tip: float, goal: np.ndarray, goal_tip: float, plate: float,
            step_s: float = PAD_STEP_S) -> list[tuple[np.ndarray, float]]:
    """今の（ずらし, 先の高さ）から、残した正解の（ずらし, 先の高さ）へ行く途中の点（step_s ごと）。

    先が上の板の上 GO_ABOVE_MM より低ければ、まずそこまで上げ、その高さで横に動き、最後に正解の高さへ下ろす
    （穴の中で横に動かさない）。
    """
    def line(start: np.ndarray, start_tip: float, end: np.ndarray, end_tip: float, speed: float) -> list:
        count = max(1, math.ceil(max(float(np.linalg.norm(end - start)), abs(end_tip - start_tip))
                                 / (speed * step_s)))
        return [(start + (end - start) * k / count, start_tip + (end_tip - start_tip) * k / count)
                for k in range(1, count + 1)]

    offset, goal = np.asarray(offset, float), np.asarray(goal, float)
    cruise = max(tip, plate + GO_ABOVE_MM)
    points = line(offset, tip, offset, cruise, GO_RISE_MM_S) if cruise > tip else []
    points += line(offset, cruise, goal, cruise, GO_MM_S)
    return points + line(goal, cruise, goal, goal_tip, GO_RISE_MM_S)


def next_target(offset: np.ndarray, tip: float, key: str, step: float, plate: float,
                floor: float | None = None) -> tuple[np.ndarray, float, str] | None:
    """動かすキーなら（新しいずらし、新しい先の高さ、断り書き）。動かすキーでなければ None。

    先の高さは、下限 floor（なければ上の板から FLOOR_BELOW_MM 下）〜上の板から CEILING_ABOVE_MM 上に収める。
    穴の中（先が上の板より下）では、横の 1 回の量を IN_HOLE_STEP_MM までにする。
    """
    if key not in MOVES:
        return None
    forward, left, up = MOVES[key]
    note = ""
    lateral = step
    if (forward or left) and tip < plate and step > IN_HOLE_STEP_MM:
        lateral, note = IN_HOLE_STEP_MM, f"穴の中なので、横は {IN_HOLE_STEP_MM:g} mm だけ動かす"
    moved = offset + np.array([forward, left]) * lateral
    lowest = plate - FLOOR_BELOW_MM if floor is None else floor
    height = min(max(tip + up * step, lowest), plate + CEILING_ABOVE_MM)
    if up and height == tip:
        note = "これ以上は" + ("下げられない" if up < 0 else "上げられない")
    return moved, height, note


def nearest_hole(point: np.ndarray, holes: dict[int, tuple[float, float]]) -> tuple[int, np.ndarray]:
    """いちばん近い穴（0 始まりの番号）と、そこから見たチューブの軸の差（前, 左）。"""
    index = min(holes, key=lambda k: math.hypot(point[0] - holes[k][0], point[1] - holes[k][1]))
    return index, np.asarray(point[:2], float) - np.array(holes[index])


def describe(tip: float, point: np.ndarray, holes: dict[int, tuple[float, float]], plate: float,
             show_offset: bool = False) -> str:
    """表示の 1 行：いちばん近い穴の番号と、チューブの先の高さ（上の板から）。show_offset なら、カメラで読んだ
    穴の中心とのずれ（前、左）も出す。

    正解を残すときは、ずれを出さない。カメラで読んだ穴の位置そのものが確かめたい相手なので、人がその数字を
    0 に寄せて合わせると、正解がカメラの読みに引っ張られる（アンカリング）。合わせるのは目で見て行う。"""
    index, diff = nearest_hole(point, holes)
    height = tip - plate
    where = f"上の板の {height:.1f} mm 上" if height >= 0 else f"上の板の {-height:.1f} mm 下（穴の中）"
    if not show_offset:
        return f"{index + 1} 番の穴の近く、チューブの先は{where}"
    return (f"{index + 1} 番の穴から 前 {diff[0]:+.1f} 左 {diff[1]:+.1f} mm（{math.hypot(*diff):.1f} mm）、"
            f"チューブの先は{where}")


def read_key() -> str:
    """キーを 1 つ読む。端末でなければ（試しに流し込んだとき）1 文字ずつ読み、終わりなら q。"""
    if not sys.stdin.isatty():
        return sys.stdin.read(1) or "q"
    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def stick_speed(value: int, top: float) -> float:
    """スティックの値（-32767〜32767）を速さにする。真ん中のあそび（PAD_DEAD）の内は 0、そこから先は 2 乗。"""
    share = abs(value) / 32767
    if share <= PAD_DEAD:
        return 0.0
    return math.copysign(top * min(1.0, (share - PAD_DEAD) / (1 - PAD_DEAD)) ** 2, value)


class Pad:
    """コントローラーのボタンを、jog のキー 1 文字に読み替える（PAD_BUTTONS）。key() は、キーボードの
    read_key と同じように、次のキーを 1 つ返すまで待つ。

    十字キーと △ × は、押し続けていると、呼ばれるたびに（PAD_REPEAT_S 押し続けたあと）同じキーを返す。
    スティックを倒している間は "~"（velocity の速さで PAD_STEP_S だけ進める合図）、真ん中に戻したら 1 回だけ
    "."（止まって合わせ直す合図）を返す。jog は 1 回分を動かしてから次を読む。"""

    def __init__(self, stream):
        self.stream = stream
        self.view = 0
        self.held: dict[str, float] = {}  # 押し続けているキー → 押した時刻
        self.axes: dict[int, int] = {}
        self.tilting = False  # L2 を押している
        self.moving = False
        self.pending: list[str] = []

    def translate(self, kind: int, number: int, value: int, now: float) -> str:
        """joystick の出来事 1 つ（種類、番号、値）で状態を変え、返すキーがあれば返す（なければ ""）。"""
        if kind & 0x80:  # 開いたときの、今の状態の知らせ。動かさない
            return ""
        if kind == 1:  # ボタン
            if number == PAD_VIEW_BUTTON and value:
                self.view = (self.view + 1) % len(PAD_VIEWS)
                up, right, down, left = PAD_VIEWS[self.view]
                print(f"十字キーと左スティックの向き {self.view}：上 {up}、右 {right}、下 {down}、左 {left}"
                      "（w 前、s 後、a 左、d 右。腕の座標）", flush=True)
                return ""
            if number == PAD_TILT_BUTTON:
                self.tilting = bool(value)
                return ""
            key = PAD_BUTTONS.get(number, "")
            if key in PAD_HELD_KEYS:
                if value:
                    self.held[key] = now
                else:
                    self.held.pop(key, None)
            return key if value else ""
        if kind == 2 and number in PAD_DPAD_AXES:  # 十字キー：-32767 / 0 / 32767
            keys = PAD_TILTS if self.tilting else PAD_VIEWS[self.view]
            up, right, down, left = keys
            pair = (left, right) if number == PAD_DPAD_AXES[0] else (up, down)
            for key in "wasd":
                self.held.pop(key, None)
            if value == 0:
                return ""
            key = pair[0] if value < 0 else pair[1]
            if not self.tilting:
                self.held[key] = now
            return key
        if kind == 2 and number in (PAD_SIDE_AXIS, PAD_AHEAD_AXIS, PAD_RISE_AXIS):
            self.axes[number] = value
        return ""

    def velocity(self) -> tuple[float, float, float]:
        """スティックの今の倒し方での速さ（腕の座標の前、左、上）[mm/s]。左スティックの向きは十字キーと同じ。"""
        up, right = PAD_VIEWS[self.view][:2]
        ahead = stick_speed(-self.axes.get(PAD_AHEAD_AXIS, 0), PAD_TOP_MM_S)
        side = stick_speed(self.axes.get(PAD_SIDE_AXIS, 0), PAD_TOP_MM_S)
        flat = np.array(KEY_VECTORS[up]) * ahead + np.array(KEY_VECTORS[right]) * side
        rise = stick_speed(-self.axes.get(PAD_RISE_AXIS, 0), PAD_TOP_RISE_MM_S)
        return float(flat[0]), float(flat[1]), rise

    def deflected(self) -> bool:
        """スティックが、止まっているとみなす速さ（PAD_MIN_MM_S）より速く動かす所まで倒れているか。"""
        return max(abs(value) for value in self.velocity()) >= PAD_MIN_MM_S

    def key(self) -> str:
        while True:
            while select.select([self.stream], [], [], 0)[0]:  # たまっている出来事を、待たずに全部読む
                try:
                    event = self.stream.read(8)
                except OSError:
                    event = b""
                if len(event) < 8:
                    print("コントローラーが外れました。終わります（腕は、今の姿勢で保持します）", flush=True)
                    return "q"
                _, value, kind, number = struct.unpack("IhBB", event)
                key = self.translate(kind, number, value, time.monotonic())
                if key:
                    self.pending.append(key)
            if self.pending:
                return self.pending.pop(0)
            if self.deflected():
                self.moving = True
                return "~"
            if self.moving:
                self.moving = False
                return "."
            now = time.monotonic()
            due = [key for key, since in self.held.items() if now - since >= PAD_REPEAT_S]
            if due:
                timeout = PAD_REPEAT_EVERY_S
            elif self.held:
                timeout = PAD_REPEAT_S - (now - min(self.held.values()))
            else:
                timeout = None
            if not select.select([self.stream], [], [], timeout)[0] and due:
                return due[0]


def compensated(target: dict[int, int], previous: dict[int, int], heading: dict[int, int],
                gains: dict[int, int]) -> dict[int, int]:
    """逆運動学の狙い（生値）に、重さの先回りの補正と、動く向きの摩擦の半分を足した指令。

    式は本番の流れ（pick_place_run.dense_path の directional）と同じ。heading は関節ごとの、最後に動いた向き
    （+1 / −1）で、狙いが変わった関節は向きを更新し、変わらない関節は前の向きを引き継ぐ（止まっている間も、
    来た向きの摩擦の分を足したままにして、関節が戻らないようにする）。補正の量は、係数を当てはめた P=32 に
    対する 32/P 倍（gains は jog の間の P）。
    """
    from repeatability import FRICTION_BASE, FRICTION_GAIN, GRAVITY_GAIN, MEASURED_JOINTS, gravity_torque

    command = dict(target)
    for sid in MEASURED_JOINTS:
        if target[sid] != previous[sid]:
            heading[sid] = 1 if target[sid] > previous[sid] else -1
        torque = gravity_torque(target, sid)
        friction = heading.get(sid, 0) * (FRICTION_BASE + FRICTION_GAIN * abs(torque)) / 2
        command[sid] = target[sid] + round((-GRAVITY_GAIN * torque + friction) * 32 / gains.get(sid, 32))
    return command


def stream(probe, goal: dict[int, int], seconds: float) -> None:
    """最後の指令から goal へ、seconds かけて指令を流す（止まるのを待たない。続けて動かすとき）。"""
    start = dict(probe.goal)
    steps = max(1, round(seconds / 0.02))
    for k in range(1, steps + 1):
        probe.write({sid: round(start[sid] + (goal[sid] - start[sid]) * k / steps)
                     for sid in (1, 2, 3, 4, 5)})
        time.sleep(0.02)


def find_pad() -> Path:
    """PS4・PS5 のコントローラーの joystick（/dev/input/js*）。動きのセンサーやタッチパッドの方では
    ないもの。"""
    for name in sorted(Path("/sys/class/input").glob("js*")):
        if (name / "device" / "name").read_text(encoding="utf-8").strip() in PAD_NAMES:
            return Path("/dev/input") / name.name
    raise SystemExit("PS4 か PS5 のコントローラーが見つかりません。Pi に USB でつないでください")


def save_row(row: dict) -> Path:
    path = ROOT / "data" / "raw" / f"jog_tube_{datetime.now():%Y%m%d}.csv"
    if path.exists() and path.read_text(encoding="utf-8").split("\n", 1)[0].strip() != ",".join(FIELDS):
        path = path.with_name(path.stem + "_b.csv")  # 列の違う前の形の記録と、同じ表に混ぜない
    fresh = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if fresh:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in FIELDS})
    return path


def jog(place: dict, shift: float, rack: dict, snap=None, show_offset: bool = False, pad=None) -> None:
    """持ったチューブを、キーで動かす。pad（Pad）を渡すと、キーの代わりにコントローラーで動かす。

    place は pick_tube.rack_plan の結果（工具の傾きとひねりは、これに固定）。show_offset なら、カメラで読んだ
    穴の中心とのずれも表示する（正解を残すときは出さない。describe を参照）。
    """
    import pick_tube
    import probe_rack
    import teach_holes
    from arm import PAN_AXIS_X
    from repeatability import _scene
    from safe_move import STREAM_GAINS

    model, data = _scene()
    plate = pick_tube.plate_top()  # 差し込む計画と同じ基準（棚の記録の plate_in_arm_mm は使わない）
    holes = {index: (float(hole[0]), float(hole[1])) for index, hole in enumerate(rack["holes"])}
    planned = {"pitch": place["pitch"], "roll": place["roll"]}
    place = dict(place)  # 向きを直すキーで書き換える（呼んだ側の計画は変えない）
    # P は本番の流れと同じ（補正の倍率 32/P を合わせる）。今までは肩と肘だけを書き、旋回と手首は前に動いた
    # プログラムが残した P のままだった
    probe = probe_rack.TouchProbe(probe_rack.NORMAL_TORQUE, gains=STREAM_GAINS)
    arm = probe_rack.ProbeArm(place, shift, probe, model, data, plate=plate)
    floor = max(plate - FLOOR_BELOW_MM, plate + JAW_CLEAR_MM - (arm.grip - JAW_HALF_MM))
    session = f"{datetime.now():%H%M%S}"
    read = pad.key if pad is not None else read_key
    flowing = False  # スティックで続けて動かしている間
    warned = False  # 範囲の外へ出ないことを、このスティックの動きの間に知らせたか
    try:
        actual = probe.read()
        tip, point = arm.tube(actual)
        tcp = data.site("gripperframe").xpos * 1000  # arm.tube が、actual の姿勢でモデルを動かした後
        offset = np.array([tcp[0] - PAN_AXIS_X - place["forward"], tcp[1] - place["left"]])
        step, command, heading = STEPS_MM["2"], dict(probe.goal), {}
        _, last = arm.raw_at(offset, tip)  # 最後の狙い（動く向きは、ここからの変わり方で決める）
        print(HELP, flush=True)
        print("今：" + describe(tip, point, holes, plate, show_offset), flush=True)
        while True:
            key = read()
            if key == "q":
                break
            if key == "~":  # スティック：今の速さで PAD_STEP_S だけ進める（止まるのを待たない）
                forward, left, up = pad.velocity()
                moved_offset = offset + np.array([forward, left]) * PAD_STEP_S
                moved_tip = min(max(tip + up * PAD_STEP_S, floor), plate + CEILING_ABOVE_MM)
                if leaves_reach(moved_offset, offset):
                    if not warned:
                        print(f"計画の穴の位置から {JOG_REACH_MM:g} mm より外へは動かしません"
                              "（戻る向きには動けます）", flush=True)
                        warned = True
                    continue
                try:
                    _, target = arm.raw_at(moved_offset, moved_tip)
                except probe_rack.NotFound as error:
                    print(f"そこへは動けません：{error}", flush=True)
                    continue
                command = compensated(target, last, heading, STREAM_GAINS)
                stream(probe, command, PAD_STEP_S)
                offset, tip, last, flowing = moved_offset, moved_tip, target, True
                continue
            if key == ".":  # スティックを戻した：足し直さずに、止まった所を読んで出すだけ
                if flowing:
                    actual = probe.go(command, seconds=0.04, settle=0.05)  # 同じ指令のまま止まるのを待つ
                    flowing = False
                    actual_tip, point = arm.tube(actual)
                    print(describe(actual_tip, point, holes, plate, show_offset), flush=True)
                warned = False
                continue
            if key == "g":  # 残した正解の位置へ行く（この穴を「放す深さで真上」として残した記録）
                row = taught_row(place["index"] + 1, planned["roll"], rack=Path(rack.get("path", "")).name)
                if row is None:
                    print(f"{place['index'] + 1} 番を「{LABELS['2']}」として残した記録がありません"
                          f"（{TAUGHT_SINCE} より後で、この棚の置き方のもの）", flush=True)
                    continue
                goal_tip, goal_axis = arm.tube({sid: int(row[f"raw{sid}"]) for sid in range(1, 7)})
                try:
                    goal = np.array(offset, float)
                    for _ in range(4):  # 軸が、記録の軸と同じ所を通るずらし（つかんだ所が違っても合わせる）
                        _, target = arm.raw_at(goal, goal_tip)
                        goal = goal + (goal_axis - arm.tube(target)[1])
                    path = go_path(offset, tip, goal, goal_tip, plate)
                    # 動き出す前に、途中が全部届くかを確かめる
                    targets = [arm.raw_at(o, h)[1] for o, h in path]
                except probe_rack.NotFound as error:
                    print(f"残した正解の位置へは動けません：{error}", flush=True)
                    continue
                if leaves_reach(goal, np.zeros(2)):
                    print(f"残した正解は、計画の穴の位置から {JOG_REACH_MM:g} mm より外です。動かしません",
                          flush=True)
                    continue
                for target in targets:
                    command = compensated(target, last, heading, STREAM_GAINS)
                    stream(probe, command, PAD_STEP_S)
                    last = target
                offset, tip = path[-1]
                actual = probe.go(command, seconds=0.04, settle=0.05)
                actual_tip, point = arm.tube(actual)
                diff = {sid: actual[sid] - int(row[f"raw{sid}"]) for sid in (1, 2, 3, 4, 5)}
                print(f"残した正解（{row['measured_at']}）の位置へ来ました。関節の差（実際 − 記録）{diff}。"
                      + describe(actual_tip, point, holes, plate, show_offset), flush=True)
                continue
            if key in STEPS_MM:
                step = STEPS_MM[key]
                print(f"1 回に {step:g} mm", flush=True)
                continue
            if key in ("m", "o"):
                label = ""
                if key == "m":
                    print("どの状態として残しますか？ " + "、".join(f"{k} {v}" for k, v in LABELS.items())
                          + "（ほかのキーなら取り消し）", flush=True)
                    label = LABELS.get(read(), "")
                    if not label:
                        print("取り消しました", flush=True)
                        continue
                if key == "o":
                    print("爪を開いて落としますか？（y で確定。ほかのキーなら取り消し）", flush=True)
                    if read() != "y":
                        print("取り消しました", flush=True)
                        continue
                before, outcome = {}, ""
                if key == "o":
                    before = probe.read()  # 放す直前の姿勢（開いたあとは、開く衝撃で関節が動くことがある）
                    teach_holes._open_fast(probe.packet, probe.port)
                    print("爪を開きました。結果は？ " + "、".join(f"{k} {OUTCOME_NAMES[v]}" for k, v
                                                           in OUTCOMES.items())
                          + "（ほかのキーなら、結果は残さない）", flush=True)
                    outcome = OUTCOMES.get(read(), "")
                actual = probe.read()
                tip, point = arm.tube(before or actual)  # 落とした行の位置は、放す直前の姿勢で出す
                index, diff = nearest_hole(point, holes)
                # 穴の番号は、運んできた計画の穴。腕の計算の軸は、カメラで読んだ穴から 16〜17 mm ずれていて
                # （2026-11-09）、いちばん近い穴で番号を付けると、あと 3 mm で隣の番号になる
                planned_hole = place.get("index", index)
                path = save_row({
                    "measured_at": datetime.now().isoformat(timespec="seconds"), "session": session,
                    "kind": "drop" if key == "o" else "mark", "hole": planned_hole + 1,
                    "nearest_hole": index + 1, "outcome": outcome,
                    **{f"before{sid}": before.get(sid, "") for sid in range(1, 7)},
                    **{f"raw{sid}": actual[sid] for sid in range(1, 7)},
                    **{f"command{sid}": command.get(sid, "") for sid in range(1, 6)},
                    "axis_forward": round(float(point[0]), 1), "axis_left": round(float(point[1]), 1),
                    "hole_forward": holes[index][0], "hole_left": holes[index][1],
                    "miss_mm": round(math.hypot(*diff), 1), "tip_height": round(tip, 1),
                    "below_plate_mm": round(plate - tip, 1), "offset_forward": round(float(offset[0]), 1),
                    "offset_left": round(float(offset[1]), 1), "place_forward": place["forward"],
                    "place_left": place["left"], "pitch": round(place["pitch"], 2),
                    "roll": round(place["roll"], 2), "photo": teach_holes._snap(snap),
                    "rack": Path(rack.get("path", "")).name, "shift": shift,
                    "offset_shown": int(show_offset), "label": label})
                kind = (f"落とした所（{OUTCOME_NAMES.get(outcome, '結果は残していない')}）" if key == "o"
                        else f"正解（{label}）")
                line = describe(tip, point, holes, plate, show_offset)
                print(f"{kind}として残しました：{line}。書きました: {path}", flush=True)
                continue
            if key in TILTS:
                name, delta = TILTS[key]
                if abs(place[name] + delta - planned[name]) > TILT_LIMIT_DEG:
                    print(f"向きは、計画から {TILT_LIMIT_DEG:g}° までしか変えません", flush=True)
                    continue
                place[name] += delta
                try:
                    _, target = arm.raw_at(offset, tip)
                except probe_rack.NotFound as error:
                    place[name] -= delta
                    print(f"その向きにはできません：{error}", flush=True)
                    continue
                command = compensated(target, last, heading, STREAM_GAINS)
                actual, last = probe.go(command, seconds=STEP_S, settle=0.05), target
                actual_tip, point = arm.tube(actual)
                print(f"向き：工具の傾き {place['pitch'] - planned['pitch']:+.1f}°、"
                      f"ひねり {place['roll'] - planned['roll']:+.1f}°（計画から）。"
                      + describe(actual_tip, point, holes, plate, show_offset), flush=True)
                continue
            moved = next_target(offset, tip, key, step, plate, floor)
            if moved is None:
                if key.strip():
                    print(HELP, flush=True)
                continue
            target_offset, target_tip, note = moved
            if leaves_reach(target_offset, offset):
                print(f"計画の穴の位置から {JOG_REACH_MM:g} mm より外へは動かしません"
                      "（戻る向きには動けます）", flush=True)
                continue
            if note:
                print(note, flush=True)
            if target_tip == tip and np.allclose(target_offset, offset):
                continue
            try:
                _, target = arm.raw_at(target_offset, target_tip)
            except probe_rack.NotFound as error:
                print(f"そこへは動けません：{error}", flush=True)
                continue
            command = compensated(target, last, heading, STREAM_GAINS)
            actual = probe.go(command, seconds=STEP_S, settle=0.05)
            offset, tip, last = target_offset, target_tip, target
            actual_tip, point = arm.tube(actual)
            print(describe(actual_tip, point, holes, plate, show_offset), flush=True)
    finally:
        probe.close()
        print("ジョグを終えました（腕は、今の姿勢で保持しています）", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show-offset", action="store_true",
                        help="カメラで読んだ穴の中心とのずれも表示する（調べるときだけ。正解を残すときは付けない）")
    parser.add_argument("--pad", action="store_true",
                        help="キーの代わりに、Pi に USB でつないだ PS4 か PS5 のコントローラーで動かす")
    parser.add_argument("--pad-test", action="store_true",
                        help="コントローラーの練習：押したボタンとスティックの速さを出すだけ（腕は動かない）")
    parser.add_argument("--pad-view", type=int, default=0, choices=range(len(PAD_VIEWS)),
                        help="十字キーと左スティックの、始めの向き（PAD_VIEWS。練習で L3 で合わせた番号）")
    args = parser.parse_args()
    if args.pad_test:
        pad = Pad(find_pad().open("rb", buffering=0))
        pad.view = args.pad_view
        print("練習：腕は動きません。□ で終わる。速さは腕の座標"
              "（前：腕の付け根から遠ざかる、左：腕から見て左）", flush=True)
        shown = 0.0
        while (key := pad.key()) != "q":
            if key == "~":
                if time.monotonic() - shown > 0.3:
                    forward, left, up = pad.velocity()
                    print(f"スティック：前 {forward:+.1f}、左 {left:+.1f}、上 {up:+.1f} mm/s", flush=True)
                    shown = time.monotonic()
                time.sleep(PAD_STEP_S)
            elif key == ".":
                print("スティックを離した（ここで止まって合わせ直す）", flush=True)
            else:
                print(f"キー {key}", flush=True)
        return
    if not CONTEXT.exists():
        raise SystemExit(f"続きの計画（{CONTEXT}）がありません。"
                         "scripts/pick_tube.py --rack --once --jog --run で、穴の手前まで運んでから始めます")
    from camera_align import capture
    from pick_tube import rack_state, save_look

    saved = json.loads(CONTEXT.read_text(encoding="utf-8"))
    pad = None
    if args.pad:
        pad = Pad(find_pad().open("rb", buffering=0))
        pad.view = args.pad_view
        print("コントローラー：左スティック 前後左右、右スティックの上下 上げ下げ（倒した量で速さ）、"
              "十字キー・△・× 1 歩ずつ（R2/R1/L1 で 5/1/0.5 mm）、L2＋十字キー 傾き、"
              "○ 残す（続けて状態を R2=1 R1=2 L1=3 R3=4）、SHARE→OPTIONS 落とす、□ 終わる、"
              "L3 向きを 90° 回す、PS 残した正解の位置へ行く", flush=True)
    jog(saved["place"], float(saved["chosen"]["shift"]), rack_state(), lambda: save_look(capture(), "jog"),
        show_offset=args.show_offset, pad=pad)


if __name__ == "__main__":
    main()
