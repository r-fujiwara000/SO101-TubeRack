"""棚の穴の中心を、つかんだチューブの先で上から触って測る。Pi の上で、scripts/pick_tube.py から呼ぶ。

なぜ：カメラで読んだ棚の穴の位置は、腕で教えた位置から 9〜12 mm ずれていた（2026-10-15、
data/raw/teach_stream_20261015_0023.csv）。差し込むときと同じチューブ・同じ持ち方・同じ姿勢で触れば、
カメラの誤差も、腕の絶対位置の誤差も、そのチューブのつかみ方のずれも、その穴では打ち消される
（研究室の移動ロボットが作業台ごとに立方体を触って位置を出すのと同じ考え。Burger ら, Nature 2020 の補足資料：
±0.12 mm）。

やり方
1. 見込みと、その周りの輪で、先を広い範囲で下ろす。深さのちがう所が出たら、いちばん深く下りた点から一直線に
   当て、続けて同じ高さで止まった 2 点を、上の板の高さとする（穴の縁に当たると、場所で高さが変わる）
2. 穴の近くで、先を上の板より MAX_DEPTH_MM 下まで下ろす。板から CLASS_DEPTH_MM より上で止まれば「板」、
   それより下まで下りれば「穴」。穴に下りられる場所は、穴と同じ中心の円になる
3. 「穴」の点から一方向とその逆向きに、「穴」と「板」の境目を二分法で詰める（弦）。弦の真ん中を通る
   直角の向きにも同じことをすると、その弦は中心を通るので、真ん中が穴の中心。4 つの境目に円を当てはめて、
   残差も見る

1 回の触り方：触り始めの姿勢で止まって関節の実際の位置を読み、狙いとの差を指令に足して合わせ込む。そこから
決めた深さへ、一度にすっと下ろして止め、先がどこで止まったかを読む。指令より HIT_MARGIN_MM 以上高ければ
「当たった」。深く下ろすときは STAGE_MM ずつ区切り、当たったらそこでやめる（押し込みは 1 区切りまで）。
2026-10-15 の 1 回目で分かったこと：
- 肩を 1 カウントずつ這わせると、6〜7 刻み止まってから 6〜8 カウント跳ぶ（静止摩擦）。指令との差の広がりで
  当たりを見る作りは、判定が一度も始まらず、13 回とも最後まで押し込んだ（最大 9 mm）
- チューブを縦に持って腕を伸ばした姿勢では、重力の先回り補正が足りない（肩 14、肘 10 カウント沈む）。
  最初の位置が、狙いから約 5.5 mm ずれていた（目で見ても、最初の位置で中心からずれていた）

当て方の決まり（棚は軽く、当てると動く）
- 当てるのは上からだけ。下向きの力は棚を机に押しつけるので、横に滑りにくい
- 横へ動くのは、上の板から CLEAR_MM 上。動きはいつも最後の指令から補間する（実際の位置は重力で沈んだ所で、
  そこを指令すると、動くたびに一度沈む）
- 力の上限は下げない（下げると、腕を伸ばした姿勢で狙いの高さまで上がりきれない。2026-10-15 の 2 回目）
- 合わせ込んだあと、触り始めの高さが狙いから START_LIMIT_MM 以上ずれていたら止まる。下ろす指令で先が上がったら
  止まる（チューブが斜めに持たれている、棚やほかの物に当たっている、など）
- 触る前と後で、棚が動いていないかを真上のカメラで確かめるのは、呼ぶ側（pick_tube.py）でする

仮の値：区切りの深さ、当たりの余裕、合わせ込みの許し幅は、実機ではまだ試していない。
"""

from __future__ import annotations

import glob
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

CLEAR_MM = 6.0  # 横へ動くとき、チューブの先を上の板からこれだけ上げる
CLASS_DEPTH_MM = 1.5  # 先がここより下まで下りたら「穴」
MAX_DEPTH_MM = 3.5  # 境目を詰めるとき、先を上の板からここまで下ろす（板に乗ったら、押し込みはこの分まで）
# 深く下ろすときの 1 区切り（当たったら、そこでやめる。押し込みは、ほぼこの分まで）。肩の摩擦の幅
# （P32 で 6〜8 カウント、先で約 3 mm）より十分大きく動かさないと、肩が動かないか、途中で止まる
# （2026-10-15 の 6・7 回目）
STAGE_MM = 6.0
# 止まった先が、指令の高さよりこれ以上高ければ「当たった」（止まる誤差 1〜2 mm より大きく）
HIT_MARGIN_MM = 2.5
# 触る間の P。流すとき（STREAM_GAINS）と同じく、肩と肘を硬くして、摩擦で止まる幅を小さくする。終わったら戻す
PROBE_GAINS = {2: 64, 3: 64}
# 触り始めの姿勢で、関節の実際の位置を狙いに合わせ込む：許し幅[カウント]、回数、1 回に足す上限、
# 足す量の合計の上限
SETTLE_TOLERANCE, SETTLE_TRIES, SETTLE_STEP, EXTRA_LIMIT = 2, 3, 30, 60
# 腕のモデルで見た板の高さは、まだ分からない。最初は広い範囲を下ろす：見込みの高さの 12 mm 上から
# 22 mm 下まで。
# 2026-10-15 の 8 回目は、見込みの 6 mm 下まで、穴から 14 mm 離れた所でも当たらなかった（モデルの高さが、
# 腕を伸ばした姿勢で実物より 6 mm 以上低い。手で教えたときも、板の上面に当てた爪が 10〜17 mm 低く出た）
SEARCH_FROM_MM, SEARCH_TO_MM = 12.0, 22.0
DEEPER_MM = 3.0  # 探すとき、深さがこれだけちがう 2 点が出たら、深いほうは穴の中
HEIGHT_FROM_MM, HEIGHT_TO_MM = 12.0, -22.0  # 板の高さを測るときに下ろす範囲（見込みの高さから）
FLAT_MM = 0.6  # 板とみなす、2 点の当たりの高さの差の上限
RING_MM = 7.0  # 見込みの中心で穴に下りられなかったとき、探す輪の半径（その 2 倍の輪も）
REACH_MM = 26.0  # 境目を探す、出発点からの距離の上限（穴に下りられる円の直径は約 21 mm）
TOLERANCE_MM = 0.5  # 境目を詰める幅
FIT_LIMIT_MM = 0.8  # 円の当てはめの残差の上限。超えたら、途中で棚が動いたか、当たりの判定がおかしい
# 見つけた中心が、見込みからこれより離れていたら、隣の穴を測ったとみなして止める（隣の穴は 35〜36 mm 先。
# 見込みが大きく外れると、探す輪が隣の穴に入る。模型で確かめた）
MAX_SHIFT_MM = 16.0
# 触る間の力の上限は、普段の値のまま（2026-10-15 の 2 回目：肩の上限を 518 に下げると、チューブを縦に持って
# 腕を伸ばした姿勢では、指令を足しても狙いの高さまで上がりきれなかった）。押し込みは、下ろす深さで抑える
NORMAL_TORQUE = {2: 700, 3: 500, 4: 300}
# 動くときのサーボの速さの上限[カウント/秒]（TouchProbe が書く）と、動きに見込む速さ、止まるのを待つ上限[秒]
SERVO_SPEED, MOVE_RATE, ARRIVE_LIMIT_S = 600, 400.0, 2.5
START_LIMIT_MM = 3.0  # 合わせ込んだあと、触り始めの先の高さが狙いからこれ以上ずれていたら止まる
FROM_ABOVE = 12  # 触り始めの姿勢へ上から入るとき、肩をいったん上げる量[カウント]（摩擦の幅 6〜8 より大きく）


def fit_circle(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    """点の列に円を当てはめる（代数的な最小二乗）。戻り値：中心、半径、残差（二乗平均）[mm]。"""
    points = np.asarray(points, float)
    a = np.column_stack([2 * points, np.ones(len(points))])
    b = (points ** 2).sum(axis=1)
    (cx, cy, c), *_ = np.linalg.lstsq(a, b, rcond=None)
    radius = math.sqrt(max(c + cx * cx + cy * cy, 0.0))
    residual = float(np.sqrt(np.mean((np.linalg.norm(points - [cx, cy], axis=1) - radius) ** 2)))
    return np.array([cx, cy]), radius, residual


class NotFound(Exception):
    """穴が見つからない、板の高さが決まらない、境目を詰められない。"""


@dataclass
class Touch:
    """1 回触った結果。point は、チューブの軸が上の板の高さを通る所（実際の関節の読みから。腕の座標）。"""

    hit: bool
    tip: float  # 止まった（または下ろし切った）ときの、チューブの先の高さ[mm]
    point: np.ndarray


def solid_direction(hole: np.ndarray, others: list[np.ndarray], outline: Callable[[np.ndarray], bool],
                    radius: float = 14.5, tip: float = 3.0) -> tuple[np.ndarray, float, float]:
    """穴の中心から見て、板がいちばん長く続く向きと、その区間（中心からの距離）。

    ほかの穴（先の太さの分だけ広げる）か、板の外形の外に出たら、そこで区間は終わる。15° おきに調べる。
    """
    best = None
    for angle in np.radians(np.arange(0.0, 360.0, 15.0)):
        u = np.array([math.cos(angle), math.sin(angle)])
        start, t = radius + tip, radius + tip
        while t < 45.0:
            point = hole + t * u
            if not outline(point) or any(np.linalg.norm(point - other) < radius + tip for other in others):
                break
            t += 0.5
        if best is None or t - start > best[2] - best[1]:
            best = (u, start, t)
    return best


def plate_height(touch: Callable[[np.ndarray], Touch], spots: list[np.ndarray]) -> tuple[float, list[Touch]]:
    """板の高さ。spots を順に触り、続けて当たった 2 点の高さの差が FLAT_MM 以下なら、その平均。

    穴の縁（円すいの側面）に当たると、場所で高さが変わる。平らな所で同じ高さになるのを待つ。
    """
    touches = []
    for spot in spots:
        touches.append(touch(spot))
        last = touches[-2:]
        if len(last) == 2 and all(t.hit for t in last) and abs(last[0].tip - last[1].tip) <= FLAT_MM:
            return (last[0].tip + last[1].tip) / 2, touches
    raise NotFound("板に当たったと言える 2 点がない（当たった高さ "
                   + ", ".join(f"{t.tip:.1f}" if t.hit else "なし" for t in touches) + "）")


def find_centre(ask: Callable[[np.ndarray], tuple[bool, np.ndarray]], origin: np.ndarray,
                origin_point: np.ndarray, tolerance: float = TOLERANCE_MM) -> dict:
    """穴に下りられる点（origin：指令のずらし、origin_point：その点）から、穴の中心を詰める。

    ask(ずらし) は、そこで触って（穴か、点）を返す。点はチューブの軸が上の板の高さを通る所（実際の読みから）。
    一方向と逆向きに境目を詰め（弦）、弦の真ん中から直角の向きにも詰める。後の弦は中心を通るので、その真ん中が
    中心。4 つの境目に円も当てはめ、残差を見る。
    """
    probes = []

    def probe(offset: np.ndarray) -> tuple[bool, np.ndarray]:
        free, point = ask(np.asarray(offset, float))
        probes.append({"offset": [float(v) for v in offset], "free": bool(free),
                       "point": [float(v) for v in point]})
        return free, np.asarray(point, float)

    def boundary(start: np.ndarray, start_point: np.ndarray, direction: np.ndarray) -> np.ndarray:
        """start（穴）から direction へ、穴と板の境目。最後に穴だった点と、最初に板だった点の真ん中。"""
        inside, inside_point, outside, outside_point = 0.0, start_point, None, None
        t = 6.0
        while outside is None:
            if t > REACH_MM:
                raise NotFound(f"{REACH_MM:.0f} mm 先まで、ずっと穴だった"
                               "（棚の外か、当たりに気づいていない）")
            free, point = probe(start + t * direction)
            if free:
                inside, inside_point, t = t, point, t + 6.0
            else:
                outside, outside_point = t, point
        while outside - inside > tolerance:
            middle = (inside + outside) / 2
            free, point = probe(start + middle * direction)
            if free:
                inside, inside_point = middle, point
            else:
                outside, outside_point = middle, point
        return (inside_point + outside_point) / 2

    u, v = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    first, second = boundary(origin, origin_point, u), boundary(origin, origin_point, -u)
    middle = (first + second) / 2
    middle_offset = origin + (middle - origin_point)  # 点とずらしの差は、ほぼ一定
    third, fourth = boundary(middle_offset, middle, v), boundary(middle_offset, middle, -v)
    centre, radius, residual = fit_circle(np.array([first, second, third, fourth]))
    return {"centre": centre, "radius": radius, "residual_mm": residual, "chord_centre": (third + fourth) / 2,
            "boundaries": [b.tolist() for b in (first, second, third, fourth)], "probes": probes}


def measure_hole(touch: Callable[..., Touch], nominal: float, solid: tuple[np.ndarray, float, float],
                 log: list | None = None) -> dict:
    """1 つの穴の中心と、上の板の高さを測る。

    touch(ずらし, 先の高さの始め, 終わり[, 1 区切りの深さ]) は、チューブの先を下ろして触る。
    nominal は、見込みの上の板の高さ（腕のモデルの高さはずれうるので、最初は広い範囲で下ろす）。
    solid は solid_direction() の結果（板の高さを測る向き）。
    1. 見込みと、その周りの輪（RING_MM、その 2 倍）を、広い範囲で下ろす。深さが DEEPER_MM 以上ちがう 2 点が
       出たら止め、いちばん深く下りた点（穴の中心にいちばん近い）を出発点にする。
       輪の点は見込みから同じ距離なので、見込みが中心に近いと、どれも円すいの側面が同じ深さで縁に当たる。
       そろった高さを板とみなしてはいけない（2026-10-15、模型で取り違えた）
    2. 出発点から、板が長く続く向きへ一直線に 3 mm おきに当て、続けて同じ高さになった 2 点を板の高さとする。
       縁に当たっている間は、外へ行くほど浅く当たる（3 mm で約 5 mm）ので、同じ高さが続けば平らな板
    3. 板より CLASS_DEPTH_MM 以上深く下りる所を「穴」として、境目を詰めて中心を出す（find_centre）
    log を渡すと、触った記録をそこに足していく（途中で止まっても残る）。
    """
    log = [] if log is None else log

    def record(phase: str, offset: np.ndarray, result: Touch) -> Touch:
        log.append({"phase": phase, "offset": [float(v) for v in offset], "hit": result.hit,
                    "tip": round(result.tip, 2), "point": [round(float(v), 2) for v in result.point]})
        return result

    def depth(result: Touch) -> float:
        return result.tip if result.hit else -math.inf

    ring = [np.zeros(2)] + [RING_MM * np.array([math.cos(a), math.sin(a)])
                            for a in np.radians(np.arange(0, 360, 60))]
    ring += [2 * RING_MM * np.array([math.cos(a), math.sin(a)]) for a in np.radians(np.arange(30, 390, 60))]
    survey = []
    for offset in ring:
        survey.append((offset, record("探す", offset, touch(offset, nominal + SEARCH_FROM_MM,
                                                              nominal - SEARCH_TO_MM))))
        deepest = min(survey, key=lambda item: depth(item[1]))
        highest = max(survey, key=lambda item: depth(item[1]))
        if highest[1].hit and depth(highest[1]) - depth(deepest[1]) >= DEEPER_MM:
            break
    else:
        raise NotFound(f"見込みの周り {2 * RING_MM:.0f} mm で、深さのちがう所がない"
                       "（どこも板か、どこも抜けた）")
    origin, first = deepest
    direction = solid[0]
    spots = [origin + direction * t for t in np.arange(4.0, 35.0, 3.0)]
    height, _ = plate_height(
        lambda spot: record("板の高さ", spot, touch(spot, nominal + HEIGHT_FROM_MM, nominal + HEIGHT_TO_MM)),
        spots)
    if any(t.hit and t.tip > height + FLAT_MM for _, t in survey):
        raise NotFound("板より高い所で当たった点がある（板の高さの読み違いか、ほかの物に当たった）")

    def inside(result: Touch) -> bool:
        return (not result.hit) or result.tip < height - CLASS_DEPTH_MM

    if not inside(first):
        raise NotFound(f"いちばん深く下りた点も、板から {height - first.tip:.1f} mm しか下りていない")

    def ask(offset: np.ndarray) -> tuple[bool, np.ndarray]:
        result = record("境目", offset, touch(offset, height + CLEAR_MM, height - MAX_DEPTH_MM,
                                              CLEAR_MM + MAX_DEPTH_MM))
        return inside(result), result.point

    found = find_centre(ask, origin, first.point)
    shift = float(np.linalg.norm(found["centre"] - (first.point - origin)))  # 見込み（ずらし 0 の点）から
    if shift > MAX_SHIFT_MM:
        raise NotFound(f"見つけた穴が、見込みから {shift:.0f} mm 離れている（隣の穴を測ったおそれ）")
    if found["residual_mm"] > FIT_LIMIT_MM:
        raise NotFound(f"境目が円に乗らない（残差 {found['residual_mm']:.1f} mm）。途中で棚が動いたか、"
                       "当たりの判定がおかしい")
    return {**found, "plate_height": height, "touches": log}


class TouchProbe:
    """サーボのポートを開いたまま、腕（1〜5）を動かして読む（Pi の上で）。グリッパ（6）には触らない。

    動かすときは、いつも最後に出した指令から補間する（実際の位置から補間すると、重力で沈んだ所を指令して、
    動くたびに一度沈む）。
    """

    def __init__(self, torque: dict[int, int], gains: dict[int, int] = PROBE_GAINS):
        import scservo_sdk as scs

        self.scs = scs
        self.port = scs.PortHandler(sorted(glob.glob("/dev/ttyACM*"))[0])
        self.port.openPort()
        self.port.setBaudRate(1_000_000)
        self.packet = scs.PacketHandler(0)
        self.goal = self._read(42, (1, 2, 3, 4, 5))  # 今の指令（目標位置のレジスタ）。ここから動き始める
        self.saved_gains: dict[int, int] = {}
        for sid, gain in gains.items():  # 書き込みロックが 1 のときだけ（電源を切れば元に戻る書き込み）
            lock, _, _ = self.packet.read1ByteTxRx(self.port, sid, 55)
            if lock != 1:
                self.port.closePort()
                raise RuntimeError(f"ID={sid} の書き込みロックが 1 ではないので、P を書き換えません")
            before, _, _ = self.packet.read1ByteTxRx(self.port, sid, 21)
            if before != gain:
                self.packet.write1ByteTxRx(self.port, sid, 21, gain)
                self.saved_gains[sid] = before
        for sid in (1, 2, 3, 4, 5):
            self.packet.write1ByteTxRx(self.port, sid, 41, 20)
            self.packet.write2ByteTxRx(self.port, sid, 46, SERVO_SPEED)
        for sid, limit in torque.items():
            self.packet.write2ByteTxRx(self.port, sid, 48, limit)

    def _read(self, address: int, ids: tuple[int, ...]) -> dict[int, int]:
        values = {}
        for sid in ids:
            for _ in range(5):
                value, comm, _ = self.packet.read2ByteTxRx(self.port, sid, address)
                if comm == self.scs.COMM_SUCCESS:
                    values[sid] = value
                    break
            else:
                raise RuntimeError(f"ID={sid} のアドレス {address} を読めません")
        return values

    def read(self) -> dict[int, int]:
        """実際の位置（1〜6）。"""
        return self._read(56, (1, 2, 3, 4, 5, 6))

    def write(self, goal: dict[int, int]) -> None:
        for sid in (1, 2, 3, 4, 5):
            self.packet.write2ByteTxRx(self.port, sid, 42, int(goal[sid]))
        self.goal = {sid: int(goal[sid]) for sid in (1, 2, 3, 4, 5)}

    def go(self, goal: dict[int, int], seconds: float = 0.3, settle: float = 0.2) -> dict[int, int]:
        """最後に出した指令から goal へ、関節をそろえて直線で動かし、止まってから実際の位置を返す。

        大きく動くときは、サーボの速さの上限（MOVE_RATE）で間に合うだけの時間をかける。そのあと、2 回続けて
        読んだ位置の動きが 1 カウント以内になるまで待つ（長くても ARRIVE_LIMIT_S）。2026-10-15 は、肩が
        290 カウント動く所を 0.5 秒で読み、動いている途中の位置で合わせ込んで、指令を崩していた
        （触り始めが毎回 14 mm 低い）。
        """
        start = dict(self.goal)
        largest = max(abs(goal[sid] - start[sid]) for sid in (1, 2, 3, 4, 5))
        steps = max(2, round(max(seconds, largest / MOVE_RATE) / 0.02))
        for k in range(1, steps + 1):
            self.write({sid: round(start[sid] + (goal[sid] - start[sid]) * k / steps)
                        for sid in (1, 2, 3, 4, 5)})
            time.sleep(0.02)
        time.sleep(settle)
        began, previous = time.monotonic(), self.read()
        while True:
            time.sleep(0.05)
            current = self.read()
            still = max(abs(current[sid] - previous[sid]) for sid in (1, 2, 3, 4, 5)) <= 1
            if still or time.monotonic() - began > ARRIVE_LIMIT_S:
                return current
            previous = current

    def close(self, restore: dict[int, int] = NORMAL_TORQUE) -> None:
        for sid, limit in restore.items():
            self.packet.write2ByteTxRx(self.port, sid, 48, limit)
        for sid, gain in self.saved_gains.items():
            self.packet.write1ByteTxRx(self.port, sid, 21, gain)
        self.port.closePort()


class ProbeArm:
    """触る腕の側。狙い（pick_tube.rack_plan の結果）からのずらしと、チューブの先の高さから関節の指令を作り、
    触って、実際の関節の読みから、先の高さと、軸が上の板の高さを通る所を出す。"""

    def __init__(self, place: dict, shift: float, probe: TouchProbe, model, data, plate: float = 55.0):
        import pick_tube

        self.place, self.probe, self.model, self.data, self.plate = place, probe, model, data, plate
        self.grip = pick_tube._grip_from_tip(shift)
        self.last: dict[int, int] | None = None  # 最後に触り始めた姿勢（合わせ込んだ指令）
        self.extra: dict[int, int] = {}  # 合わせ込みで指令に足した量。次の触り始めにも足しておく
        self.trace: list[dict] = []  # 下ろした 1 区切りごとの記録
        self.settles: list[dict] = []  # 合わせ込みの 1 回ごとの記録（指令、実際、狙いとの差）

    def tube(self, raw: dict[int, int]) -> tuple[float, np.ndarray]:
        """この姿勢での、チューブの先の高さと、軸が上の板の高さを通る所（腕の座標）。"""
        import pick_tube

        up, held = pick_tube.held_from_raw(raw, self.model, self.data)
        tip = held - up * self.grip
        point = held + up * ((self.plate - held[2]) / up[2])
        return float(tip[2]), point[:2]

    def raw_at(self, offset: np.ndarray, tip_height: float) -> tuple[dict[int, int], dict[int, int]]:
        """チューブの軸を狙いから offset ずらし、先を tip_height にする姿勢：（重力の先回り補正込みの指令、
        狙い）。"""
        import pick_place_run as runner
        from arm import PAN_AXIS_X, TABLE_Z, solve_ik
        from repeatability import corrections_for
        from safe_move import RANGES

        forward, left = self.place["forward"] + offset[0], self.place["left"] + offset[1]
        height = tip_height + self.grip
        for _ in range(3):  # 先の高さを、モデルで合わせ直す（チューブは少し傾いている）
            runner.set_roll(self.model, self.data, self.place["roll"])
            angles, error = solve_ik(self.model, self.data, [PAN_AXIS_X + forward, left, TABLE_Z + height],
                                     pitch_deg=self.place["pitch"])
            target = runner.to_raw(angles, runner.GRIP_CLOSE, self.place["roll"])
            height += tip_height - self.tube(target)[0]
        if error > 1.0:
            raise NotFound(f"触る姿勢に届かない（ずらし {offset}、先の高さ {tip_height:.0f} mm）")
        # 重力の先回り補正は、P=32 で合わせた量。触る間は P を上げるので、その分だけ小さくする（32/P）
        corrections = corrections_for(target)
        command = {sid: value + round(corrections.get(sid, 0) * 32 / PROBE_GAINS.get(sid, 32))
                   for sid, value in target.items()}
        for sid in (1, 2, 3, 4, 5):
            low, high = RANGES[str(sid)]["min"] + 100, RANGES[str(sid)]["max"] - 100
            if not low <= command[sid] <= high:
                raise NotFound(f"ID={sid} の指令 {command[sid]} が {low}〜{high} の外（ずらし {offset}）")
        return command, target

    def settle(self, command: dict[int, int],
               target: dict[int, int]) -> tuple[dict[int, int], dict[int, int]]:
        """command へ動いて止まり、関節（1〜4）の実際の位置が target から SETTLE_TOLERANCE 以内になるまで、
        差を指令に足し直す（重力の先回り補正の足りない分）。戻り値：合わせ込んだ指令と、実際の位置。"""
        actual = self.probe.go(command)
        for attempt in range(SETTLE_TRIES + 1):
            error = {sid: target[sid] - actual[sid] for sid in (1, 2, 3, 4)}
            self.settles.append({"try": attempt, "command": [command[s] for s in (1, 2, 3, 4)],
                                 "actual": [actual[s] for s in (1, 2, 3, 4)],
                                 "error": [error[s] for s in (1, 2, 3, 4)]})
            if max(abs(v) for v in error.values()) <= SETTLE_TOLERANCE or attempt == SETTLE_TRIES:
                break
            command = {**command, **{sid: command[sid] + max(-SETTLE_STEP, min(SETTLE_STEP, v))
                                     for sid, v in error.items()}}
            actual = self.probe.go(command, seconds=0.15, settle=0.2)
        return command, actual

    def touch(self, offset: np.ndarray, tip_from: float, tip_to: float, stage: float = STAGE_MM) -> Touch:
        """先を tip_from で合わせ込み、tip_to まで stage ずつ一度に下ろして、止まった所を読む。終わったら、
        合わせ込んだ触り始めの姿勢へ戻る。"""
        base, target = self.raw_at(offset, tip_from)
        command = {sid: base[sid] + self.extra.get(sid, 0) for sid in base}  # 前の触りで足りなかった分も足す
        command, actual = self.settle(command, target)
        extra = {sid: command[sid] - base[sid] for sid in (1, 2, 3, 4)}
        if max(abs(v) for v in extra.values()) > EXTRA_LIMIT:
            raise NotFound(f"触り始めの姿勢に合わせ込めない（足した量 {extra}）")
        self.extra, self.last = extra, command
        start_tip = self.tube(actual)[0]
        if abs(start_tip - tip_from) > START_LIMIT_MM:
            raise NotFound(f"触り始めの先の高さが {start_tip:.1f} mm（狙い {tip_from:.1f} mm）。"
                           "チューブが斜めに持たれているか、何かに当たっている")
        # 下ろすのは肩だけ。肩 1 カウントで、先はほぼ真下に 0.4〜0.5 mm 下がる（横は 0.03 mm）。肘と手首は
        # 動かさないので、重力で沈む量もほとんど変わらない（姿勢を解き直すと、沈み方が変わって、下ろすほど先が
        # 指令より高く残り、当たったと取り違えた。2026-10-15 の 5 回目）
        per_count = start_tip - self.tube({**actual, 2: actual[2] + 1})[0]
        sign = 1 if per_count > 0 else -1
        per_count = abs(per_count)
        # 触り始めの姿勢へは、必ず上から入る（片側位置決め）。合わせ込みの最後に肩を上向きに直していると、
        # 下ろす 1 区切り（7 カウント）が摩擦の幅（6〜8 カウント）に収まって、肩が動かず、当たったと取り違えた
        # （2026-10-15 の 6 回目）
        self.probe.go({**command, 2: command[2] - sign * FROM_ABOVE}, seconds=0.2, settle=0.1)
        actual = self.probe.go(command, seconds=0.2)
        start_tip = self.tube(actual)[0]
        total = math.ceil((start_tip - tip_to) / per_count)
        step = max(1, round(stage / per_count))
        hit, tip, point, done = False, start_tip, self.tube(actual)[1], 0
        while done < total:
            done = min(total, done + step)
            actual = self.probe.go({**command, 2: command[2] + sign * done}, seconds=0.25)
            previous, (tip, point) = tip, self.tube(actual)
            commanded = start_tip - done * per_count
            self.trace.append({"offset": [float(v) for v in offset], "start_tip": round(start_tip, 2),
                               "command_tip": round(commanded, 2), "tip": round(tip, 2),
                               "actual": {str(k): v for k, v in actual.items()}})
            if tip > previous + 1.5:
                raise NotFound(f"下ろす指令で、先が {previous:.1f} → {tip:.1f} mm と上がった")
            if tip > commanded + HIT_MARGIN_MM:
                hit = True
                break
        self.probe.go(command, seconds=0.25, settle=0.1)
        return Touch(hit, tip, point)
