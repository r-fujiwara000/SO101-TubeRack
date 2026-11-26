"""経由点の列から送る点の列を作り、全区間を検査してから、補正をかけて実機へ流す。
scripts/pick_tube.py から呼ぶ。単体で動かすと、物を使わずに、つかむ動作の形だけを確かめる。

シミュレーションで作った経由点（scripts/pick_place_demo.py と同じ考え方）を生値に直し、
scripts/safe_move.py の検査を全区間に通してから、複数関節を同時に動かす。

机に近づく必要があるので、先端の最低高さの下限を既定（60 mm）より下げる。
下げるぶん、速度を落とす。

    python scripts/pick_place_run.py            確認だけ
    python scripts/pick_place_run.py --run      実行する
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from arm import PAN_AXIS_X, TABLE_Z, solve_ik  # noqa: E402
from repeatability import (  # noqa: E402
    FRICTION_BASE,
    FRICTION_GAIN,
    GRAVITY_GAIN,
    MEASURED_JOINTS,
    _scene,
    corrections_for,
    gravity_torque,
)
from safe_move import (  # noqa: E402
    MAPPING,
    OBSTACLES,
    RANGES,
    STREAM_GAINS,
    STREAM_MAX_STEP,
    check_path,
    clearances,
    hold_all,
    inspect,
    pi,
    raw_to_angles,
    read_raw,
    scene,
    send_to_pi,
    stream_to,
    surface_distance,
)

ROOT = Path(__file__).resolve().parents[1]
STEP = MAPPING["deg_per_count"]
CENTER = {int(k): v["raw_center"] for k, v in MAPPING["joints"].items()}
IK_JOINTS = (1, 2, 3, 4)  # solve_ik が返す順（旋回・肩・肘・手首）

PICK = (PAN_AXIS_X + 180.0, -70.0)
PLACE = (PAN_AXIS_X + 180.0, +70.0)
# 待機する場所（--standby）。None なら、つかむ場所と同じ前後で、中心線の上。
# カメラで見つけた物をつかむときは、腕が物を隠さない場所にして、爪を開くのも手首をひねるのもここで済ませる
STANDBY: tuple[float, float] | None = None
# 終わりの待機の場所（--standby-end）。None なら、始めと同じ。置いた側で待たせると、腕の根元の近くを横切らない
STANDBY_END: tuple[float, float] | None = None
# 運ぶ途中に通る点（--via 前 横 高さ）。間に物があるとき、腕に近い所を高く通って越える
VIA: tuple[float, float, float] | None = None
# 置く側だけの設定（棚に差し込むときに使う）。CLEAR_PLACE_MM：「運ぶ」と「退避」の高さ（--clear-place）。
# OPEN_PLACE：放すときのグリッパの生値（--open-place）。全開にすると動く爪が大きく振れるので、少しだけ開く。
# AWAY：開いたあと、上へ抜く前に横へ離れる量（--away 前 横）。固定の爪が蓋のふちに引っかからないように。
# PLACE_SPEED：置く側で下ろす・離れる・抜く区間の速さの上限（--place-speed）。穴に差し込む所はゆっくり
CLEAR_PLACE_MM: float | None = None
OPEN_PLACE: int | None = None
AWAY: tuple[float, float] | None = None
PLACE_SPEED: float | None = None
# 動きの一部だけを流す。UNTIL：この手順まで行って止まる（--until）。FROM：この手順から始める（--from）。
# 途中で止まってカメラで見て、直してから続きを流すときに使う（続きは、止まった所と同じ手順から始める）
UNTIL: str | None = None
FROM: str | None = None
# 閉じ方を 2 段にする（--close-near 生値、--close-rate カウント/秒）。CLOSE_NEAR まで普段の速さで「寄せる」、
# そこから CLOSE_RATE でゆっくり「閉じる」（速さの倍率は掛けない）。3 倍の速さで一度に閉じると（0.7 秒）、
# 爪がチューブを押す間にチューブが爪の中で回って傾いた（2026-10-15 の観察）
CLOSE_NEAR: int | None = None
CLOSE_RATE = 150.0
# 運ぶ途中で、決めた姿勢にして止まる点（--show 前 横 高さ 傾き ひねり 秒。何度でも書ける）。チューブを縦に
# 起こして持ち、そのまま上下させる、などに使う。中継の点（--via）があれば、行きと帰りにそこを通る
SHOW: list[tuple[float, float, float, float, float, float]] = []
# 工具を前へ傾ける角度[度]。真下（0）のままでは届かない遠い所で使う。つかむ側（待機〜持ち上げる）と、
# 置く側（運ぶ〜退避）で別に決める。傾けると、腕の向きに沿って持ったチューブは同じだけ傾く
PITCH_PICK = 0.0
PITCH_PLACE = 0.0
PLACE_MM: float | None = None  # 置くときの先端の高さ[mm]。None なら GRASP_MM と同じ
STANDBY_MM: float | None = None  # 待機の高さ[mm]。None なら CLEAR_MM と同じ。物の上を高く越えて待機へ行くとき
LIFT_HOLD_S = 0.0  # 持ち上げたあとに止まる時間[秒]。0 より大きいと、そこでグリッパの位置も読む
# 押す動き（--push）。爪を閉じたまま、始点の横に下ろして、終点まで水平に動かす。(前, 横, 前, 横)[mm]
PUSH: tuple[float, float, float, float] | None = None
GRASP_MM = 30.0  # つかむときの先端の高さ（机から）
# --grip-check のとき：待機の真下へ下ろし、閉じて開き、戻るだけの経路にする（物をはさめるかを見る）。
# 固定側の爪の下端は先端より 6.3 mm 下（モデル）。閉じるのは、可動範囲の閉じた端（1914）の少し手前まで
GRIP_CHECK: float | None = None
GRIP_CHECK_SIDE = 0.0  # --grip-check のときの横の位置[mm]。--pick と一緒に使うと、その横の値になる
ROLL_DEG = 0.0  # 手首のひねり[度]。寝ているチューブの向きに爪を合わせるとき（--roll）
# 置く側（運ぶ〜退避）での手首のひねり[度]（--roll-place）。None なら ROLL_DEG のまま。
# 運びながらひねって、放すときのチューブの向きを決める
ROLL_PLACE: float | None = None
GRIP_CHECK_CLOSE = 2020
GRIP_LIFT = False  # --lift：はさんだまま待機の高さまで持ち上げ、HOLD_S 秒保ってから下ろして離す
HOLD_S = 2.0
CLEAR_MM = 65.0  # 運ぶときの高さ。手首の可動範囲に収まる値にする
FLOOR_MM = 20.0  # この動作でだけ下げる下限。既定は 60
SPEED = 120  # カウント/秒。約 10.5°/秒（経由点ごとに止まる方式のとき）
SMOOTH_SPEED = 400  # 流す方式の速度上限[カウント/秒]。経路の検査と、matched / fixed でサーボに送る上限
SMOOTH_ACCEL = 50  # --stream matched / fixed のときの加速度。低いと間隔内に加速し切れず、動きがカクつく
# --stream free（既定）のときの加速度。LeRobot と同じ
# （lerobot/motors/feetech/feetech.py の configure_motors）。
# 加速度の上限（85 番、工場出荷 50）は、流す間だけ trajectory.py が上げる
FREE_ACCEL = 254
DWELL_S = 0.4  # グリッパを閉じ切る／開き切るまで待つ時間
# 摩擦の補正を1刻みで変えてよい量[カウント]。動きの分（最大 12）と合わせて 18 カウント／0.06 秒
# = 300 カウント/秒で、流すときの速度上限 400 に収まる
FRICTION_RAMP = 6
STEP_MM = 3.0  # 経路を何 mm ごとに刻むか（先端の移動量で見る）
DT = 0.06  # 刻んだ点を書き換える間隔[秒]
# 点ごとに送る速さ = 動く量 ÷ DT × STREAM_MARGIN。少し速めにして、加速の分の遅れを取り戻す。
# 上限を固定すると、区間の前半で着いて止まり、進んでは止まるをくり返す（2026-10-06 まで）
STREAM_MARGIN = 1.1
STREAM_FLOOR = 20  # matched のとき、動かない関節にも送る下限。0 は「上限なし」と解釈されるため使わない
# 流す間の P。流し始めに trajectory.py が書き、終わったら戻す（ロックは 1 のまま）。
# 肩・肘は重力と静止摩擦の引っかかりを減らすため 64、旋回は首振りの脈打ちを抑えるため 16
# （docs/estimates.md、2026-10-07 の P の試験と ㊵）。書かない関節は工場出荷の 32 のまま
GAINS = dict(STREAM_GAINS)  # safe_move.py と同じ値（最初の姿勢へ行く動きにも、同じ P を書く）
BASE_P = 32  # 補正の係数を当てはめたときの P（工場出荷）
# 補正量（重力の沈みと摩擦の半分）に掛ける倍率。ずれは P に反比例するはずなので、BASE_P/P 倍にする。
# 既定は GAINS から決める（comp_scale）。--comp-scale で関節ごとに上書きできる
COMP_SCALE: dict[int, float] = {}
# 区間の中での進み方。linear：始まりから一定の速さで動き、終わりでいきなり止まる（2026-10-07 まで）。
# scurve：両端の RAMP_S 秒を余弦の形でつなぎ、速さを 0 から上げて 0 まで下ろす。最高速度は linear と同じ。
# ここの値は、昔の記録を読み直すスクリプト（compare_models.py など）が使う。
# 流すときは --profile（既定 scurve）で上書きする
PROFILE = "linear"
RAMP_S = 0.3
# 1刻みでの関節の移動量の上限[カウント]。DT と合わせて、出力軸の速さの上限を決める。
# 12 カウント / 0.06 秒 = 17.6°/秒。グリッパは軽く机から遠いので緩める
MAX_STEP = {1: 12, 2: 12, 3: 12, 4: 12, 5: 12, 6: 20}
# 物から離れた区間（待機との行き来、持ち上げたあとの運び）を速くする倍率（--travel）。刻みの幅と、関節の
# 1 刻みの上限の両方に掛ける。つかむ・放す前後の上下と、グリッパの開け閉めは変えない
TRAVEL_SPEED = 1.0
# 持った物の向きを変える区間（「見せる」の点へ向かう区間）は、全体を速くしても、この倍率までにする。
# 速くすると、腕を持ち上げる関節が指令に遅れ、持った物の端が計画より下がる（2026-10-13：この区間が 3〜4.5 倍に
# なっていて、縦に起こす途中のチューブが机に当たった。計画の上では 21 mm 空いていた）
CAREFUL_SPEED = 1.5
# 動き全体を速くする倍率（--speed）。刻みの幅、関節とグリッパの 1 刻みの上限、指令の速さの上限に掛ける。
# 止まって待つ時間（閉じ切る・開き切る・持ち上げたあと）は変えない。サーボには速さの上限を送っていない
# （目標位置だけを 0.02 秒ごとに流す）ので、速さを決めているのは、この経路の刻み方だけ
SPEED_FACTOR = 1.0
ARRIVED_COUNTS = 6  # 最初の姿勢との差が、どの関節もこれ以下なら、そこにいるとみなす（約 0.5°）
TRAVEL_LEGS = ("つかむ場所の上", "中継", "運ぶ", "待機")  # この点へ向かう区間が対象
AUTO_PACES = (8, 5, 3)  # --auto-pace で、速すぎたときに順に試す 1 刻みの上限
# 止まらずに通る点（--flyby。点の名前）。その点で止まりきる前に、次の区間を重ねて始める（区間ごとの動きの
# 量を足し合わせる）。前の区間の減速と次の区間の加速を、同じ長さ（BLEND_S）の余弦の形にそろえて重ねるので、
# どの関節の速さも、前後の区間の速さをほぼ超えない（刻みが飛び飛びなので、ちょうどではない。速さの上限は、
# 刻んだ経路の検査で確かめる）。重ねている間だけ道は角を丸め、重なりが終わった残りは、もとの区間と同じ道を
# たどる（穴へ真下に下ろす区間は、重なりのあとは真下のまま）。産業用ロボットの通過点（zone）と同じ考え方。
# グリッパを開け閉めする点とその手前の点、止まって待つ点、止まって読む点には使えない
FLYBY: frozenset[str] = frozenset()
BLEND_S = 0.6  # 通過点で、前の区間の減速と次の区間の加速を重ねる時間[秒]
# 関節をそのままつなぐ区間（--joint-leg。区間の終わりの点の名前）。先端の道を直線にしなくてよい、運ぶだけの
# 区間に使う。どの関節も両端の値の間を動くので、両端が安全範囲の中なら、途中も範囲の中に入る
JOINT_LEGS: frozenset[str] = frozenset()
# 関節をつなぐ区間で、旋回の動き出しを、区間の進み具合のこの割合まで遅らせる（--pan-delay）。先に上がって
# 持った物を起こしてから、置く側へ回る
PAN_DELAY = 0.0
# 置く側で下ろし終わったあと、開く前に止まる時間[秒]（--place-hold）。止まった所で位置を読み（「放す前」）、
# まだ持っているかを見る
PLACE_HOLD_S = 0.0
# 送る点そのもので見る、腕から離れていたい物（--obstacles。OBSTACLES と同じ書き方）。棚の板など
EXTRA: tuple[dict, ...] = ()
# 持ったチューブの、つかんだ所の真ん中からのずれ[mm]（--held-shift）。渡すと、閉じてから置く側へ下ろし始める
# までの間、持ったチューブ（scripts/pick_tube.py の held_tube_spheres）と、机・EXTRA・HELD_EXTRA の距離も見る
HELD_SHIFT: float | None = None
# 持ったチューブだけから離れていたい物（--held-obstacles。皿のほかのチューブ）
HELD_EXTRA: tuple[dict, ...] = ()
# 固定した待機から始める（--start-pose。2026-11-16、模倣学習の学習区間の始まり）。
# 狙い 0 をこの 6 値そのものにし、そこから旧狙い 0（皿の側の経由点）まで関節をつないで動かし、
# 止まってから今までの経路へつなぐ。None なら今までどおり
START_POSE: dict[int, int] | None = None
START_OFFSETS: dict[int, int] = {}  # 準備で通る手前の点（START_POSE ＋ この量）。いつも同じ向きから入る
START_TOLERANCE: dict[int, int] = {}  # 始める前の、今の姿勢と START_POSE の差の上限[カウント]
START_INFO: dict = {}  # 記録に残す、開始の姿勢のファイルの名前・版・ハッシュ
START_STATE: dict | None = None  # 準備の終わりの補正の状態（--start-state）。None なら新しい状態から
START_LABEL, START_LEG = "開始", "皿の側へ"
# 持ったチューブを、運ぶ間これより物・机に近づけない[mm]。速く起こすと、持ったチューブの端は計画より最大 15 mm
# 下がった（2026-10-13、関節の位置の記録から）。それに 5 mm 足した（pick_tube.TRANSPORT_CLEAR_MM と同じ）
HELD_CLEAR_MM = 20.0
# ID=6 の生値。生値が大きいほど開く（2026-09-27 に実機で確認。3197 で 90 度以上開いた）。
# 全開まで開く必要はないので、ほどほどの開きにしてある。
# 可動範囲は 1914〜3378。生値と指先のすき間[mm]の対応はまだ測っていない。
GRIP_OPEN, GRIP_CLOSE = 2700, 2100


def waypoints() -> list[tuple[str, tuple[float, float, float], int]]:
    """(説明, 先端の目標[mm], グリッパの生値)。FROM・UNTIL があれば、その間だけ（両端を含む）。"""
    legs = _legs()
    names = [label for label, _, _ in legs]
    first = names.index(FROM) if FROM is not None else 0
    last = names.index(UNTIL, first) if UNTIL is not None else len(legs) - 1
    return legs[first:last + 1]


def _legs() -> list[tuple[str, tuple[float, float, float], int]]:
    px, py = PICK
    tx, ty = PLACE
    if GRIP_CHECK is not None:
        side = GRIP_CHECK_SIDE
        low, high = (px, side, TABLE_Z + GRIP_CHECK), (px, side, TABLE_Z + CLEAR_MM)
        legs = [("待機", high, GRIP_OPEN), ("下ろす", low, GRIP_OPEN), ("閉じる", low, GRIP_CHECK_CLOSE)]
        if GRIP_LIFT:
            legs += [("持ち上げる", high, GRIP_CHECK_CLOSE), ("保つ", high, GRIP_CHECK_CLOSE),
                     ("下ろす", low, GRIP_CHECK_CLOSE)]
        return legs + [("開く", low, GRIP_OPEN), ("待機", high, GRIP_OPEN)]
    sx, sy = STANDBY if STANDBY is not None else (px, 0.0)
    if PUSH is not None:
        wait = CLEAR_MM if STANDBY_MM is None else STANDBY_MM
        (ax, ay), (bx, by) = PUSH[:2], PUSH[2:]
        return [
            ("待機", (sx, sy, TABLE_Z + wait), GRIP_CLOSE),
            ("押す場所の上", (ax, ay, TABLE_Z + CLEAR_MM), GRIP_CLOSE),
            ("下ろす", (ax, ay, TABLE_Z + GRASP_MM), GRIP_CLOSE),
            ("押す", (bx, by, TABLE_Z + GRASP_MM), GRIP_CLOSE),
            ("上げる", (bx, by, TABLE_Z + CLEAR_MM), GRIP_CLOSE),
            ("待機", (sx, sy, TABLE_Z + wait), GRIP_CLOSE),
        ]
    via = [("中継", (VIA[0], VIA[1], TABLE_Z + VIA[2]), GRIP_CLOSE)] if VIA is not None else []
    if SHOW:
        shown = [(f"見せる{k + 1}", (x, y, TABLE_Z + z), GRIP_CLOSE) for k, (x, y, z, *_) in enumerate(SHOW)]
        via = [*via, *shown, *via]
    put = GRASP_MM if PLACE_MM is None else PLACE_MM
    wait = CLEAR_MM if STANDBY_MM is None else STANDBY_MM
    high = CLEAR_MM if CLEAR_PLACE_MM is None else CLEAR_PLACE_MM
    release = GRIP_OPEN if OPEN_PLACE is None else OPEN_PLACE
    ax, ay = (tx + AWAY[0], ty + AWAY[1]) if AWAY is not None else (tx, ty)
    away = [("離れる", (ax, ay, TABLE_Z + put), release)] if AWAY is not None else []
    return [
        ("待機", (sx, sy, TABLE_Z + wait), GRIP_OPEN),
        ("つかむ場所の上", (px, py, TABLE_Z + CLEAR_MM), GRIP_OPEN),
        ("下ろす", (px, py, TABLE_Z + GRASP_MM), GRIP_OPEN),
        *([("寄せる", (px, py, TABLE_Z + GRASP_MM), CLOSE_NEAR)] if CLOSE_NEAR is not None else []),
        ("閉じる", (px, py, TABLE_Z + GRASP_MM), GRIP_CLOSE),
        ("持ち上げる", (px, py, TABLE_Z + CLEAR_MM), GRIP_CLOSE),
        *via,
        ("運ぶ", (tx, ty, TABLE_Z + high), GRIP_CLOSE),
        ("下ろす", (tx, ty, TABLE_Z + put), GRIP_CLOSE),
        ("開く", (tx, ty, TABLE_Z + put), release),
        *away,
        ("退避", (ax, ay, TABLE_Z + high), release),
        ("待機", (*(STANDBY_END or (sx, sy)), TABLE_Z + wait), release),
    ]


def _shown(label: str) -> tuple | None:
    """「見せる1」「見せる2」… の点の中身（SHOW の 1 つ）。そうでない点なら None。"""
    return SHOW[int(label[3:]) - 1] if label.startswith("見せる") else None


def pitches() -> list[float]:
    """waypoints() の各点で、工具を前へ傾ける角度[度]。「運ぶ」から「退避」までが置く側。"""
    labels = [label for label, _, _ in waypoints()]
    tilt = [PITCH_PICK] * len(labels)
    if "運ぶ" in labels:
        first = labels.index("運ぶ")
        last = labels.index("退避") if "退避" in labels else len(labels) - 1
        tilt = [PITCH_PLACE if first <= k <= last else PITCH_PICK for k in range(len(labels))]
    return [_shown(label)[3] if _shown(label) else value for label, value in zip(labels, tilt, strict=True)]


def rolls() -> list[float]:
    """waypoints() の各点での、手首のひねり[度]。「運ぶ」から「退避」までが置く側。"""
    labels = [label for label, _, _ in waypoints()]
    twist = [ROLL_DEG] * len(labels)
    if ROLL_PLACE is not None and "運ぶ" in labels:
        first = labels.index("運ぶ")
        last = labels.index("退避") if "退避" in labels else len(labels) - 1
        twist = [ROLL_PLACE if first <= k <= last else ROLL_DEG for k in range(len(labels))]
    return [_shown(label)[4] if _shown(label) else value for label, value in zip(labels, twist, strict=True)]


def set_roll(model, data, roll: float | None = None) -> None:
    """逆運動学を解く前に、モデルの手首のひねりを roll（なければ ROLL_DEG）にする。

    先端の点はひねりの軸から約 8 mm 外れている。ひねり 0° のまま解くと、ひねった実機では先端がその分ずれる。
    """
    data.qpos[model.joint("wrist_roll").qposadr] = math.radians(ROLL_DEG if roll is None else roll)


def to_raw(angles_deg, grip: int, roll: float | None = None) -> dict[int, int]:
    raw = {sid: round(CENTER[sid] + angle / STEP) for sid, angle in zip(IK_JOINTS, angles_deg, strict=True)}
    raw[5] = round(CENTER[5] + (ROLL_DEG if roll is None else roll) / STEP)
    raw[6] = grip
    return raw


def learned_trim(iteration: int, tag: str = "", on_date: str = "") -> dict[int, dict[int, float]]:
    """前の回までに残ったずれから学んだ、止まる点ごとの指令の上乗せ[カウント]。

    学習 k 回目の上乗せ = 学習 k−1 回目の上乗せ − 学習 k−1 回目の指令で流したときの平均のずれ。
    学習 0 回目は「向きも考慮」の指令そのもの（上乗せ 0）。
    同じ動作をくり返すときにだけ使える。止まる点が変われば学び直しになる。
    on_date（YYYYMMDD）を与えると、その日の記録だけから学ぶ。別の日に、学んだ上乗せを固定して使うため。
    """
    if iteration <= 0:
        return {}
    previous = learned_trim(iteration - 1, tag, on_date)
    source = "directional" if iteration == 1 else f"learn{iteration - 1}"
    prefix = f"pick_place_{tag}_smooth" if tag else "pick_place_smooth"
    errors = defaultdict(lambda: defaultdict(list))
    for path in sorted((ROOT / "data" / "raw").glob(f"{prefix}_*_{source}*.csv")):
        if not (path.stem.endswith(f"_{source}") or f"_{source}_r" in path.stem):
            continue  # 名前の似た別の指令（例: learn1 と learn10）を混ぜない
        if on_date and f"_{on_date}_" not in path.stem:
            continue
        for row in csv.DictReader(path.open(encoding="utf-8")):
            sid = int(row["joint"])
            if sid in MEASURED_JOINTS:
                errors[int(row["index"])][sid].append(int(row["arrived"]) - int(row["wanted"]))
    if not errors:
        raise SystemExit(f"学習に使う記録がありません（{prefix}_*_{source}*.csv）")
    return {index: {sid: previous.get(index, {}).get(sid, 0.0) - statistics.fmean(values)
                    for sid, values in joints.items()}
            for index, joints in errors.items()}


def trim_profile(trim: dict[int, dict[int, float]], length: int) -> list[dict[int, float]]:
    """止まる点ごとの上乗せを、経路の全点に広げる。

    止まっている間（待ちの区間）は一定にし、その間の区間ではなだらかに変える。
    止まる直前に急に足すと、関節が折り返して摩擦の向きが変わり、着く位置そのものが変わるため。
    """
    _, stops = dense_wanted()
    dwell = max(1, round(DWELL_S / DT))
    anchors = [(0, {})]
    for index, _ in stops:
        anchors += [(index - dwell + 1, trim.get(index, {})), (index, trim.get(index, {}))]
    profile = []
    for i in range(length):
        after = next((k for k, (at, _) in enumerate(anchors) if at >= i), len(anchors) - 1)
        (a, ta), (b, tb) = anchors[max(0, after - 1)], anchors[after]
        w = 0.0 if b == a else min(1.0, max(0.0, (i - a) / (b - a)))
        profile.append({sid: (1 - w) * ta.get(sid, 0.0) + w * tb.get(sid, 0.0) for sid in MEASURED_JOINTS})
    return profile


def correct_points(wanted: list[dict[int, int]], directional: bool,
                   state: dict | None = None) -> tuple[list[dict[int, int]], dict]:
    """補正前の狙いの列 → 補正した列と、次の列へ持ち越す状態（dense_path の中身。2026-11-15 に切り出した）。

    状態は previous（前の狙い）、direction（関節ごとの最後に動いた向き）、friction（今の摩擦の補正量）。
    補正は、今と前の狙いだけで決まる（先の狙いを見ない）。列を区切って、状態を持ち越しながら順に通しても、
    一続きで通したのと同じ値になる。最初の列は state=None（前の狙い＝最初の点、向きなし、摩擦 0）。
    もう 1 つの持ち越し（前の補正後の点）は、分けるとき（split_from）に使う。
    """
    if state is None:
        state = {"previous": dict(wanted[0]), "direction": {}, "friction": {}}
    previous, direction, friction = dict(state["previous"]), dict(state["direction"]), dict(state["friction"])
    points = []
    for point in wanted:
        corrected = dict(point)
        for sid in MEASURED_JOINTS:
            torque = gravity_torque(point, sid)
            scale = COMP_SCALE.get(sid, 1.0)
            corrected[sid] += round(-GRAVITY_GAIN * torque * scale)
            if directional:
                if point[sid] != previous[sid]:
                    direction[sid] = 1 if point[sid] > previous[sid] else -1
                goal = direction.get(sid, 0) * (FRICTION_BASE + FRICTION_GAIN * abs(torque)) / 2 * scale
                # 折り返す所で補正の符号が一度に反転すると、指令が跳んで速度の上限を超える。
                # 1刻みに FRICTION_RAMP ずつ近づけ、数刻みかけて切り替える
                now = friction.get(sid, 0.0)
                now += max(-FRICTION_RAMP, min(FRICTION_RAMP, goal - now))
                friction[sid] = now
                corrected[sid] += round(now)
        points.append(corrected)
        previous = point
    return points, {"previous": dict(previous), "direction": direction, "friction": friction}


def dense_path(compensate: bool, directional: bool = False,
               trim: dict[int, dict[int, float]] | None = None,
               state: dict | None = None) -> list[dict[int, int]]:
    """経由点の間を直線で刻み、各点を生値に直す。止まらずに流すための列。

    刻み幅は先端の移動量で決める（関節角ではなく）。
    工具は常に真下向きのままなので、先端は直線を描く。

    compensate: 重力トルクから予測したずれを、指令値に先回りで足す。
    directional: さらに、その関節が動いてきた向きに応じて摩擦の半分を足し引きする。
        止まる位置は向きで変わる（ヒステリシス）。上がってきた関節は手前（下）で止まるので足し、
        下がってきた関節は引く。止まっている間は、最後に動いた向きを引き継ぐ。
    state: 補正の初めの状態（固定した待機から始めるときの、準備の終わりの状態）。None なら新しい状態から。
    """
    wanted, _ = dense_wanted()
    if not compensate:
        return [dict(point) for point in wanted]
    points, _ = correct_points(wanted, directional, state)
    if trim:
        for point, extra in zip(points, trim_profile(trim, len(points)), strict=True):
            for sid, value in extra.items():
                point[sid] += round(value)
    return points


def time_scaling(steps: int, dt: float = DT, ramp: float = RAMP_S,
                 ramp_out: float | None = None) -> list[float]:
    """区間の進み具合（0 → 1）を、dt ごとの点について返す。最後は必ず 1。

    linear は steps 刻みの一定の速さ。scurve は、一定の速さで steps 刻みかかる区間の両端に、
    ramp 秒（区間が短ければその半分まで）の加速と減速を余弦の形で足す。1 刻みの進みは linear を超えない。
    ramp_out を渡すと、終わりの減速だけをその長さにする（通過点で、次の区間の加速と重ねるとき）。
    """
    if PROFILE != "scurve":
        return [k / steps for k in range(1, steps + 1)]
    cruise = steps * dt  # 一定の速さで動いたときにかかる時間
    edge = ramp_edge(steps, ramp, dt)
    edge_out = edge if ramp_out is None else ramp_edge(steps, ramp_out, dt)
    total = cruise + (edge + edge_out) / 2
    speed = 1.0 / cruise

    def rise(t: float, length: float) -> float:  # 加速の間に進む量（速さ 0 → speed を余弦の形で）
        return speed * (t / 2 - length / (2 * math.pi) * math.sin(math.pi * t / length))

    def progress(t: float) -> float:
        if t <= edge:
            return rise(t, edge)
        if t >= total - edge_out:
            return 1.0 - rise(total - t, edge_out)
        return speed * (edge / 2 + (t - edge))

    count = math.ceil(total / dt - 1e-9)
    return [progress(total * k / count) for k in range(1, count)] + [1.0]


def ramp_edge(steps: int, ramp: float, dt: float = DT) -> float:
    """time_scaling（scurve）で、加速か減速にかける時間[秒]。区間が短ければ、一定の速さでかかる時間の半分まで。"""
    return min(ramp, steps * dt / 2)


def _blend_problems(legs) -> list[str]:
    """FLYBY・JOINT_LEGS の指定のうち、使えないもの（無い点、2 回出る名前、最初と最後の点、開け閉めする点、
    止まって待つ点・読む点）の説明。"""
    names = [label for label, _, _ in legs]
    found = []
    for label in sorted(FLYBY | JOINT_LEGS):
        if names.count(label) != 1:
            found.append(f"「{label}」は手順に {names.count(label)} 回ある（1 回だけ出る点を指定する）")
    for label in sorted(JOINT_LEGS):
        if names.count(label) == 1 and names.index(label) == 0:
            found.append(f"「{label}」は最初の点なので、そこへ向かう区間がない")
    for label in sorted(FLYBY):
        if names.count(label) != 1:
            continue
        k = names.index(label)
        if k in (0, len(names) - 1):
            found.append(f"「{label}」は最初か最後の点なので、止まらずには通れない")
        elif legs[k][2] != legs[k - 1][2]:
            found.append(f"「{label}」ではグリッパを開け閉めするので、止まらずには通れない")
        elif legs[k + 1][2] != legs[k][2]:
            # 重ねると、腕が止まりきる前に、次の区間で爪が開き（閉じ）始める（底に着く前に放す、など）
            found.append(f"「{label}」の次でグリッパを開け閉めするので、止まってからにする")
        elif (label == "保つ" or (label == "持ち上げる" and LIFT_HOLD_S > 0)
              or (label == "下ろす" and PLACE_HOLD_S > 0) or (_shown(label) and _shown(label)[5] > 0)):
            found.append(f"「{label}」は止まって待つ点なので、止まらずには通れない")
    return found


def _joint_pose(raw_a: dict[int, int], raw_b: dict[int, int], t: float) -> dict[int, int]:
    """関節をつなぐ区間の、進み具合 t（0 → 1）での生値。旋回だけは PAN_DELAY まで止めておき、そこから 3 次式で
    なめらかに動かす（動き出しと止まりの速さが 0）。どの関節も、両端の値の間にある。"""
    pan = t
    if PAN_DELAY:
        u = min(1.0, max(0.0, (t - PAN_DELAY) / (1.0 - PAN_DELAY)))
        pan = u * u * (3.0 - 2.0 * u)
    return {sid: round(raw_a[sid] + (raw_b[sid] - raw_a[sid]) * (pan if sid == 1 else t)) for sid in raw_a}


def dense_wanted() -> tuple[list[dict[int, int]], list[tuple[int, str]]]:
    """補正なしの、狙いの姿勢の列と、止まっている点（つかむ・置く・最後）の番号と説明。

    止まっている点でだけ位置を読む。動いている最中に読むと流れが途切れる。
    作り直すときは dense_wanted.cache_clear()（中身の _dense の覚えを消す）。
    """
    points, stops, _ = _dense()
    return points, stops


def dense_labels() -> list[str]:
    """dense_wanted の点ごとの、区間の名前（その区間の終わりの点の名前）。通過点で重ねた所は、前の区間の
    名前のまま。"""
    return _dense()[2]


@functools.cache
def _dense() -> tuple[list[dict[int, int]], list[tuple[int, str]], list[str]]:
    """dense_wanted と dense_labels の中身（1 回だけ作って覚えておく）。"""
    model, data = _scene()
    points, stops, labels, start = [], [], [], (0.0, -10.0, 35.0, 65.0)
    legs, tilt, twist = waypoints(), pitches(), rolls()
    names = [name for name, _, _ in legs]
    problems = _blend_problems(legs)
    if problems:
        raise ValueError("；".join(problems))
    own, edge_before = 0, 0.0  # 前の区間だけの点の数と、その減速の時間（次の区間を重ねられる長さ）
    for k, ((name_a, a, grip_a), (label, b, grip_b)) in enumerate(zip(legs[:-1], legs[1:], strict=True)):
        tilt_a, tilt_b = tilt[k], tilt[k + 1]
        roll_a, roll_b = twist[k], twist[k + 1]
        # 区間の両端を先に解き、どの関節も 1 刻みで MAX_STEP を超えないように刻み数を決める
        set_roll(model, data, roll_a)
        angles_a, _ = solve_ik(model, data, list(a), start_deg=start, pitch_deg=tilt_a)
        set_roll(model, data, roll_b)
        angles_b, _ = solve_ik(model, data, list(b), start_deg=angles_a, pitch_deg=tilt_b)
        raw_a, raw_b = to_raw(angles_a, grip_a, roll_a), to_raw(angles_b, grip_b, roll_b)
        fast = SPEED_FACTOR * (TRAVEL_SPEED if label in TRAVEL_LEGS else 1.0)
        if label.startswith("見せる"):
            fast = min(SPEED_FACTOR, CAREFUL_SPEED)
        placing = "運ぶ" in names and k + 1 > names.index("運ぶ") and label in ("下ろす", "離れる", "退避")
        if placing and PLACE_SPEED is not None:
            fast = min(fast, PLACE_SPEED)
        steps = max(2, math.ceil(math.dist(a, b) / (STEP_MM * fast)))
        for sid in raw_a:
            steps = max(steps, math.ceil(abs(raw_b[sid] - raw_a[sid]) / (MAX_STEP[sid] * fast)))
        if label == "閉じる" and CLOSE_NEAR is not None:
            steps = max(steps, math.ceil(abs(raw_b[6] - raw_a[6]) / (CLOSE_RATE * DT)))
        joint = label in JOINT_LEGS
        if joint and PAN_DELAY:
            # 旋回は、区間の (1 - PAN_DELAY) の間に 3 次式で動く。いちばん速い所は、その間の平均の 1.5 倍
            steps = max(steps, math.ceil(1.5 * abs(raw_b[1] - raw_a[1])
                                         / ((1.0 - PAN_DELAY) * MAX_STEP[1] * fast)))
        segment = []
        for t in time_scaling(steps, ramp=BLEND_S if name_a in FLYBY else RAMP_S,
                              ramp_out=BLEND_S if label in FLYBY else None):
            if joint:
                segment.append(_joint_pose(raw_a, raw_b, t))
                continue
            target = [a[i] + (b[i] - a[i]) * t for i in range(3)]
            pitch = tilt_a + (tilt_b - tilt_a) * t
            roll = roll_a + (roll_b - roll_a) * t
            set_roll(model, data, roll)
            angles, _ = solve_ik(model, data, target, start_deg=start, pitch_deg=pitch)
            segment.append(to_raw(angles, round(grip_a + (grip_b - grip_a) * t), roll))
            start = angles
        if joint:
            start = angles_b
        # 始めの点が通過点なら、この区間の加速を、前の区間の減速に重ねる（それぞれの動きの量を足す）。重なりの
        # あとの点は、前の区間の終わりの姿勢に、この区間の動きの量を足したもの（もとの区間の道そのもの）
        overlap = 0
        if name_a in FLYBY:
            overlap = max(0, min(round(min(edge_before, ramp_edge(steps, BLEND_S)) / DT),
                                 len(segment) - 1, own - 1))
        end = dict(points[-1]) if points else dict(raw_a)
        for i, pose in enumerate(segment):
            if not overlap:  # 重ねない区間は、逆運動学の答えをそのまま使う（今までと同じ）
                points.append(pose)
                labels.append(label)
                continue
            moved = {sid: pose[sid] - raw_a[sid] for sid in pose}
            if i < overlap:
                at = len(points) - overlap + i
                points[at] = {sid: points[at][sid] + moved[sid] for sid in moved}
            else:
                points.append({sid: end[sid] + moved[sid] for sid in moved})
                labels.append(label)
        own = len(segment) - overlap
        edge_before = ramp_edge(steps, BLEND_S) if label in FLYBY else 0.0
        if grip_a != grip_b and label != "寄せる":
            # 閉じ切る／開き切るまで、同じ姿勢を送り続けて待つ。
            # 待たずに次へ移ると、つかみ切る前に持ち上げてしまう
            _hold(points, labels, stops, DWELL_S, label, label)
        if label == "保つ":
            _hold(points, labels, stops, HOLD_S, label, label)
        if label == "持ち上げる" and LIFT_HOLD_S > 0:
            _hold(points, labels, stops, LIFT_HOLD_S, label, label)
        if _shown(label) and _shown(label)[5] > 0:
            _hold(points, labels, stops, _shown(label)[5], label, label)
        if placing and label == "下ろす" and PLACE_HOLD_S > 0:
            _hold(points, labels, stops, PLACE_HOLD_S, label, "放す前")
    # 最後も止まってから読む。動き終わる前に読むと、追従の遅れをずれと取り違える
    _hold(points, labels, stops, DWELL_S, legs[-1][0], legs[-1][0])
    if START_POSE is not None and FROM is None:
        # 固定した待機から始める：その 6 値を狙い 0 にし、旧狙い 0 の手前までの点を前に足す
        # （後ろは今までの列のまま）
        prefix, names_before = start_leg(START_POSE, points[0])
        points, labels = [*prefix, *points], [*names_before, *labels]
        stops = [(index + len(prefix), name) for index, name in stops]
    return points, stops, labels


def _joint_line(a: dict[int, int], b: dict[int, int], fast: float) -> list[dict[int, int]]:
    """a から b へ、関節をそのままつなぐ点（a は含めず、b で終わる）。どの関節も 1 刻みで MAX_STEP × fast を
    超えない刻み数にし、両端で止まる形（time_scaling）にする。旋回の遅らせはしない。"""
    steps = max(2, max(math.ceil(abs(b[sid] - a[sid]) / (MAX_STEP[sid] * fast)) for sid in a))
    return [{sid: round(a[sid] + (b[sid] - a[sid]) * t) for sid in a} for t in time_scaling(steps)]


def start_leg(start: dict[int, int], first: dict[int, int]) -> tuple[list[dict[int, int]], list[str]]:
    """固定した待機（start）を狙い 0 にし、旧狙い 0（first）の手前までの点と、その手順名。first そのものは
    入れない（そこから先は今までの列のまま。first では止まってから次の区間が始まる）。"""
    leg = _joint_line(start, first, SPEED_FACTOR)[:-1]
    return [dict(start), *leg], [START_LABEL] + [START_LEG] * len(leg)


def prep_targets(current: dict[int, int], start: dict[int, int],
                 offsets: dict[int, int]) -> list[dict[int, int]]:
    """準備の狙いの列（記録の外）：今の姿勢 → 手前の点（start に offsets を足した所）→ start。
    手前の点を通すので、start へはいつも同じ向きから入る（片側位置決め）。
    どの区間も関節をつなぎ、両端で止まる。"""
    before = {sid: start[sid] + offsets.get(sid, 0) for sid in start}
    return [dict(current), *_joint_line(current, before, SPEED_FACTOR),
            *_joint_line(before, start, SPEED_FACTOR)]


def settle(wanted: list[dict[int, int]], directional: bool,
           limit: int = 100) -> tuple[list[dict[int, int]], dict]:
    """最後の狙いで止まったまま、摩擦の補正が落ち着くまで、同じ狙いを足す。correct_points は、
    同じ狙いが続いても、摩擦の補正を 1 刻みに FRICTION_RAMP まで目標へ近づける。落ち着いたら、
    最後の 2 つの指令は同じになる。戻り値は、足したあとの狙いの列と、終わりの補正の状態
    （本体の流れの初めの状態にする）。"""
    out = [dict(point) for point in wanted]
    _, state = correct_points(out, directional)
    for _ in range(limit):
        before = dict(state["friction"])
        _, state = correct_points([out[-1]], directional, state)
        out.append(dict(out[-1]))
        if state["friction"] == before:
            return out, state
    raise ValueError(f"摩擦の補正が {limit} 刻みで落ち着きません")


def save_state(path: Path, state: dict, **extra) -> None:
    """補正の状態（前の狙い・関節ごとの向き・摩擦の補正量）を JSON に書く。関節の番号は文字列のキー。"""
    keys = ("previous", "direction", "friction")
    data = {key: {str(sid): value for sid, value in state[key].items()} for key in keys}
    path.write_text(json.dumps({**data, **extra}, ensure_ascii=False, indent=1), encoding="utf-8")


def load_state(path: Path) -> dict:
    """save_state で書いた補正の状態を読む（関節の番号を数に戻す）。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = ("previous", "direction", "friction")
    return {key: {int(sid): value for sid, value in data[key].items()} for key in keys}


def load_start_pose(path: Path) -> dict:
    """開始の姿勢のファイル（data/raw/start_pose_*.json）を読み、START_POSE などに入れる値を返す。"""
    import episode_log as el

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ints = lambda block: {int(sid): int(value) for sid, value in block.items()}  # noqa: E731
    return {"pose": ints(data["raw"]), "offsets": ints(data.get("approach_offsets", {})),
            "tolerance": ints(data.get("tolerance", {})),
            "info": {"id": data["id"], "file": Path(path).name, "sha256": el.sha256(Path(path)),
                     "raw": data["raw"], "approach_offsets": data.get("approach_offsets", {}),
                     "tolerance": data.get("tolerance", {})}}


def _hold(points: list, labels: list, stops: list, seconds: float, leg: str, name: str) -> None:
    """最後の姿勢を seconds 秒ぶん送り続けて待ち、止まった所を、name の名前で位置を読む点にする。"""
    count = max(1, round(seconds / DT))
    points.extend(dict(points[-1]) for _ in range(count))
    labels.extend([leg] * count)
    stops.append((len(points) - 1, name))


dense_wanted.cache_clear = _dense.cache_clear  # 呼ぶ側（gain_sweep.py など）は、作り直すときにこれを呼ぶ


def dense_problems(limit: int = 5) -> list[str]:
    """送る点の列（dense_wanted。狙いの姿勢）の 1 点ずつで、腕と物（OBSTACLES と EXTRA）の距離を見る。
    HELD_SHIFT があれば、閉じてから置く側の「運ぶ」へ向かい始めるまでの間、持ったチューブと、机・EXTRA・
    HELD_EXTRA の距離も見る。通らない点の説明を、limit 個まで返す（全部通れば空）。

    経由点の間の検査（check_path）は、経由点どうしを関節の直線でつないだ道を見るので、関節をつなぐ区間で
    旋回を遅らせた道や、通過点で角を丸めた道は見ていない。ここでは、実際に送る点そのものを見る（隣り合う点は
    1 刻み分しか離れていない）。腕は check_path と同じく、始めから clear より近い物には、始めより近づかない
    動きだけを許す。持ったチューブは、つかんだ所では机や隣のチューブに触れているので、それまでにいちばん
    離れた距離（HELD_CLEAR_MM まで）より近づかないことを求める（一度離れたら、もう近づかない）。"""
    import pick_tube  # 持ったチューブの形。pick_tube がこのファイルを読むので、ここで読む

    wanted, stops = dense_wanted()
    labels = dense_labels()
    obstacles = OBSTACLES + tuple(EXTRA)
    model = scene(obstacles)
    data = mujoco.MjData(model)

    def pose(point: dict[int, int]) -> None:
        for name, angle in raw_to_angles(point).items():
            data.qpos[model.joint(name).qposadr] = math.radians(angle)
        mujoco.mj_forward(model, data)

    found = []
    pose(wanted[0])
    need = [min(item["clear"], gap - 1.0)
            for item, gap in zip(obstacles, clearances(model, data, obstacles), strict=True)]
    names = [label for label, _, _ in waypoints()]
    carried, held_from = set(), None
    if HELD_SHIFT is not None and "閉じる" in names and "運ぶ" in names:
        carried = set(names[names.index("閉じる") + 1:names.index("運ぶ")])
        held_from = next((index for index, label in stops if label == "閉じる"), None)
    checked = [i for i, label in enumerate(labels)
               if held_from is not None and i >= held_from and label in carried]
    cap_up = 1.0
    if checked:  # 蓋の向き：運び終わり（起こしきった所）で上を向く側
        pose(wanted[checked[-1]])
        cap_up = 1.0 if pick_tube._held_from_qpos(model, data)[0][2] > 0 else -1.0
    near_things = [*EXTRA, *HELD_EXTRA]
    farthest: dict[str, float] = {}
    for index, point in enumerate(wanted):
        pose(point)
        for item, gap, low in zip(obstacles, clearances(model, data, obstacles), need, strict=True):
            if gap < low:
                found.append(f"{index} 点目（{labels[index]}）で、腕が{item['name']}まで {gap:.0f} mm"
                             f"（{item['clear']:.0f} mm 以上離す）")
        if index in checked:
            centres, radius = pick_tube.held_tube_spheres(model, data, HELD_SHIFT, cap_up)
            gaps = {"机": float((centres[:, 2] - radius).min())}
            gaps |= {item["name"]: float((surface_distance(centres, item) - radius).min())
                     for item in near_things}
            for name, gap in gaps.items():
                best = farthest.setdefault(name, gap)
                if gap < min(HELD_CLEAR_MM, best - 1.0):
                    found.append(f"{index} 点目（{labels[index]}）で、持ったチューブが{name}まで {gap:.0f} mm"
                                 f"（{HELD_CLEAR_MM:.0f} mm 以上離す。それまでにいちばん離れたのは "
                                 f"{best:.0f} mm）")
                farthest[name] = max(best, gap)
        if len(found) >= limit:
            break
    return found[:limit]


def build(compensate: bool = False) -> list[tuple[str, dict[int, int], float, float]]:
    """経由点を生値に直す。戻り値: (説明, 指令する生値, IK残差, 狙いの先端の高さ)。

    compensate のときは、重力トルクから予測したずれを指令値に先回りで足す。
    高さは「狙い」の姿勢で評価する（補正後の指令値ではなく）。
    """
    model, data = _scene()
    poses, start = [], (0.0, -10.0, 35.0, 65.0)
    for (label, target, grip), tilt, roll in zip(waypoints(), pitches(), rolls(), strict=True):
        set_roll(model, data, roll)
        angles, error = solve_ik(model, data, list(target), start_deg=start, pitch_deg=tilt)
        raw = to_raw(angles, grip, roll)
        height, _ = inspect(model, data, raw)
        if compensate:
            for sid, delta in corrections_for(raw).items():
                raw[sid] += delta
        poses.append((label, raw, error, height))
        start = angles
    return poses


def approach(start: dict[int, int], first: dict[int, int],
             floor: float) -> list[tuple[int, int, float]]:
    """最初の経由点まで、1関節ずつ動かす計画。伏せた姿勢から起こす場合に要る。

    複数関節を一度に動かすと、途中で顎が机をなぞることがある。
    1関節ずつなら、各段階を検査できる。
    """
    orders = ((2, 3, 4, 1, 5, 6), (3, 2, 4, 1, 5, 6), (4, 2, 3, 1, 5, 6), (2, 4, 3, 1, 5, 6))
    failures = []
    for order in orders:
        moves, current, ok_all = [], dict(start), True
        for servo_id in order:
            if current.get(servo_id) == first[servo_id]:
                continue
            ok, problems, lowest = check_path(current, {servo_id: first[servo_id]}, floor=floor)
            if not ok:
                failures.append(f"順番 {order}: ID={servo_id} で " + problems[0])
                ok_all = False
                break
            moves.append((servo_id, first[servo_id], lowest))
            current = {**current, servo_id: first[servo_id]}
        if ok_all:
            return moves
    raise SystemExit("最初の姿勢へ行ける順番が見つかりません:\n  " + "\n  ".join(failures))


def tip_mm(raw: dict[int, int]) -> np.ndarray:
    """生値の姿勢から、先端の位置[mm]。"""
    model, data = _scene()
    for name, angle in raw_to_angles(raw).items():
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    mujoco.mj_kinematics(model, data)
    return data.site("gripperframe").xpos.copy() * 1000


def comp_scale(gains: dict[int, int], base: int = BASE_P) -> dict[int, float]:
    """P を変えた関節の、補正量の倍率（base/P）。"""
    return {sid: round(base / gain, 4) for sid, gain in gains.items() if gain != base}


def split_path(points: list[dict[int, int]], parts: int) -> list[dict[int, int]]:
    """隣り合う点の間を parts 個に割る。i 番目の点は parts × i 番目になる。

    止まっている間（同じ点の並び）の長さは、時間にすると変わらない。
    """
    if parts <= 1:
        return [dict(p) for p in points]
    out = []
    for a, b in zip(points[:-1], points[1:], strict=True):
        out += [{sid: round(a[sid] + (b[sid] - a[sid]) * k / parts) for sid in a} for k in range(parts)]
    return out + [dict(points[-1])]


def split_from(previous: dict[int, int] | None, points: list[dict[int, int]],
               parts: int) -> list[dict[int, int]]:
    """前の列の最後に送った点（補正後）から続けて割る。前の点そのものは含めない（もう送ってある）。
    previous が None（最初の列）なら split_path と同じ。
    区切って順に足すと、一続きで割ったのと同じ列になる。"""
    if previous is None:
        return split_path(points, parts)
    return split_path([previous, *points], parts)[1:]


def stream_speeds(points: list[dict[int, int]], dt: float = DT, margin: float = STREAM_MARGIN,
                  floor: int = STREAM_FLOOR, ceiling: int = SMOOTH_SPEED) -> list[dict[int, int]]:
    """点ごとに、その区間で要る速さ[カウント/秒]。

    k 番目の点を送った時、サーボは k−1 番目の点の近くにいて、次の点を送るまでの dt で k 番目に着けばよい。
    """
    speeds = []
    for k, point in enumerate(points):
        before = points[k - 1] if k else point
        speeds.append({sid: max(floor, min(ceiling, math.ceil(abs(point[sid] - before[sid]) / dt * margin)))
                       for sid in point})
    return speeds


def save_trace(trace: list, dense: list[dict[int, int]], name: str) -> Path:
    """流している最中に読んだ位置を、送った目標と並べて残す。"""
    out, run = ROOT / "data" / "raw" / f"{name}.csv", 2
    while out.exists():
        out, run = ROOT / "data" / "raw" / f"{name}_r{run}.csv", run + 1
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t", "step", "phase", "joint", "goal", "position"])
        for t, step, phase, positions in trace:
            for sid, value in sorted(positions.items(), key=lambda item: int(item[0])):
                writer.writerow([t, step, phase, sid, dense[step][int(sid)], value])
    return out


RECORD_PRE_READS = 3  # 記録のとき、最初の指令より前に読む回数（trajectory.py の pre_reads）


def record_plan(folder: Path, planned: list[dict[int, int]], args, speed: int, acceleration: int) -> None:
    """流す前に：計画（0.06 秒刻みの補正前の狙いと手順名）と、補正の定数・初めの状態を、記録に残す。"""
    import episode_log as el
    from safe_move import MAPPING_PATH

    labels = dense_labels()
    labels = labels if len(labels) == len(planned) else [""] * len(planned)
    el.write_rows(folder / "targets_plan.csv", el.PLAN_FIELDS,
                  [{"target_index": i, "label": label, **{f"q{sid}": p[sid] for sid in el.JOINT_IDS}}
                   for i, (p, label) in enumerate(zip(planned, labels, strict=True))])
    compensated = [sid for sid in el.JOINT_IDS if args.compensate and sid in MEASURED_JOINTS]
    el.update_meta(
        folder, execution_mode="continuous", target_dt_ns=round(DT * 1e9),
        send_dt_ns=round(DT / args.split * 1e9),
        targets_planned=len(planned),
        controller_config={
            "compensate": args.compensate, "directional": args.directional, "trim": bool(args.learn),
            "gravity_gain": GRAVITY_GAIN, "friction_base": FRICTION_BASE, "friction_gain": FRICTION_GAIN,
            "friction_ramp": FRICTION_RAMP, "comp_scale": {str(k): v for k, v in COMP_SCALE.items()},
            "compensated_joints": compensated, "split": args.split, "dt_s": DT, "send_dt_s": DT / args.split,
            "stream": args.stream, "speed": speed, "acceleration": acceleration,
            "stream_p_gains": None if args.keep_gains else {str(k): v for k, v in GAINS.items()},
            "max_step": {str(k): v for k, v in MAX_STEP.items()},
            "angle_mapping": {"path": Path(MAPPING_PATH).name, "sha256": el.sha256(Path(MAPPING_PATH))}},
        # 経路の作り方（狙いの列の速さと形を決めるもの）。controller_config の speed・acceleration はサーボへ
        # 書く値で、ここの速さではない。pace は実際に使った 1 刻みの上限（auto-pace で下げたらその値）
        path_config={
            "smooth_speed": SMOOTH_SPEED, "speed_factor": SPEED_FACTOR, "profile": PROFILE, "ramp_s": RAMP_S,
            "blend_s": BLEND_S, "flyby": sorted(FLYBY), "joint_legs": sorted(JOINT_LEGS),
            "pan_delay": PAN_DELAY,
            "pace": MAX_STEP[1], "auto_pace": bool(getattr(args, "auto_pace", False)),
            "max_step": {str(k): v for k, v in MAX_STEP.items()},
            "travel_speed": TRAVEL_SPEED, "travel_legs": list(TRAVEL_LEGS), "careful_speed": CAREFUL_SPEED,
            "place_speed": PLACE_SPEED, "close_rate": CLOSE_RATE, "close_near": CLOSE_NEAR,
            "dwell_s": DWELL_S, "hold_s": HOLD_S, "lift_hold_s": LIFT_HOLD_S, "place_hold_s": PLACE_HOLD_S,
            "step_mm": STEP_MM, "dt_s": DT},
        correction_initial_state=initial_state_record(planned, compensated),
        **({"policy_start": START_INFO} if START_POSE is not None else {}))


def initial_state_record(planned: list[dict[int, int]], compensated: list[int]) -> dict:
    """meta の correction_initial_state：補正の初めの状態。kind は fresh（新しい状態）か、
    carried（固定した待機へ入る準備の終わりの状態を持ち越した）。
    どちらも、最初の点そのものを送る（split_path の 0 番）。"""
    import episode_log as el

    ids = list(el.JOINT_IDS)
    if START_STATE is None:
        return {"kind": "fresh", "joint_ids": ids, "previous_target": [planned[0][sid] for sid in ids],
                "direction": [0 if sid in compensated else None for sid in ids],
                "friction": [0.0 if sid in compensated else None for sid in ids],
                "previous_corrected": None,
                "note": "一続きの 1 列。前の狙い＝最初の点、向きなし（0）、摩擦 0。"
                        "最初の点そのものを送る（前の補正後の点はない）。"
                        "null は補正しない関節（グリッパ）。directional=false なら向きと摩擦は使わない"}
    direction, friction = START_STATE["direction"], START_STATE["friction"]
    return {"kind": "carried", "joint_ids": ids,
            "previous_target": [START_STATE["previous"].get(sid) for sid in ids],
            "direction": [direction.get(sid, 0) if sid in compensated else None for sid in ids],
            "friction": [friction.get(sid, 0.0) if sid in compensated else None for sid in ids],
            "previous_corrected": None,
            "note": "固定した待機へ入る準備（pick_place_run --go-start）の終わりの状態から始めた。"
                    "準備の最後に、摩擦の補正が落ち着くまで止まっているので、"
                    "最初の点の補正後の指令は、準備の最後の指令と同じ。"
                    "最初の点そのものを送る。null は補正しない関節（グリッパ）"}


def pose_from_json(text: str) -> dict[int, int]:
    """'{"1": 2429, ...}' → {1: 2429, ...}。"""
    return {int(sid): int(value) for sid, value in json.loads(text).items()}


def stream_points(dense: list[dict[int, int]], args) -> dict:
    """刻んだ指令の列を Pi の trajectory.py で流し、その結果（JSON）を返す。
    止まる点では読まない（準備で使う）。"""
    dt = DT / args.split
    local = Path("/tmp/so101_trajectory.json")
    message = {"points": [{str(k): v for k, v in p.items()} for p in dense], "sample": [], "log": False}
    if args.stream == "matched":
        message["speeds"] = [{str(k): v for k, v in s.items()} for s in stream_speeds(dense, dt)]
    if not args.keep_gains:
        message["gains"] = {str(k): v for k, v in GAINS.items()}
    speed, acceleration = (0, FREE_ACCEL) if args.stream == "free" else (SMOOTH_SPEED, SMOOTH_ACCEL)
    local.write_text(json.dumps(message))
    send_to_pi(local, "trajectory_points.json")
    result = subprocess.run(
        pi(f"~/so101-venv/bin/python ~/trajectory.py ~/trajectory_points.json {dt} {speed} {acceleration}"),
        capture_output=True, text=True)
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        why = result.stderr.strip() or result.stdout.strip() or "trajectory.py が途中で止まりました"
        raise SystemExit(why) from None


def go_start(args) -> None:
    """準備（記録の外）：今の姿勢 → 手前の点 → 開始の姿勢、と流し、摩擦の補正が落ち着くまで止まる。
    どの区間も関節をつなぐので、safe_move.check_path（関節を直線でつなぐ道の検査）で区間ごとに見る。
    --run のときは、終わりの補正の状態を --state-out に書く（本体の流れの初めの状態にする）。"""
    current = pose_from_json(args.pose_now) if args.pose_now else read_raw()
    print(f"現在: {current}")
    before = {sid: START_POSE[sid] + START_OFFSETS.get(sid, 0) for sid in START_POSE}
    problems = []
    for name, a, b in (("手前の点へ", current, before), ("開始の姿勢へ", before, START_POSE)):
        ok, found, lowest = check_path(a, b, floor=args.floor, extra=EXTRA)
        print(f"  {name:<10} 検査 {'合格' if ok else '不合格'}（先端の最低 {lowest:.1f} mm）")
        if not ok:
            problems.append(f"{name}: {found[0]}")
    wanted = prep_targets(current, START_POSE, START_OFFSETS)
    held, state = settle(wanted, args.directional) if args.compensate else (wanted, None)
    points = correct_points(held, args.directional)[0] if args.compensate else held
    dense = split_path(points, args.split)
    rate = max(abs(b[sid] - a[sid]) for a, b in zip(dense[:-1], dense[1:], strict=True) for sid in a)
    rate /= DT / args.split
    if rate > SMOOTH_SPEED:
        problems.append(f"指令が速度の上限を超える（毎秒 {rate:.0f} > {SMOOTH_SPEED} カウント）")
    seconds = len(dense) * DT / args.split
    print(f"準備：{len(wanted)} 点、止まって待つ {len(held) - len(wanted)} 点、想定 {seconds:.1f} 秒、"
          f"最後の指令 {points[-1]}")
    if problems:
        print("準備の道が通りませんでした。動かしません:")
        for problem in problems:
            print("  -", problem)
        raise SystemExit(1)
    if not args.run:
        print("確認のみです。実行するには --run を付けてください")
        return
    hold_all()
    result = stream_points(dense, args)
    if args.state_out:
        save_state(args.state_out, state or {"previous": dict(START_POSE), "direction": {}, "friction": {}},
                   last_command={str(k): v for k, v in points[-1].items()}, holds=len(held) - len(wanted),
                   current={str(k): v for k, v in current.items()}, start_pose=START_INFO,
                   elapsed_s=result.get("elapsed"), late_steps=result.get("late_steps"))
    print(f"準備を終えました：{result.get('points')} 点、{result.get('elapsed')} 秒、"
          f"遅れ {result.get('late_steps')}")


def record_result(folder: Path, planned: list[dict[int, int]], result) -> None:
    """流したあとに（途中で止まっても）：送った狙いだけを decision_ns 付きで targets.csv に書き、
    結果を meta に足す。"""
    import episode_log as el

    sent = el.read_rows(folder / "sent.csv")
    rows = el.target_rows(planned, el.decision_times(sent))
    el.write_rows(folder / "targets.csv", el.TARGET_FIELDS, rows)
    try:
        record = json.loads(result.stdout)
    except json.JSONDecodeError:
        record = {}
    el.update_meta(folder, stream_result={
        "returncode": result.returncode, "points": record.get("points"), "elapsed_s": record.get("elapsed"),
        "late_steps": record.get("late_steps"), "record": record.get("record"), "sent_rows": len(sent),
        "targets_sent": len(rows), "error": "" if record else (result.stderr or result.stdout)[-800:]})


def run_smooth(dense: list[dict[int, int]], args) -> None:
    """刻んだ経路を流し、つかむ・置く・最後の点で位置を読んで、狙いとの差を出す。"""
    wanted, stops = dense_wanted()
    planned = [dict(p) for p in wanted]  # 0.06 秒刻みの補正前の狙い（記録用）
    wanted = split_path(wanted, args.split)
    stops = [(index * args.split, label) for index, label in stops]
    dt = DT / args.split
    local = Path("/tmp/so101_trajectory.json")
    message = {"points": [{str(k): v for k, v in p.items()} for p in dense],
               "sample": [index for index, _ in stops], "log": args.stream_log,
               "log_phases": [1 / 3, 2 / 3] if args.split == 1 else [0.5]}
    if args.stream == "matched":
        message["speeds"] = [{str(k): v for k, v in s.items()} for s in stream_speeds(dense, dt)]
    if not args.keep_gains:
        message["gains"] = {str(k): v for k, v in GAINS.items()}
    speed, acceleration = (0, FREE_ACCEL) if args.stream == "free" else (SMOOTH_SPEED, SMOOTH_ACCEL)
    folder = Path(args.record_dir) if args.record_dir else None
    if folder is not None:
        record_plan(folder, planned, args, speed, acceleration)
        message["record"] = {"dir": str(folder), "parts": args.split, "pre_reads": RECORD_PRE_READS,
                             "flush_every": 25}
        message["log"] = True
    local.write_text(json.dumps(message))
    send_to_pi(local, "trajectory_points.json")
    result = subprocess.run(
        pi(f"~/so101-venv/bin/python ~/trajectory.py ~/trajectory_points.json {dt} {speed} {acceleration}"),
        capture_output=True, text=True)
    if folder is not None:
        record_result(folder, planned, result)
    try:
        record = json.loads(result.stdout)
    except json.JSONDecodeError:
        print(result.stdout.strip() or result.stderr.strip())
        return
    print(f"{record['points']} 点、{record['elapsed']} 秒、遅れ {record['late_steps']}、送り方 {args.stream}"
          + (f"、流す間の P {record['gains']}" if record.get("gains") else ""))

    variant = (f"learn{args.learn}" if args.learn else
               "directional" if args.directional else ("gravity" if args.compensate else "none"))
    rows = []
    print(f"\n{'止まる点':<10}{'先端のずれ':>10}   関節ごとのずれ[カウント]（実測 − 狙い）")
    for index, label in stops:
        sample = record["samples"].get(str(index))
        if not sample or any(v is None for v in sample.values()):
            print(f"{label:<10} 読めませんでした")
            continue
        arrived = {int(k): v for k, v in sample.items()}
        error = float(np.linalg.norm(tip_mm(arrived) - tip_mm(wanted[index])))
        print(f"{label:<10}{error:8.2f} mm   "
              + " ".join(f"ID{s}:{arrived[s] - wanted[index][s]:+d}" for s in MEASURED_JOINTS))
        for sid in sorted(arrived):
            rows.append({"measured_at": date.today().isoformat(), "variant": variant, "stream": args.stream,
                         "index": index, "label": label, "joint": sid,
                         "wanted": wanted[index][sid], "commanded": dense[index][sid],
                         "arrived": arrived[sid], "tip_error_mm": round(error, 2)})
    if rows:
        # くり返したときに上書きしないよう、2回目以降は _r2, _r3 … を付ける。
        # 別の軌道は名前を分ける（止まる点の番号が軌道ごとに違うため、混ぜて集計できない）
        prefix = f"pick_place_{args.tag}_smooth" if args.tag else "pick_place_smooth"
        base = f"{prefix}_{date.today():%Y%m%d}_{variant}"
        out, run = ROOT / "data" / "raw" / f"{base}.csv", 2
        while out.exists():
            out, run = ROOT / "data" / "raw" / f"{base}_r{run}.csv", run + 1
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n書きました: {out}")
        if record.get("trace"):
            tag = f"{args.tag}_" if args.tag else ""
            name = f"stream_{tag}{date.today():%Y%m%d}_{variant}_{args.stream}"
            name += f"_dt{round(dt * 1000)}ms" if args.split > 1 else ""
            print(f"書きました: {save_trace(record['trace'], dense, name)}")


def main() -> None:
    global CAREFUL_SPEED, CLOSE_NEAR, CLOSE_RATE
    global FLYBY, JOINT_LEGS, PAN_DELAY, BLEND_S, PLACE_HOLD_S, EXTRA, HELD_SHIFT, HELD_EXTRA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="実際に動かす（既定は確認のみ）")
    parser.add_argument("--floor", type=float, default=FLOOR_MM, help="先端の最低高さ[mm]")
    parser.add_argument("--compensate", action="store_true",
                        help="重力トルクから予測したずれを、指令値に先回りで足す")
    parser.add_argument("--smooth", action="store_true",
                        help="経由点の間を刻んで、止まらずに流す")
    parser.add_argument("--learn", type=int, default=0, metavar="回",
                        help="前の回までに残ったずれを学んで上乗せする（学習の回数。--directional を含む）")
    parser.add_argument("--directional", action="store_true",
                        help="流すとき、動いてきた向きに応じて摩擦の半分も足す（--compensate を含む）")
    parser.add_argument("--pick", type=float, nargs=2, metavar=("前", "横"),
                        help="つかむ位置[mm]。旋回軸からの前方と横（既定 180 -70）")
    parser.add_argument("--place", type=float, nargs=2, metavar=("前", "横"),
                        help="置く位置[mm]。旋回軸からの前方と横（既定 180 70）")
    parser.add_argument("--standby", type=float, nargs=2, metavar=("前", "横"),
                        help="待機する位置[mm]（既定は、つかむ場所と同じ前後で中心線の上）")
    parser.add_argument("--show", type=float, nargs=6, action="append", default=[],
                        metavar=("前", "横", "高さ", "傾き", "ひねり", "秒"),
                        help="運ぶ途中で、この位置・傾き・ひねりにして、この秒数だけ止まる（何度でも書ける）")
    parser.add_argument("--speed", type=float, default=1.0, metavar="倍",
                        help="動き全体を速くする倍率（既定 1）。指令の速さの上限（毎秒 400）にも掛ける")
    parser.add_argument("--clear-place", type=float, metavar="高さ",
                        help="置く側で、運ぶ・抜くときの先端の高さ[mm]（既定は --clear と同じ）")
    parser.add_argument("--open-place", type=int, metavar="生値",
                        help="放すときのグリッパの生値（既定は全開 2700）。少しだけ開くとき")
    parser.add_argument("--away", type=float, nargs=2, metavar=("前", "横"),
                        help="放したあと、上へ抜く前に、この量[mm]だけ横へ離れる")
    parser.add_argument("--place-speed", type=float, metavar="倍",
                        help="置く側で下ろす・離れる・抜く区間の速さの上限（既定は全体と同じ）")
    parser.add_argument("--careful", type=float, default=CAREFUL_SPEED, metavar="倍",
                        help="持った物の向きを変える区間（--show の点へ向かう区間）の速さの上限（既定 1.5）")
    parser.add_argument("--travel", type=float, default=1.0, metavar="倍",
                        help="物から離れた区間（待機との行き来、運ぶ途中）を速くする倍率（既定 1）")
    parser.add_argument("--standby-end", type=float, nargs=2, metavar=("前", "横"),
                        help="終わりに待機する位置[mm]（既定は --standby と同じ）")
    parser.add_argument("--via", type=float, nargs=3, metavar=("前", "横", "高さ"),
                        help="持ち上げたあと、置く場所の上へ行く前に通る点[mm]")
    parser.add_argument("--pitch-pick", type=float, default=0.0, metavar="度",
                        help="つかむ側で、工具を前へ傾ける角度（既定 0 ＝真下）。真下のままでは届かないとき")
    parser.add_argument("--pitch-place", type=float, default=0.0, metavar="度",
                        help="置く側で、工具を前へ傾ける角度（既定 0）")
    parser.add_argument("--place-height", type=float, metavar="高さ",
                        help="置くときの先端の高さ[mm]（既定は --grasp と同じ）。傾けて置くときは上げる")
    parser.add_argument("--push", type=float, nargs=4, metavar=("前", "横", "前", "横"),
                        help="つかまずに押す。爪を閉じたまま、始点に下ろして終点まで水平に動かす[mm]。"
                             "高さは --grasp、ひねりは --roll。--standby と --tag が要る")
    parser.add_argument("--standby-height", type=float, metavar="高さ",
                        help="待機の先端の高さ[mm]（既定は --clear と同じ）")
    parser.add_argument("--lift-hold", type=float, default=0.0, metavar="秒",
                        help="持ち上げたあとに止まる時間。止まった所でグリッパの位置を読み、つかめているかを見る")
    parser.add_argument("--auto-pace", action="store_true",
                        help="指令が速度の上限を超えるときだけ、1 刻みの上限を自動で下げる（遅くする）")
    parser.add_argument("--max-step", type=int, metavar="カウント",
                        help="腕の関節が 1 刻みで動く量の上限（既定 12）。指令が速すぎるときに下げる")
    parser.add_argument("--grasp", type=float, metavar="高さ",
                        help="つかむとき・置くときの先端の高さ[mm]（既定 30）")
    parser.add_argument("--close", type=int, metavar="生値",
                        help="閉じるときのグリッパの生値（既定 2100）。物をはさむなら、当たる値より小さく")
    parser.add_argument("--tag", default="", help="別の軌道を試すときの名前。CSV の名前に入る")
    parser.add_argument("--trim-date", default="", metavar="YYYYMMDD",
                        help="学習の上乗せを、この日の記録だけから作る（別の日に固定して使う）")
    parser.add_argument("--stream", choices=("free", "matched", "fixed"), default="free",
                        help="free：速さの上限なし（0）、加速度 254（LeRobot と同じ。既定）。"
                             "matched：点ごとに区間の速さを送る（2026-10-07 までの送り方）。"
                             "fixed：上限 400 で固定（2026-10-06 までの送り方）")
    parser.add_argument("--stream-log", action="store_true",
                        help="流しながら 1/3 区間ごとに全関節の位置を読み、data/raw/stream_*.csv に残す")
    parser.add_argument("--profile", choices=("linear", "scurve"), default="scurve",
                        help="区間の中での進み方。scurve は両端をなめらかにつなぐ（既定）。"
                             "linear は 2026-10-07 までの形")
    parser.add_argument("--record-dir", type=Path, metavar="フォルダ",
                        help="模倣学習の生記録を書く（scripts/episode_log.py。meta.json のあるフォルダ）。"
                             "--smooth --run のときだけ。付けなければ今までと同じ")
    parser.add_argument("--split", type=int, default=3, metavar="N",
                        help="流す点の間を N 個に割り、DT/N 秒ごとに送る（速さは同じ）。"
                             "既定 3（0.02 秒ごと）。1 は 2026-10-07 までの 0.06 秒ごと")
    parser.add_argument("--grip-check", type=float, metavar="高さ",
                        help="待機の真下へ、先端をこの高さ[mm]まで下ろし、閉じて開いて戻るだけにする。"
                             "--tag と、低い --floor が要る")
    parser.add_argument("--lift", action="store_true",
                        help="--grip-check で、はさんだまま待機の高さまで持ち上げ、保ってから下ろして離す")
    parser.add_argument("--roll", type=float, default=0.0, metavar="度",
                        help="手首のひねり[度]（既定 0）。寝ているチューブの向きに爪を合わせる")
    parser.add_argument("--roll-place", type=float, metavar="度",
                        help="置く側での手首のひねり[度]（既定は --roll と同じ）。運びながらひねって、"
                             "放すときの向きを変える")
    parser.add_argument("--clear", type=float, metavar="高さ",
                        help="待機と運ぶときの先端の高さ[mm]（既定 65）。遠い所では、工具を真下に向けたまま"
                             "高く上げられないので下げる")
    parser.add_argument("--hover", action="store_true",
                        help="最初の姿勢（待機）まで行って止まる。下ろす前に、カメラで位置を確かめるとき")
    parser.add_argument("--until", metavar="手順",
                        help="この手順（例「見せる2」）まで行って、保持したまま止まる。カメラで見てから続けるとき")
    parser.add_argument("--from", dest="start_at", metavar="手順",
                        help="この手順から始める（--until で止まった所の続き）。その手順の姿勢に今いること")
    parser.add_argument("--close-near", type=int, metavar="生値",
                        help="閉じ方を 2 段にする：この生値まで普段の速さで寄せ、"
                             "そこから --close-rate でゆっくり閉じる")
    parser.add_argument("--close-rate", type=float, default=CLOSE_RATE, metavar="カウント/秒",
                        help="--close-near のとき、ゆっくり閉じる速さ（既定 150。速さの倍率は掛けない）")
    parser.add_argument("--keep-gains", action="store_true",
                        help="流す間の P（GAINS）を書かない。試験のスクリプトが P を自分で書くとき")
    parser.add_argument("--comp-scale", nargs="*", default=[], metavar="ID=倍率",
                        help="補正量に掛ける倍率を関節ごとに（例 2=0.5 3=0.5）。"
                             "既定は GAINS から決める（--keep-gains のときは 1）")
    parser.add_argument("--trim-tag", default="", metavar="名前",
                        help="学習の上乗せを、この名前の記録から作る（既定は --tag と同じ）。"
                             "書き出す記録の名前と分けると、流すたびに上乗せが変わらない")
    parser.add_argument("--flyby", nargs="+", default=[], metavar="手順",
                        help="止まらずに通る点（例 持ち上げる）。減速しきる前に次の区間を重ねて始め、"
                             "角を丸める")
    parser.add_argument("--blend", type=float, default=BLEND_S, metavar="秒",
                        help=f"通過点で、前の区間の減速と次の区間の加速を重ねる時間（既定 {BLEND_S}）")
    parser.add_argument("--joint-leg", nargs="+", default=[], metavar="手順",
                        help="この点へ向かう区間を、先端の直線ではなく、関節をそのままつないで動かす")
    parser.add_argument("--pan-delay", type=float, default=0.0, metavar="割合",
                        help="関節をつなぐ区間で、旋回の動き出しを、区間の進み具合のこの割合まで遅らせる（0〜0.8）")
    parser.add_argument("--place-hold", type=float, default=0.0, metavar="秒",
                        help="置く側で下ろし終わったあと、開く前に止まって位置を読む時間（「放す前」）")
    parser.add_argument("--obstacles", default="", metavar="JSON",
                        help="送る点そのもので、腕から離れていたい物（OBSTACLES と同じ書き方の並び。"
                             "棚の板など）")
    parser.add_argument("--held-shift", type=float, metavar="mm",
                        help="持ったチューブの、真ん中から蓋の側へのずれ。渡すと、運ぶ間の持ったチューブと"
                             "机・物の距離も、送る点そのもので見る")
    parser.add_argument("--held-obstacles", default="", metavar="JSON",
                        help="持ったチューブだけから離れていたい物（皿のほかのチューブなど。同じ書き方の並び）")
    parser.add_argument("--start-pose", type=Path, metavar="JSON",
                        help="固定した待機から始める（data/raw/start_pose_*.json）。"
                             "狙い 0 をその 6 値にし、旧狙い 0 まで関節をつないで動かす。"
                             "今の姿勢がその許容幅の中になければ動かさない（先に --go-start）")
    parser.add_argument("--start-state", type=Path, metavar="JSON",
                        help="--start-pose のとき、準備（--go-start）の終わりの補正の状態から始める")
    parser.add_argument("--go-start", action="store_true",
                        help="準備（記録の外）：今の姿勢から、手前の点を通って --start-pose の姿勢へ行き、"
                             "摩擦の補正が落ち着くまで止まる。終わりの補正の状態を --state-out に書く")
    parser.add_argument("--state-out", type=Path, metavar="JSON",
                        help="--go-start の終わりの補正の状態を書く先")
    parser.add_argument("--pose-now", metavar="JSON",
                        help="確認のみ（--run なし）のとき、今の姿勢を読む代わりに、この生値を使う"
                             "（PC だけで確かめる）")
    args = parser.parse_args()
    if args.pose_now and args.run:
        raise SystemExit("--pose-now は確認のみ（--run なし）のときだけ使えます")
    if (args.start_state or args.go_start) and not args.start_pose:
        raise SystemExit("--start-state と --go-start は --start-pose と一緒に使います")
    if args.go_start and args.run and not args.state_out:
        raise SystemExit("--go-start --run には --state-out が要ります")
    if args.record_dir is not None and not (
            args.smooth and args.run and (args.record_dir / "meta.json").exists()):
        raise SystemExit("--record-dir は --smooth --run のときだけ使い、meta.json のあるフォルダを渡します")
    if not 0.0 <= args.pan_delay <= 0.8:
        raise SystemExit("--pan-delay は 0〜0.8 にしてください")
    FLYBY, JOINT_LEGS = frozenset(args.flyby), frozenset(args.joint_leg)
    PAN_DELAY, BLEND_S, PLACE_HOLD_S = args.pan_delay, args.blend, args.place_hold
    EXTRA = tuple(json.loads(args.obstacles)) if args.obstacles else ()
    HELD_SHIFT = args.held_shift
    HELD_EXTRA = tuple(json.loads(args.held_obstacles)) if args.held_obstacles else ()
    global PROFILE
    PROFILE = args.profile
    if not args.keep_gains:
        COMP_SCALE.update(comp_scale(GAINS))
    for item in args.comp_scale:
        sid, factor = item.split("=")
        COMP_SCALE[int(sid)] = float(factor)
    if args.learn:
        args.directional = True
    if args.directional:
        args.compensate = True
    global PICK, PLACE, GRIP_CHECK, GRIP_LIFT, GRIP_CHECK_SIDE, ROLL_DEG, CLEAR_MM
    global STANDBY, GRASP_MM, GRIP_CLOSE, VIA, PITCH_PICK, PITCH_PLACE, PLACE_MM, STANDBY_MM, LIFT_HOLD_S
    global PUSH, ROLL_PLACE, STANDBY_END, TRAVEL_SPEED, SHOW, SPEED_FACTOR, SMOOTH_SPEED
    global CLEAR_PLACE_MM, OPEN_PLACE, AWAY, PLACE_SPEED, UNTIL, FROM
    CLEAR_PLACE_MM, OPEN_PLACE, PLACE_SPEED = args.clear_place, args.open_place, args.place_speed
    UNTIL, FROM = args.until, args.start_at
    CLOSE_NEAR, CLOSE_RATE = args.close_near, args.close_rate
    AWAY = tuple(args.away) if args.away else None
    CAREFUL_SPEED = args.careful
    ROLL_PLACE, TRAVEL_SPEED, SPEED_FACTOR = args.roll_place, args.travel, args.speed
    SMOOTH_SPEED = round(SMOOTH_SPEED * args.speed)
    SHOW = [(PAN_AXIS_X + point[0], *point[1:]) for point in args.show]
    if args.standby_end:
        STANDBY_END = (PAN_AXIS_X + args.standby_end[0], args.standby_end[1])
    if args.push:
        if not (args.standby and args.tag):
            raise SystemExit("--push のときは、--standby と --tag を付けてください")
        PUSH = (PAN_AXIS_X + args.push[0], args.push[1], PAN_AXIS_X + args.push[2], args.push[3])
    STANDBY_MM, LIFT_HOLD_S = args.standby_height, args.lift_hold
    PITCH_PICK, PITCH_PLACE, PLACE_MM = args.pitch_pick, args.pitch_place, args.place_height
    if args.max_step:
        MAX_STEP.update({sid: args.max_step for sid in (1, 2, 3, 4, 5)})
    if args.via:
        VIA = (PAN_AXIS_X + args.via[0], args.via[1], args.via[2])
    if args.standby:
        STANDBY = (PAN_AXIS_X + args.standby[0], args.standby[1])
    if args.grasp is not None:
        GRASP_MM = args.grasp
    if args.close is not None:
        GRIP_CLOSE = args.close
    ROLL_DEG = args.roll
    if args.clear is not None:
        CLEAR_MM = args.clear
    if args.lift and args.grip_check is None:
        raise SystemExit("--lift は --grip-check と一緒に使います")
    if args.grip_check is not None:
        if not args.tag:
            raise SystemExit("--grip-check のときは --tag で名前を付けてください"
                             "（いつもの軌道のデータと混ざるため）")
        GRIP_CHECK, GRIP_LIFT = args.grip_check, args.lift
    if args.pick:
        PICK = (PAN_AXIS_X + args.pick[0], args.pick[1])
        if args.grip_check is not None:
            GRIP_CHECK_SIDE = args.pick[1]
    if args.place:
        PLACE = (PAN_AXIS_X + args.place[0], args.place[1])
    if (args.pick or args.place or args.standby) and not args.tag:
        raise SystemExit("位置を変えるときは --tag で名前を付けてください（既定の軌道のデータと混ざるため）")
    global START_POSE, START_OFFSETS, START_TOLERANCE, START_INFO, START_STATE
    if args.start_pose:
        loaded = load_start_pose(args.start_pose)
        START_POSE, START_OFFSETS = loaded["pose"], loaded["offsets"]
        START_TOLERANCE, START_INFO = loaded["tolerance"], loaded["info"]
    if args.start_state:
        START_STATE = load_state(args.start_state)
    dense_wanted.cache_clear()
    if args.go_start:
        go_start(args)
        return
    names = [label for label, _, _ in _legs()]
    for label in (FROM, UNTIL):
        if label is not None and label not in names:
            raise SystemExit(f"手順「{label}」がありません（あるのは：{'、'.join(names)}）")
    blend_problems = _blend_problems(waypoints())
    if blend_problems:
        raise SystemExit("止まらずに通る点・関節をつなぐ区間の指定が使えません：" + "；".join(blend_problems))

    poses = build(args.compensate)
    if START_POSE is not None and FROM is None:
        start_raw = dict(START_POSE)
        if args.compensate:
            for sid, delta in corrections_for(START_POSE).items():
                start_raw[sid] += delta
        height, _ = inspect(*_scene(), START_POSE)
        poses = [(START_LABEL, start_raw, 0.0, height), *poses]
    if args.compensate:
        print("重力の先回り補正あり（指令値は狙いの姿勢からずらしてある）")
    print(f"{'手順':<14}{'IK残差':>8}{'高さ':>7}   生値")
    problems_found = []
    for label, raw, error, height in poses:
        flags = []
        for sid, value in raw.items():
            limits = RANGES[str(sid)]
            low, high = limits["min"] + 100, limits["max"] - 100
            if not low <= value <= high:
                flags.append(f"ID={sid} {value} が {low}〜{high} の外")
        print(f"{label:<14}{error:8.3f}{height:7.1f}   "
              + " ".join(f"{s}:{v}" for s, v in sorted(raw.items()))
              + ("   ← " + "; ".join(flags) if flags else ""))
        problems_found += flags

    start = pose_from_json(args.pose_now) if args.pose_now else read_raw()
    print(f"\n現在: {start}")
    if START_POSE is not None and FROM is None:
        # 固定した待機から始める：そこへは準備（--go-start）で入ってあるはず。
        # ここでは動かさず、着いているかだけ見る
        direct, lead_in = False, []
        off = {sid: start[sid] - START_POSE[sid] for sid in START_POSE}
        far = {sid: v for sid, v in off.items() if abs(v) > START_TOLERANCE.get(sid, ARRIVED_COUNTS)}
        print(f"開始の姿勢との差[カウント]: {off}" + ("   ← 許容幅の外" if far else ""))
        if far:
            problems_found.append(f"開始の姿勢にいません（差 {far} カウント）。先に --go-start で準備します")
    else:
        # 最初の姿勢へは、全関節を同時になめらかに動かす。その経路が検査に通らないとき
        # （伏せた姿勢から起こすときなど）だけ、1 関節ずつ動かす
        direct, _, _ = check_path(start, poses[0][1], floor=args.floor)
        lead_in = [] if direct else approach(start, poses[0][1], args.floor)
    if direct:
        print("まず、最初の姿勢へ（全関節を同時に）")
    if lead_in:
        print(f"まず1関節ずつ、最初の姿勢へ（{len(lead_in)} 手）:")
        for servo_id, goal, lowest in lead_in:
            print(f"  ID={servo_id} {RANGES[str(servo_id)]['name']:<8s} {start[servo_id]:5d} → {goal:5d}"
                  f"   経路の最低高さ {lowest:.0f} mm")

    current = {**start, **poses[0][1]}
    lowest_all = 1e9
    for label, raw, _, _ in poses[1:]:
        ok, problems, lowest = check_path(current, raw, floor=args.floor)
        lowest_all = min(lowest_all, lowest)
        if not ok:
            problems_found.append(f"{label}: " + "; ".join(problems))
            print(f"  {label:<14} 検査 不合格: {problems[0]}")
        current = {**current, **raw}
    print(f"経路中の先端の最低高さ {lowest_all:.1f} mm（この動作での下限 {args.floor:.0f} mm、既定は 60）")

    if problems_found:
        print("\n通りませんでした。実行しません:")
        for problem in problems_found:
            print("  -", problem)
        raise SystemExit(1)
    print(f"検査: 全{len(poses)}区間 合格   速度 {SPEED} カウント/秒（約 {SPEED * 360 / 4096:.1f}°/秒）")

    trim = learned_trim(args.learn, args.trim_tag or args.tag, args.trim_date) if args.learn else None
    if trim:
        print("学んだ上乗せ[カウント]（止まる点ごと）:")
        for index, joints in sorted(trim.items()):
            print(f"  {index:4d}: " + " ".join(f"ID{s}:{v:+.1f}" for s, v in sorted(joints.items())))
    dense = None
    if args.smooth:
        # --auto-pace のときは、指令が速度の上限を超えなくなるまで、1 刻みの上限を下げて作り直す
        slower = [pace for pace in AUTO_PACES if pace < MAX_STEP[1]]
        paces = [MAX_STEP[1], *slower] if args.auto_pace else [None]
        for pace in paces:
            if pace is not None:
                MAX_STEP.update({sid: pace for sid in (1, 2, 3, 4, 5)})
                dense_wanted.cache_clear()
            dense = split_path(dense_path(args.compensate, args.directional, trim, START_STATE), args.split)
            fastest = max(abs(b[sid] - a[sid]) for a, b in zip(dense[:-1], dense[1:], strict=True)
                          for sid in dense[0]) / (DT / args.split)
            if fastest <= SMOOTH_SPEED:
                break
        if args.auto_pace:
            print(f"1 刻みの上限 {MAX_STEP[1]} カウントで作りました")
    if dense:
        # 隣り合う点は 12 カウント以内なので、点そのものを見れば足りる
        model, data = _scene()
        lowest_dense, hits_found = 1e9, []
        for index, point in enumerate(dense):
            height, hits = inspect(model, data, point)
            lowest_dense = min(lowest_dense, height)
            if hits:
                hits_found.append(f"{index} 点目: {hits[0]}")
            if height < args.floor:
                hits_found.append(f"{index} 点目: 先端が机から {height:.0f} mm")
        rate = {sid: max((abs(b[sid] - a[sid]) for a, b in zip(dense[:-1], dense[1:], strict=True)),
                         default=0) / (DT / args.split) for sid in dense[0]}
        too_fast = {sid: round(v) for sid, v in rate.items() if v > SMOOTH_SPEED}
        print(f"刻んだ経路 {len(dense)} 点、想定 {len(dense) * DT / args.split:.1f} 秒、"
              f"最低高さ {lowest_dense:.1f} mm")
        print("  指令の速さ[カウント/秒]: "
              + " ".join(f"ID{s}:{round(v)}" for s, v in sorted(rate.items()))
              + f"（上限 {SMOOTH_SPEED}）")
        if too_fast:
            hits_found.append(f"指令が速度上限を超える関節がある: {too_fast}")
        if FLYBY or JOINT_LEGS or EXTRA or HELD_SHIFT is not None:
            # 経由点の間の検査では見ていない道（旋回を遅らせた区間、角を丸めた所）を、送る点そのもので見る
            near = dense_problems()
            hits_found += near
            what = "腕と物" + ("、持ったチューブと机・物" if HELD_SHIFT is not None else "")
            print(f"送る点そのものの検査（{what}）：" + ("合格" if not near else "不合格"))
        if hits_found:
            print("刻んだ経路が通りませんでした。実行しません:")
            for hit in hits_found[:5]:
                print("  -", hit)
            raise SystemExit(1)

    if not args.run:
        print("\n確認のみです。実行するには --run を付けてください")
        return

    held = hold_all()
    drift = {i: v["moved"] for i, v in held.items() if v.get("moved")}
    print("全関節を保持しました" + (f"（保持時のずれ {drift} カウント）" if drift else ""))

    # 最初の姿勢へ。もうそこにいるなら（前の動きの終わりが、今回の始め）、動かない
    if direct and max(abs(start[sid] - value) for sid, value in poses[0][1].items()) > ARRIVED_COUNTS:
        stream_to(poses[0][1], floor=args.floor, max_step=round(STREAM_MAX_STEP * SPEED_FACTOR))
    for servo_id, goal, _ in lead_in:
        payload = json.dumps({str(servo_id): goal})
        result = subprocess.run(
            pi(f"~/so101-venv/bin/python ~/pose_to.py '{payload}' {SPEED}"), capture_output=True, text=True)
        print(f"起こす ID={servo_id}  " + (result.stdout.strip() or result.stderr.strip()))

    if args.hover:
        print("最初の姿勢で止まりました（--hover）")
        return
    if dense:
        run_smooth(dense, args)
        return

    wanted = build(False)  # 補正の有無にかかわらず、狙いの姿勢は同じ
    rows, trace_rows = [], []
    log = " --log" if args.stream_log else ""
    for step, ((label, raw, _, height), (_, want, _, _)) in enumerate(zip(poses, wanted, strict=True)):
        payload = json.dumps({str(k): v for k, v in raw.items()})
        result = subprocess.run(
            pi(f"~/so101-venv/bin/python ~/pose_to.py '{payload}' {SPEED}{log}"),
            capture_output=True, text=True)
        try:
            record = json.loads(result.stdout)
        except json.JSONDecodeError:
            print(f"{label:<14} 高さ {height:5.1f} mm  " + (result.stdout.strip() or result.stderr.strip()))
            continue
        print(f"{label:<14} 高さ {height:5.1f} mm  所要 {record.get('duration')} 秒  ずれ {record['diff']}")
        for servo_id in sorted(want):
            rows.append({"measured_at": date.today().isoformat(), "compensated": int(args.compensate),
                         "step": step, "label": label, "joint": servo_id,
                         "wanted": want[servo_id], "commanded": raw[servo_id],
                         "arrived": record["after"].get(str(servo_id)),
                         "load": record["load"].get(str(servo_id))})
        for t, positions in record.get("trace", []):
            for sid, value in positions.items():
                trace_rows.append([step, label, t, sid, record["before"].get(sid), raw[int(sid)],
                                   record.get("duration"), value])

    if rows:
        suffix = "_compensated" if args.compensate else ""
        tag = f"{args.tag}_" if args.tag else ""
        base = f"pick_place_{tag}waypoints_{date.today():%Y%m%d}{suffix}"
        out, run = ROOT / "data" / "raw" / f"{base}.csv", 2
        while out.exists():
            out, run = ROOT / "data" / "raw" / f"{base}_r{run}.csv", run + 1
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n書きました: {out}")
        if trace_rows:
            traced = out.with_name(out.name.replace("pick_place_", "stream_", 1))
            with traced.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["segment", "label", "t", "joint", "start", "goal", "duration", "position"])
                writer.writerows(trace_rows)
            print(f"書きました: {traced}")

if __name__ == "__main__":
    main()
