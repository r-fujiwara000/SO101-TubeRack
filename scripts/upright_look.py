"""腕を真上に立てた姿勢へ行って写真を撮り、元の待機の場所へ戻る。立てた姿勢なら、腕が棚・皿の底・机の目印の
どれも隠さない写真になる。

待機の場所は、棚の手前の角のすぐ横にある。そこからまっすぐ立てると、起こし始めに爪が外へ振り出され、低いまま
棚の上を通る（モデルでは、穴に立てたチューブに当たる）。正面で立てると、爪の先がカメラのすぐ下を通る。
そこで、3 つの区間に分けて動かす（2026-10-28 に、モデルで 5 つの道を比べて決めた）。
  1. 左（皿の側）へ回しながら、少し上げる。棚から離れる
  2. 右へ回しながら上げる。棚の上は、腕のいちばん低い所が机から 26 cm 以上の所を通る
  3. 右を向いて立てる（旋回 +75°）
帰りは、同じ道を逆にたどって、出発した姿勢に戻る。どの区間も、動かす直前に姿勢を読み直し、scripts/safe_move.py
の検査（可動範囲、机、カメラとカメラの柱、棚の板、チューブを立てた穴のチューブ）を通してから動かす。
手首のひねりとグリッパは動かさない。

モデルに入っていないもの：爪に付けた形、ケーブル。カメラの取り付け具と柱の寸法は、写真から読んだ仮の値
（scripts/safe_move.py の OBSTACLES）。

    python scripts/upright_look.py               確かめるだけ（今の姿勢を読み、行きと帰りの全区間を検査する）
    python scripts/upright_look.py --pose 2444 2180 2348 3058 3063 2298
                                                 この姿勢から始めるとして確かめる（腕を読まない）
    python scripts/upright_look.py --run         立てて撮り、元の姿勢へ戻る（Pi の上で動かす）
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pick_tube as pt  # noqa: E402
import safe_move  # noqa: E402
from arm import PAN_AXIS_X, TABLE_Z  # noqa: E402

# 通る姿勢（モデルの角度[度]：旋回、肩、肘、手首。safe_move.raw_to_angles と同じ向き。旋回は右が正、肩は後ろへ
# 倒すと負、肘は伸ばすと負、手首は爪を下へ向けると正）
TURN_LEFT = (-30.0, -26.1, 0.0, 86.4)  # 皿の上。爪は下向きのまま、先端が机から約 15 cm
RISING = (60.0, -14.0, -40.0, 30.0)  # 棚の側へ回りながら上げた所
# 関節がそれぞれ、一つ手前の関節の真上に来る姿勢（肩・肘・手首・先端が縦に並ぶ）。重さを支える力がほぼ 0
UPRIGHT = (75.0, -14.0, -73.8, -5.1)
STANDBY_RANGE_MM = 20.0  # 始める姿勢の先端が、待機の場所からこれ以上離れていたら動かさない（道を決めた前提）
# 1 刻み（safe_move.STREAM_DT 秒）で動かす量の上限[カウント]。2026-11-10 までは 3（初めての道なので、ふだんの
# 半分）で、往復の動きだけで 43 秒かかっていた。6 はふだんの値（safe_move.STREAM_MAX_STEP）で、21 秒（計算）。
# 棚から待機へ戻る道（scripts/leave_rack.py）も、この値を使う
MAX_STEP = 6
SETTLE_S = 1.0  # 立てたあと、写真を撮る前に待つ時間[秒]
SEGMENTS = ("1. 左へ回しながら少し上げる", "2. 右へ回しながら上げる", "3. 右を向いて立てる")


def raw_of(degrees: tuple[float, float, float, float], start: dict[int, int]) -> dict[int, int]:
    """モデルの角度（旋回、肩、肘、手首）を生値にする。手首のひねりとグリッパは start のまま。"""
    out = dict(start)
    for k, value in zip((1, 2, 3, 4), degrees, strict=True):
        entry = safe_move.MAPPING["joints"][str(k)]
        out[k] = round(entry["raw_center"] + value / safe_move.MAPPING["deg_per_count"] * entry["sign"])
    return out


def route(start: dict[int, int]) -> list[dict[int, int]]:
    """行きに通る姿勢の列（出発した姿勢、区間 1・2・3 の終わり）。帰りは、これを逆にたどる。"""
    return [dict(start)] + [raw_of(pose, start) for pose in (TURN_LEFT, RISING, UPRIGHT)]


def tool_point(raw: dict[int, int], model, data) -> np.ndarray:
    """工具の先端の位置（旋回軸から前、左、机からの高さ [mm]）。"""
    safe_move.inspect(model, data, raw)
    return data.site("gripperframe").xpos * 1000 - np.array([PAN_AXIS_X, 0.0, TABLE_Z])


def start_problem(start: dict[int, int], model, data) -> str | None:
    """待機の場所から始めていなければ、その説明。道は、待機の場所から出る前提で決めてある。"""
    tip = tool_point(start, model, data)
    standby = np.array([*pt.STANDBY, pt.STANDBY_HEIGHT])
    off = float(np.linalg.norm(tip - standby))
    if off <= STANDBY_RANGE_MM:
        return None
    return (f"待機の場所から始めてください。今の先端は（前 {tip[0]:.0f}、左 {tip[1]:.0f}、高さ {tip[2]:.0f} "
            f"mm）で、待機の場所から {off:.0f} mm 離れています（許すのは {STANDBY_RANGE_MM:.0f} mm）")


def closest(start: dict[int, int], goal: dict[int, int], obstacles, model, data,
            steps: int = safe_move.STEPS) -> list[float]:
    """区間を通しで見たときの、それぞれの物までのいちばん近い距離 [mm]（check_path と同じ点で見る）。"""
    nearest = [math.inf] * len(obstacles)
    for step in range(steps + 1):
        pose = {k: round(start[k] + (goal[k] - start[k]) * step / steps) for k in start}
        safe_move.inspect(model, data, pose)
        gaps = safe_move.clearances(model, data, obstacles, cap_mm=1000.0)
        nearest = [min(a, b) for a, b in zip(nearest, gaps, strict=True)]
    return nearest


def seconds(start: dict[int, int], goal: dict[int, int]) -> float:
    """流したときにかかる時間[秒]（safe_move.stream_to と同じ刻み方）。"""
    return len(safe_move.smooth_path(start, goal, MAX_STEP)) * safe_move.STREAM_DT


def show(points: list[dict[int, int]], extra: list[dict], model, data, detail: bool = True) -> bool:
    """行きと帰りの全区間を検査する。detail なら、物までのいちばん近い距離と一緒に全区間を表示する
    （そうでなければ、通らない区間だけ）。全部通れば True。"""
    obstacles = safe_move.OBSTACLES + tuple(extra)
    legs = [(f"行き {label}", a, b) for label, a, b in zip(SEGMENTS, points, points[1:], strict=False)]
    legs += [(f"帰り {label} の逆", b, a) for label, a, b in reversed(list(zip(SEGMENTS, points, points[1:],
                                                                           strict=False)))]
    passed = True
    for label, a, b in legs:
        ok, problems, lowest = safe_move.check_path(a, b, extra=extra)
        if detail:
            gaps = closest(a, b, obstacles, model, data)
            print(f"{label}：{'通る' if ok else '通らない'}　{seconds(a, b):.1f} 秒、先端のいちばん低い所 "
                  f"{lowest:.0f} mm")
            print("    いちばん近い所：" + "、".join(f"{item['name']} {gap:.0f} mm" for item, gap
                                               in zip(obstacles, gaps, strict=True)))
        for problem in problems:
            print(f"    - {label}：{problem}")
        passed = passed and ok
    return passed


def round_trip(extra: list[dict]):
    """待機の場所から真上に立てて写真を 1 枚撮り、同じ道で戻る。撮った写真（BGR。撮れなければ None）を返す。

    全関節を保持してから今の姿勢を読み、待機の場所にいるかと、行きと帰りの全区間の検査を確かめる。どれかが
    通らなければ、動かさずに止まる。撮れなくても、腕は元の姿勢へ戻す（立てたまま止めない）。Pi の上で呼ぶ。
    """
    import camera_lock

    safe_move.hold_all()
    start = safe_move.read_raw()
    model = safe_move.scene(safe_move.OBSTACLES + tuple(extra))
    data = mujoco.MjData(model)
    problem = start_problem(start, model, data)
    if problem:
        raise SystemExit(problem)
    points = route(start)
    if not show(points, extra, model, data, detail=False):
        raise SystemExit("立てて撮る道に、検査に通らない区間があります。動かしません")
    for label, goal in zip(SEGMENTS, points[1:], strict=True):
        print(f"== 行き {label}")
        safe_move.stream_to(goal, max_step=MAX_STEP, extra=extra)
    time.sleep(SETTLE_S)
    try:
        image = camera_lock.measuring_frame()
    except SystemExit as error:
        print(f"== 写真を撮れませんでした：{error}")
        image = None
    for label, goal in zip(reversed(SEGMENTS), reversed(points[:-1]), strict=True):
        print(f"== 帰り {label} の逆")
        safe_move.stream_to(goal, max_step=MAX_STEP, extra=extra)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="実際に動かす（既定は、検査の表示だけ）")
    parser.add_argument("--pose", type=int, nargs=6, metavar="生値",
                        help="腕を読まずに、この姿勢（ID 1〜6 の生値）から始めるとして確かめる")
    args = parser.parse_args()
    if args.run and args.pose:
        raise SystemExit("--pose は確かめるときだけ使います（動かすときは、腕を読んだ姿勢から始める）")
    safe_move.ON_PI = pt.ON_PI  # Pi の上では、ssh ではなく、その場で読む

    rack = pt.rack_state()
    extra = pt.rack_obstacles(rack)
    filled = "、".join(str(k + 1) for k in rack["filled"]) or "なし"
    print(f"棚の記録：{Path(rack['path']).name}（チューブを立てた穴：{filled}）")
    start = dict(zip(range(1, 7), args.pose, strict=True)) if args.pose else safe_move.read_raw()
    print("始める姿勢：", start)

    model = safe_move.scene(safe_move.OBSTACLES + tuple(extra))
    data = mujoco.MjData(model)
    problem = start_problem(start, model, data)
    if problem:
        raise SystemExit(problem)
    if not show(route(start), extra, model, data):
        raise SystemExit("検査に通らない区間があります。動かしません")
    if not args.run:
        print("\n確認のみです。動かすには --run を付けてください（Pi の上で）")
        return

    image = round_trip(extra)  # 保持してから読み直し、検査し直してから動く
    if image is not None:
        name = pt.save_look(image, "upright")
        print(f"== 立てた姿勢で撮った写真：{pt.LOOKS}/{time.strftime('%Y%m%d')}/{name}")
    arrived = safe_move.read_raw()
    print("戻った姿勢：", arrived, "　出発した姿勢との差：",
          {k: arrived[k] - start[k] for k in start if arrived.get(k) != start[k]})


if __name__ == "__main__":
    main()
