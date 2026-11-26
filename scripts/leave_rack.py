"""棚の上でチューブを放したあと（scripts/jog.py で落とした、など）、腕を待機の場所へ戻す。

棚の上から待機の場所へまっすぐ行く道は、検査に通らない（腕が棚の板の上を低く通る）。そこで次の順に動かす。
1. 固定の爪を、チューブから pick_tube.RACK_AWAY_MM 離す（棚に放す計画の「離れる」と同じ）。爪を開いても
   固定の爪はチューブの胴に触れたままで、蓋は胴より片側 3 mm 太いので、そのまま上げると、落ちきらずに
   止まったチューブの蓋の下に爪が掛かり、チューブを引き上げる
2. 工具の向きを保ったまま、真上へ LIFT_MM 抜く。爪の下の縁が、放した高さで止まったとみなすチューブの蓋より
   上に出るまで。LIFT_STEP_MM ずつ刻む（関節の角度を直線で補間して一度に動かすと、途中で先端が約 3 mm
   横にふくらみ、立っているチューブに爪が寄る）
3. scripts/upright_look.py の道を逆にたどる（起こした所 → 皿の上）
4. 待機の場所へ（工具を真下に向け、爪を開く）。手首のひねりは、始めのひねりによらず STANDBY_ROLL_DEG に
   する。ひねり 0° や −90° だと、動く爪が棚の板の角に 8 mm まで近づき、検査に通らない
どの区間も、動かす直前に姿勢を読み直し、scripts/safe_move.py の検査を通してから動かす。検査には、棚の板と、
つかんでいた所の真下に、落ちきらずに止まったチューブが立っているとみなしたものを入れる。
腕の付け根に近い列の穴（2026-11-04 の置き方で 6、18 番）では、真上へ抜く途中で上腕がカメラの柱に
寄るので、検査が止める（動かさない）。scripts/jog.py を終えてから流す（jog の間は、ほかからサーボに
触らない）。

    python scripts/leave_rack.py                今の姿勢を読み、全区間を検査するだけ（腕は動かない）
    python scripts/leave_rack.py --pose 2575 2666 2235 1613 3161 2300
                                                この姿勢から始めるとして検査する（腕を読まない）
    python scripts/leave_rack.py --run          動かす
    python scripts/leave_rack.py --run --seated 底の手前で放したあと（scripts/pick_tube.py --seat）。放した
                                                チューブは、底まで入って立っているとみなし、根本の側へ
                                                逃がしてから真上へ抜く（SEATED_RETRACT_MM）
    python scripts/leave_rack.py --run --empty  チューブを棚から抜いたあと（見て確かめてから）。固定の爪は
                                                離さず、そのまま真上へ抜く
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pick_place_run as runner  # noqa: E402
import pick_tube as pt  # noqa: E402
import safe_move  # noqa: E402
import upright_look as ul  # noqa: E402
from arm import PAN_AXIS_X, TABLE_Z, solve_ik, tip_state, tool_pitch  # noqa: E402

# 真上へ抜く量。放す深さから抜くと、爪の下の縁が、上で止まったとみなすチューブの蓋より約 14 mm 上に出る
LIFT_MM = 60.0
LIFT_STEP_MM = 10.0  # 真上へ抜くときの 1 区間（検査と、動かす直前の読み直しは、区間ごとに行う）
# 底の手前で放したあと（--seated）は、固定の爪を離す代わりに、腕を根本の側（旋回軸へ向かう水平な
# 向き）へ SEATED_RETRACT_MM 逃がしてから、真上へ LIFT_MM を SEATED_LIFT_STEP_MM ずつ抜く。爪の開いた側は
# 外を向いているので、根本へ引くと爪がチューブから抜ける。2026-11-12、置き方 3 の 10 番で、固定の爪を離す
# 動き（モデルでは根本の向きから 161° の、ほぼ外向き）のあと真上へ抜くと、取り付けた爪がチューブに当たった
# （目で見た観察）。モデルのチューブは、実際より根本の側にある見込み（教えた穴の分析で、工具に付いた一定の
# ずれ約 15 mm）なので、外へ動かすと爪がチューブに寄る。根本へ 50 mm だと置き方 3 の 10 穴のうち 3 穴で肘が
# 安全範囲を超え、35 mm では上げる途中で上腕がカメラの柱に寄る（モデル）。30 mm・20 mm ずつなら 10 穴とも
# 検査に通る
SEATED_RETRACT_MM, SEATED_LIFT_STEP_MM = 30.0, 20.0
# --seated の、根本へ逃がす区間と真上へ抜く区間の 1 刻みの上限[カウント]（ほかの区間は
# upright_look.MAX_STEP）。つかんで運ぶ動きの上限（毎秒 1200 カウント）の半分の、毎秒 600 カウント
SEATED_MAX_STEP = 12
# 始める姿勢の工具の傾きが、この範囲（ほぼ水平。棚に立てる姿勢）になければ動かさない
LEVEL_DEG = (60.0, 120.0)
STANDBY_ROLL_DEG = 90.0  # 待機の場所での手首のひねり（棚の板の角まで約 12 mm。0° や −90° では約 8 mm）
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")


def angles_of(raw: dict[int, int]) -> tuple[list[float], float]:
    """生値 → (旋回・肩・肘・手首の角度[deg], 手首のひねり[deg])。"""
    named = safe_move.raw_to_angles(raw)
    return [named[name] for name in ARM_JOINTS], named["wrist_roll"]


def released_hole(start: dict[int, int], rack: dict, model, data) -> int:
    """つかんでいた所（モデル）を通るチューブの軸が上の板の高さを通る所に、いちばん近い穴（0 始まり）。
    放したチューブは、ここに立っているとみなす。"""
    up, held = pt.held_from_raw(start, model, data)
    crossing = held + up * ((pt.RACK_TOP_MM - held[2]) / up[2])
    holes = np.asarray(rack["holes"], float)
    return int(np.argmin(np.linalg.norm(holes - crossing[:2], axis=1)))


def lift_path(start: dict[int, int], model, data, away: bool = True,
              retract: bool = False) -> list[tuple[str, dict[int, int]]]:
    """start から、固定の爪をチューブから RACK_AWAY_MM 離し、工具の向きを保ったまま真上へ LIFT_MM 抜くまでの
    区間（名前, 着く姿勢の生値）。真上へは LIFT_STEP_MM ずつ。away が False なら、爪は離さずに、そのまま
    真上へ抜く（チューブを抜いたあと。引っかける蓋がない）。retract なら、爪を離す代わりに、根本の側へ
    SEATED_RETRACT_MM 逃がしてから、真上へ LIFT_MM を SEATED_LIFT_STEP_MM ずつ抜く（底の手前で放したあと）。

    離す向きは、棚に放す計画（pick_tube.rack_plan の away）と同じく、先端から見たチューブの向きの逆。
    手首のひねりと爪は start のまま。始める姿勢の工具がほぼ水平（LEVEL_DEG）でないか、途中に届かない所が
    あれば ValueError。
    """
    angles, roll = angles_of(start)
    runner.set_roll(model, data, roll)
    pitch = tool_pitch(model, data, angles)
    if not LEVEL_DEG[0] <= pitch <= LEVEL_DEG[1]:
        raise ValueError(f"工具の傾きが {pitch:.0f}° です。"
                         "棚に立てる姿勢（工具がほぼ水平）から使うコマンドです")
    tip, _ = tip_state(model, data, angles)
    _, held = pt.held_from_raw(start, model, data)  # 腕の座標（旋回軸から）。tip はモデルの座標
    tube_side = held[:2] - (tip[:2] - np.array([PAN_AXIS_X, 0.0]))
    shift = -tube_side / np.linalg.norm(tube_side) * pt.RACK_AWAY_MM if away else np.zeros(2)
    steps = [("固定の爪を離す", shift, 0.0)] if away else []
    steps += [(f"真上へ {LIFT_STEP_MM * k:.0f} mm", shift, LIFT_STEP_MM * k)
              for k in range(1, round(LIFT_MM / LIFT_STEP_MM) + 1)]
    if retract:
        inward = -(tip[:2] - np.array([PAN_AXIS_X, 0.0]))
        inward /= np.linalg.norm(inward)
        steps = [("根本の側へ逃がす", inward * SEATED_RETRACT_MM, 0.0)]
        steps += [(f"真上へ {SEATED_LIFT_STEP_MM * k:.0f} mm", inward * SEATED_RETRACT_MM,
                   SEATED_LIFT_STEP_MM * k) for k in range(1, round(LIFT_MM / SEATED_LIFT_STEP_MM) + 1)]
    legs = []
    for name, shift, rise in steps:
        target = tip + np.array([shift[0], shift[1], rise])
        angles, error = solve_ik(model, data, target, start_deg=angles, pitch_deg=pitch)
        if error > 0.5:
            raise ValueError(f"「{name}」の所に届きません（残差 {error:.1f} mm）")
        legs.append((name, {**runner.to_raw(angles, start[6], roll), 5: start[5], 6: start[6]}))
    return legs


def standby_raw(model, data) -> dict[int, int]:
    """待機の場所（pick_tube.STANDBY、先端の高さ pick_tube.STANDBY_HEIGHT、工具は真下）の生値。

    手首のひねりは STANDBY_ROLL_DEG、爪は開く。
    """
    runner.set_roll(model, data, STANDBY_ROLL_DEG)
    target = [PAN_AXIS_X + pt.STANDBY[0], pt.STANDBY[1], TABLE_Z + pt.STANDBY_HEIGHT]
    angles, error = solve_ik(model, data, target)
    if error > 0.5:
        raise ValueError(f"待機の場所に届きません（残差 {error:.1f} mm）")
    return runner.to_raw(angles, runner.GRIP_OPEN, STANDBY_ROLL_DEG)


Leg = tuple[str, dict[int, int]]  # (区間の名前, 着く姿勢の生値)


def plan(start: dict[int, int], rack: dict, model, data, seated: bool = False,
         empty: bool = False) -> tuple[list[Leg], list[dict]]:
    """区間の並びと、検査に入れる物（棚の板と、放したチューブ）。seated なら、放したチューブは底まで入って
    立っている（蓋の上 RACK_CAP_TOP_MM。pick_tube.py --seat で底の手前で放したとき）とみなす。そうでなければ、
    放す深さで落ちきらずに止まった高さ（RACK_STUCK_TOP_MM）まであるとみなす。empty なら、チューブは抜いて
    ある（棚の上には棚の板だけ）として、固定の爪は離さずに真上へ抜く。"""
    # 工具がほぼ水平かを、チューブの位置より先に確かめる
    legs = lift_path(start, model, data, away=not empty, retract=seated)
    top = legs[-1][1]
    legs += [("起こした所へ", ul.raw_of(ul.RISING, top)),
             ("皿の上へ", ul.raw_of(ul.TURN_LEFT, top)),
             ("待機へ", standby_raw(model, data))]
    if empty:
        return legs, [*pt.rack_obstacles(rack)]
    # 放したチューブは、カメラで読んだ穴の中心ではなく、つかんでいた所の真下（チューブの軸が上の板の高さを
    # 通る所）に立っているとみなす。カメラの穴と、腕が実際に合わせた穴は、補正しようとしているずれ
    # （約 1 cm）だけ離れていて、カメラの穴に置くと、離れる動きでも近づくと判定された（2026-11-09）
    up, held = pt.held_from_raw(start, model, data)
    crossing = held + up * ((pt.RACK_TOP_MM - held[2]) / up[2])
    half = (pt.RACK_CAP_TOP_MM if seated else pt.RACK_STUCK_TOP_MM) / 2
    released = {"name": "放したチューブ", "type": "cylinder", "size": (pt.TUBE_RADIUS_MM, half),
                "pos": (float(crossing[0]), float(crossing[1]), half), "clear": pt.RACK_TUBE_CLEAR_MM}
    return legs, [*pt.rack_obstacles(rack), released]


def problems(start: dict[int, int], legs: list[Leg], extra: list[dict]) -> list[str]:
    """区間を順に検査し、通らない区間の説明を返す（全部通れば空）。"""
    found, current = [], start
    for name, goal in legs:
        _, issues, _ = safe_move.check_path(current, goal, extra=extra)
        found += [f"{name}：{issue}" for issue in issues]
        current = goal
    return found


def main() -> None:
    from repeatability import _scene

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="実際に動かす（既定は、検査の表示だけ）")
    parser.add_argument("--pose", type=int, nargs=6, metavar="生値",
                        help="腕を読まずに、この姿勢（ID 1〜6 の生値）から始めるとして確かめる")
    parser.add_argument("--seated", action="store_true",
                        help="放したチューブは、底まで入って立っているとみなす（scripts/pick_tube.py --seat"
                             " で、底の手前で放したあと）。付けなければ、放す深さで落ちきらずに止まった高さ"
                             "まであるとみなす")
    parser.add_argument("--empty", action="store_true",
                        help="チューブはもう棚から抜いてある（見て確かめたあと）。固定の爪は離さずに真上へ抜き、"
                             "検査には棚の板だけを入れる")
    args = parser.parse_args()
    if args.run and args.pose:
        raise SystemExit("--pose は確かめるときだけ使います（動かすときは、腕を読んだ姿勢から始める）")
    if args.seated and args.empty:
        raise SystemExit("--seated と --empty は、どちらか 1 つだけ使います")
    safe_move.ON_PI = pt.ON_PI  # Pi の上では、ssh ではなく、その場で読む

    model, data = _scene()
    rack = pt.rack_state()
    start = dict(zip(range(1, 7), args.pose, strict=True)) if args.pose else safe_move.read_raw()
    print("始める姿勢：", start)
    try:
        legs, extra = plan(start, rack, model, data, seated=args.seated, empty=args.empty)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if args.empty:
        print("チューブは抜いてあるとして検査する（固定の爪は離さず、棚の板だけを入れる）")
    else:
        hole = released_hole(start, rack, model, data) + 1
        how = "底まで入って" if args.seated else "放す深さで止まって"
        print(f"放したチューブは {hole} 番の穴に{how}立っているとみなして検査する"
              "（番号は、腕の計算の軸にいちばん近い穴）")
    current = start
    for name, goal in legs:
        print(f"  {name}：{ul.seconds(current, goal):.1f} 秒")
        current = goal
    issues = problems(start, legs, extra)
    for issue in issues:
        print(f"  - {issue}")
    if issues:
        raise SystemExit("検査に通らない区間があります。動かしません")
    if not args.run:
        print("確認のみです。動かすには --run を付けてください")
        return

    safe_move.hold_all()
    now = safe_move.read_raw()
    moved = {k: now[k] - start[k] for k in start if abs(now[k] - start[k]) > 10}
    if moved:
        raise SystemExit(f"検査した姿勢から動いています（{moved}）。もう一度流してください")
    # 底の手前で放したあとは、根本へ逃がす区間と真上へ抜く区間を速く動かす（SEATED_MAX_STEP）
    quick = {name for name, _ in legs[:1 + round(LIFT_MM / SEATED_LIFT_STEP_MM)]} if args.seated else set()
    for name, goal in legs:
        print(f"== {name}", flush=True)
        step = SEATED_MAX_STEP if name in quick else ul.MAX_STEP
        safe_move.stream_to(goal, max_step=step, extra=extra)  # 区間ごとに読み直して検査してから動く
    arrived = safe_move.read_raw()
    print("着いた姿勢：", arrived, "　狙いとの差：", {k: arrived[k] - legs[-1][1][k] for k in arrived})


if __name__ == "__main__":
    main()
