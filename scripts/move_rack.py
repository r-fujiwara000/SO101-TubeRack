"""棚を置き直す手順を 1 本にする。Pi の上で、自分の端末から流す。

    ssh -t pi 'cd ~/so101-metrology && SO101_ON_PI=1 ~/so101-venv/bin/python scripts/move_rack.py'

1. 腕を、待機の場所から真上に立てて止める（今までの棚の位置で、道を検査してから動く）
2. 人が棚を動かす（チューブは全部抜く。机の目印 4 枚を隠さない）。Enter
3. 真上から撮って、棚を読む（pick_tube.py --locate-rack と同じ読み方）
4. 新しい棚の位置で、待機の場所へ戻る道を検査する。通らなければ、棚の記録を保存せずに 2 へ戻る
   （待機の場所は棚のすぐ横にあるので、棚を腕の側へ寄せると、戻るときに当たる）
5. 教えられる穴の数を出す。よければ棚の記録を保存し（data/raw/rack_日時.json）、待機の場所へ戻る

なぜ 1 本にするか：待機の場所では、腕が棚の手前の角を隠すので棚を読めない。棚を動かしたあとに、前の棚の位置の
ままで戻り道を検査すると、動かした棚に当たるかどうかが分からない。

jog で教えた点は、置き直しても残る（机の上のその場所の正解として、scripts/hole_map.py が使い続ける）。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import safe_move  # noqa: E402
import upright_look as ul  # noqa: E402

MIN_HOLES = 3  # 教えられる穴がこれより少ない置き方は、確かめてから進む


def return_problems(points: list[dict[int, int]], extra: list[dict]) -> list[str]:
    """真上に立てた姿勢から、同じ道を逆にたどって出発した姿勢へ戻る各区間を検査し、通らない区間の説明を返す
    （全部通れば空）。points は upright_look.route の結果、extra は棚の板など、離れていたい物。"""
    found = []
    for label, a, b in reversed(list(zip(ul.SEGMENTS, points, points[1:], strict=False))):
        _, problems, _ = safe_move.check_path(b, a, extra=extra)
        found += [f"帰り {label} の逆：{problem}" for problem in problems]
    return found


def moved(old: dict, new: dict) -> tuple[float, float]:
    """前の棚の読みから、中心が動いた量[mm]（机の座標）と、列の向きが変わった量[度]。"""
    shift = np.mean(new["holes_desk"], axis=0) - np.mean(old["holes_desk"], axis=0)
    turn = (new["angle_deg"] - old["angle_deg"] + 180.0) % 360.0 - 180.0
    return float(np.linalg.norm(shift)), float(turn)


def main() -> None:
    import camera_lock
    import mujoco
    import pick_tube as pt
    import teach_report
    from repeatability import _scene

    if not sys.stdin.isatty():
        raise SystemExit("キーを読むので、自分の端末から ssh -t で流してください")
    safe_move.ON_PI = pt.ON_PI
    old = pt.rack_state()
    before = pt.rack_obstacles({**old, "filled": []})
    print(f"今の棚の記録：{Path(old['path']).name}")

    safe_move.hold_all()
    start = safe_move.read_raw()
    model = safe_move.scene(safe_move.OBSTACLES + tuple(before))
    problem = ul.start_problem(start, model, mujoco.MjData(model))
    if problem:
        raise SystemExit(problem)
    points = ul.route(start)
    if not ul.show(points, before, model, mujoco.MjData(model), detail=False):
        raise SystemExit("真上に立てる道に、検査に通らない区間があります。動かしません")
    input("棚のチューブを全部抜いてください（棚はまだ動かさない）。Enter で、腕を真上に立てます：")
    for label, goal in zip(ul.SEGMENTS, points[1:], strict=True):
        print(f"== 行き {label}", flush=True)
        safe_move.stream_to(goal, max_step=ul.MAX_STEP, extra=before)

    plain_model, plain_data = _scene()
    fit = json.loads(pt.CAMERA_ARM_FILE.read_text(encoding="utf-8"))
    while True:
        if input("\n棚を新しい場所に置いてください（机の目印 4 枚を隠さない）。置いたら Enter。"
                 "q＝やめる（腕は立てたまま止まる）：").strip().lower() == "q":
            print("やめました。腕は真上に立てたまま保持しています。棚の記録は変えていません")
            return
        time.sleep(ul.SETTLE_S)
        try:
            image = camera_lock.measuring_frame()
            photo = pt.save_look(image, "rack_upright")
            new = {**pt.locate_rack_fit(image, fit, pt.CAMERA_ARM_FILE.name), "filled": []}
        except SystemExit as stop:
            print(f"棚を読めませんでした：{stop}")
            continue
        distance, turn = moved(old, new)
        print(f"== 棚を読みました（写真 {photo}）：前の置き方から {distance:.0f} mm、向き {turn:+.1f}°。"
              f"並びの残差 {new['rms_mm']:.2f} mm")
        problems = return_problems(points, pt.rack_obstacles(new))
        if problems:
            print("この置き方では、腕が待機の場所へ戻れません（棚が腕に近すぎます）。棚を離して、置き直して"
                  "ください：")
            for line in problems[:3]:
                print("  - " + line)
            continue
        plans, refused = teach_report.usable_holes(new, plain_model, plain_data)
        print(f"== 教えられる穴 {len(plans)} 個（" + "、".join(str(k + 1) for k in sorted(plans)) + " 番）")
        if len(plans) < MIN_HOLES:
            print(f"教えられる穴が {MIN_HOLES} 個より少ない置き方です")
        if input("この置き方で進めますか。Enter＝進む、r＝置き直す：").strip().lower() != "r":
            break
    where = pt.save_rack(new)
    print(f"== 棚の記録を保存しました：{where}")
    after = pt.rack_obstacles(new)
    for label, goal in zip(reversed(ul.SEGMENTS), reversed(points[:-1]), strict=True):
        print(f"== 帰り {label} の逆", flush=True)
        safe_move.stream_to(goal, max_step=ul.MAX_STEP, extra=after)
    print("待機の場所へ戻りました。続けて教えるには scripts/teach_loop.py を流してください")


if __name__ == "__main__":
    main()
