"""実際に使っている補間（scripts/hole_map.py）を、教えた点で 1 点ずつ抜いて当て、教えた位置との差を出す。
腕は動かさない。data/raw の記録とモデルだけで出る。

    python scripts/hole_map_loo.py

当てる量は、放すときの工具の先端の位置（逆運動学に渡す前の値）。高さの差も出すが、
pick_tube.py --seat は補間した横の位置とひねり・傾きだけを使い、放す高さは上の板からの深さで別に決める。
教えた位置も当てた位置も、関節の読みと腕のモデルから計算したもので、補間した狙いへ実際に動かして外から
測った値ではない。
scripts/jog_offsets.py の S（平面）は、上の板の高さでのチューブの軸と穴の中心の差を当てるもので、同じ 1 次式
でも当てる量が違う。"""

import statistics
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hole_map  # noqa: E402
import jog  # noqa: E402
import pick_tube as pt  # noqa: E402
from arm import build_model  # noqa: E402


def main() -> None:
    model = build_model()
    data = mujoco.MjData(model)
    folder = ROOT / "data" / "raw"
    # 先端の横の位置の差は、つかむ所のずれ（shift）によらない（教えた位置は関節の読みから計算するため）
    points = hole_map.training(folder, pt.RACK_SHIFT_MM, model, data, jog.TAUGHT_SINCE)
    print(f"教えた点 {len(points)}（{jog.TAUGHT_SINCE} より後の記録。置き方をまたいで使う）")
    print(f"{'棚の記録':<26}{'穴':>4}{'当て方':>8}{'横の差[mm]':>12}{'高さの差[mm]':>14}")
    sideways, heights = [], []
    for item in points:
        rest = [o for o in points if (o["rack"], o["hole"]) != (item["rack"], item["hole"])]
        guess = hole_map.predict(item["xy"], item["plan"], rest)
        side = hole_map.lateral(guess, item["taught"])
        height = guess["height"] - item["taught"]["height"]
        sideways.append(side)
        heights.append(height)
        print(f"{item['rack']:<26}{item['hole'] + 1:>4}{guess['method']:>8}{side:>12.2f}{height:>+14.2f}")
    side_arr, height_arr = np.array(sideways), np.abs(np.array(heights))
    print(
        f"横の差：中央値 {statistics.median(sideways):.2f} mm、最大 {side_arr.max():.2f} mm、"
        f"RMS {float(np.sqrt(np.mean(side_arr**2))):.2f} mm"
    )
    print(f"高さの差（絶対値）：中央値 {float(np.median(height_arr)):.2f} mm、最大 {height_arr.max():.2f} mm")


if __name__ == "__main__":
    main()
