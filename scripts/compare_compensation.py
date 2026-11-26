"""補正の段階ごとに、先端の誤差がどこまで減ったかを並べる。

関節の角度のずれを、作業姿勢での感度で先端の位置ずれに直し、
段階ごとの実効誤差（二乗平均平方根）と、消せない下限（ばらつき）を出す。

    python scripts/compare_compensation.py
"""

from __future__ import annotations

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mujoco  # noqa: E402
from repeatability import MEASURED_JOINTS, _scene  # noqa: E402
from safe_move import MAPPING  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STEP = MAPPING["deg_per_count"]
OUT = ROOT / "reports" / "compensation.png"

# 穴に入れるときの姿勢（先端 x=230, 机から 30 mm、工具は真下）。感度はここで評価する
WORK_POSE = {1: round(MAPPING['joints']['1']['raw_center']), 2: 2544, 3: 2100, 4: 2884, 5: 2105}


def sensitivity() -> dict[int, float]:
    """作業姿勢で、関節が1カウントずれたときの先端の移動量[mm]。"""
    model, data = _scene()

    def tip(raw):
        for sid, value in raw.items():
            name = MAPPING["joints"][str(sid)]["model"]
            data.qpos[model.joint(name).qposadr] = math.radians(
                (value - MAPPING["joints"][str(sid)]["raw_center"]) * STEP)
        mujoco.mj_kinematics(model, data)
        return data.site("gripperframe").xpos.copy() * 1000

    base = tip(WORK_POSE)
    return {sid: float(np.linalg.norm(tip({**WORK_POSE, sid: WORK_POSE[sid] + 1}) - base))
            for sid in MEASURED_JOINTS}


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    stages = (
        ("素直に指令する", "repeatability_*_A.csv"),
        ("重力の先回り補正", "repeatability_*_A_compensated.csv"),
        ("＋片側位置決め", "repeatability_*_A_compensated_onesided.csv"),
    )
    sens = sensitivity()

    results = []
    for label, pattern in stages:
        paths = sorted(raw_dir.glob(pattern))
        if not paths:
            print(f"{label}: データなし（{pattern}）")
            continue
        errors = defaultdict(list)
        by_direction = defaultdict(lambda: defaultdict(list))
        for row in csv.DictReader(paths[-1].open(encoding="utf-8")):
            error = float(row["arrived"]) - float(row["target"])
            errors[int(row["joint"])].append(error)
            by_direction[int(row["joint"])][row["direction"]].append(error)
        effective = math.sqrt(sum(
            (math.sqrt(statistics.fmean([e * e for e in v])) * sens[sid]) ** 2
            for sid, v in errors.items()))
        # 消せない分は「向きごとの散らばり」で見る。
        # 両方向を混ぜたまま標準偏差を取ると、ヒステリシスによる2つの山が散らばりに化ける
        spread = math.sqrt(sum(
            (max(statistics.pstdev(v) for v in sides.values() if len(v) > 1) * sens[sid]) ** 2
            for sid, sides in by_direction.items()))
        results.append((label, effective, spread, paths[-1].name))

    print(f"{'段階':<18}{'実効誤差':>10}{'うち消せない分':>14}")
    for label, effective, spread, name in results:
        print(f"{label:<18}{effective:9.2f}mm{spread:13.2f}mm   {name}")

    floor = min(r[2] for r in results)
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    x = np.arange(len(results))
    bars = ax.bar(x, [r[1] for r in results], 0.55,
                  color=["#c0504d", "#e0a03c", "#1f4e79"][: len(results)])
    for rect, (_, effective, _, _) in zip(bars, results, strict=True):
        ax.text(rect.get_x() + rect.get_width() / 2, effective, f"{effective:.2f}",
                ha="center", va="bottom", fontsize=10)
    ax.axhline(floor, color="#555", linestyle="--", linewidth=1.1)
    ax.text(-0.42, floor, f"repeatability floor {floor:.2f} mm",
            va="bottom", ha="left", fontsize=9, color="#555")
    ax.set_ylim(0, max(r[1] for r in results) * 1.15)
    ax.set_xticks(x, ["as commanded", "gravity\nfeed-forward", "+ one-sided\napproach"][: len(results)])
    ax.set_ylabel("Tip error [mm]")
    ax.set_title("Same hardware, only the commanded value changed")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=140)
    print(f"\n図を書きました: {OUT}")


if __name__ == "__main__":
    main()
