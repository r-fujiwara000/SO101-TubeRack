"""つかむ点で、旋回（ID=1）がどこに止まったかを、指令の段階ごとに並べる。

学習 2 回目は、指令が学習 1 回目より 1 カウント多いだけなのに、止まる位置が二つに分かれた
（docs/estimates.md）。
縦軸は着いた位置 − 狙い[カウント]。1 カウントは旋回で先端 0.3 mm ほど。

    python scripts/plot_pan.py
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "pan_landing.png"
STAGES = (("directional", "gravity + friction\nfeed-forward"), ("learn1", "fed back once"),
          ("learn2", "fed back twice"))
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
EMPHASIS, NEUTRAL_DOT = "#2a78d6", "#52514e"


def landings(variant: str) -> tuple[int, list[int]]:
    """つかむ点での、旋回の指令 − 狙いと、着いた位置 − 狙い（回ごと）。"""
    command, arrived = None, []
    for path in sorted((ROOT / "data" / "raw").glob(f"pick_place_e60*_smooth_*_{variant}*.csv")):
        for row in csv.DictReader(path.open(encoding="utf-8")):
            if row["label"] == "閉じる" and row["joint"] == "1":
                command = int(row["commanded"]) - int(row["wanted"])
                arrived.append(int(row["arrived"]) - int(row["wanted"]))
                break
    return command, arrived


def main() -> None:
    plt.rcParams.update({"axes.edgecolor": AXIS, "xtick.color": INK_2, "ytick.color": MUTED,
                         "axes.labelcolor": INK_2})
    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    labels = []
    for x, (variant, name) in enumerate(STAGES):
        command, arrived = landings(variant)
        print(f"{variant:12s} 指令 − 狙い {command:+d}  着いた位置 − 狙い {sorted(Counter(arrived).items())}")
        counts, totals = Counter(), Counter(arrived)
        for value in arrived:  # 同じ値の点は横に並べる
            shift = 0.12 * counts[value] - 0.12 * (totals[value] - 1) / 2
            ax.scatter(x + shift, value, s=46, color=EMPHASIS if variant == "learn2" else NEUTRAL_DOT,
                       edgecolor=SURFACE, linewidth=1.2, zorder=3)
            counts[value] += 1
        ax.scatter(x + 0.42, command, marker="_", s=420, color=INK, linewidth=2, zorder=2)
        labels.append(f"{name}\ncommand {command:+d}, {len(arrived)} runs")
    ax.axhline(0, color=INK_2, linewidth=1.0, zorder=1)
    ax.text(2.62, 0.25, "target", fontsize=8, color=INK_2, ha="right")
    ax.text(0.42, 2.6, "command", fontsize=8, color=INK, ha="center")
    ax.set_xticks(range(len(STAGES)), labels, fontsize=8)
    ax.set_xlim(-0.5, 2.7)
    ax.set_ylim(-5, 7)
    ax.set_ylabel("Pan joint at the grasp, landed − target [counts]")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("One more count of command splits where the pan stops\n"
                 "(no gravity load on this joint; 1 count is about 0.3 mm at the tip)",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT, dpi=140, facecolor=SURFACE)
    print(f"図を書きました: {OUT}")


if __name__ == "__main__":
    main()
