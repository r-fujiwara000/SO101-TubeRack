"""つかむ動作の、止まる点での先端のずれを、指令の作り方ごとに並べる。

同じ動作・同じ機材で、指令の作り方だけを変えて各5回流した結果
（data/raw/pick_place_smooth_*.csv）。つかむ点と置く点の両方を使う。

    python scripts/plot_pick_place.py
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "pick_place_error.png"
STOPS = ("閉じる", "開く")  # つかむ点と置く点。最後の待機は作業に関係しないので入れない
VARIANTS = (
    ("none", "as commanded"),
    ("gravity", "gravity\nfeed-forward"),
    ("directional", "gravity + friction,\nby direction of travel"),
)
FLOOR_MM = 0.40  # 静止時に測った繰り返し性（消せない下限）。docs/estimates.md

# 伝えたいのは1本だけなので、その1本に色を付け、残りは灰色にする
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
EMPHASIS, EMPHASIS_DOT, NEUTRAL, NEUTRAL_DOT = "#2a78d6", "#0d366b", "#d6d5cf", "#52514e"


def load() -> dict[str, list[float]]:
    """指令の作り方ごとに、つかむ点と置く点の先端のずれ[mm]を集める（1回の1点につき1つ）。"""
    errors = defaultdict(list)
    for path in sorted((ROOT / "data" / "raw").glob("pick_place_smooth_*.csv")):
        seen = set()
        for row in csv.DictReader(path.open(encoding="utf-8")):
            if row["label"] in STOPS and row["label"] not in seen:
                seen.add(row["label"])
                errors[row["variant"]].append(float(row["tip_error_mm"]))
    return errors


def main() -> None:
    errors = load()
    print(f"{'指令':<14}{'回数':>5}{'平均':>8}{'標準偏差':>9}")
    for key, _ in VARIANTS:
        values = errors.get(key, [])
        if values:
            print(f"{key:<14}{len(values):>5}{statistics.fmean(values):8.2f}"
                  f"{statistics.stdev(values) if len(values) > 1 else 0:9.2f}")

    plt.rcParams.update({"axes.edgecolor": AXIS, "xtick.color": INK_2, "ytick.color": MUTED,
                         "axes.labelcolor": INK_2})
    fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for i, (key, _) in enumerate(VARIANTS):
        values = errors.get(key, [])
        if not values:
            continue
        mean = statistics.fmean(values)
        chosen = key == "directional"
        ax.bar(i, mean, width=0.56, color=EMPHASIS if chosen else NEUTRAL, zorder=2)
        # 各回の値を点で重ねる。点が重ならないよう、横にわずかにずらす
        offsets = [(-0.12 + 0.24 * j / max(1, len(values) - 1)) for j in range(len(values))]
        ax.scatter([i + o for o in offsets], values, s=16, color=EMPHASIS_DOT if chosen else NEUTRAL_DOT,
                   zorder=3, edgecolor=SURFACE, linewidth=0.8)
        ax.text(i, max(values) + 0.18, f"{mean:.1f} mm", ha="center", va="bottom", fontsize=10,
                color=INK if chosen else INK_2, fontweight="bold" if chosen else "normal")
    ax.axhline(FLOOR_MM, color=MUTED, linewidth=1.0, zorder=1)
    # 棒に重ならないよう、左端の棒の外側に書く
    ax.text(-0.45, FLOOR_MM + 0.08, f"repeatability floor {FLOOR_MM:.2f} mm (static)", ha="left",
            va="bottom", fontsize=8, color=MUTED)
    ax.set_xticks(range(len(VARIANTS)), [label for _, label in VARIANTS], fontsize=9)
    ax.set_ylabel("Tip error at grasp and release [mm]")
    ax.set_ylim(0, 7.2)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Same task, same hardware, only the command changed (5 runs each)",
                 fontsize=11, color=INK)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=140, facecolor=SURFACE)
    print(f"\n図を書きました: {OUT}")


if __name__ == "__main__":
    main()
