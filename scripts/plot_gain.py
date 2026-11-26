"""肩のステップ応答を、I ゲインごとに重ねて描く。

姿勢 D で、肩（ID=2）を ±150 カウント動かしたときの、目標からのずれの時間変化
（data/raw/step_*_D_I*_5s.csv）。上り（生値が増える向き）と下りを別の枠に描く。

    python scripts/plot_gain.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "gain_step.png"
GAINS = (("I0", "I = 0"), ("I4", "I = 4"), ("I16", "I = 16"))
DIRECTIONS = (("上り", "step up (with gravity)"), ("下り", "step down (against gravity)"))
SPREAD = {"I0": 0.4, "I4": 4.8, "I16": 4.8}  # 繰り返し測定のばらつき σ[カウント]（docs/estimates.md）

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")  # 既定の配色の先頭3色。系列の数は3つまで


def load() -> dict[str, dict[str, list[tuple[float, int]]]]:
    """I ゲイン → 向き → (時刻, 目標からのずれ) の並び。"""
    runs = defaultdict(lambda: defaultdict(list))
    for path in sorted((ROOT / "data" / "raw").glob("step_*_D_I*_5s.csv")):
        for row in csv.DictReader(path.open(encoding="utf-8")):
            gain = row["gain"].removesuffix("_5s")
            runs[gain][row["direction"]].append((float(row["t"]), int(row["position"]) - int(row["goal"])))
    return runs


def main() -> None:
    runs = load()
    plt.rcParams.update({"axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK_2})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), facecolor=SURFACE, sharey=True)
    for ax, (key, title) in zip(axes, DIRECTIONS, strict=True):
        ax.set_facecolor(SURFACE)
        for (gain, label), color in zip(GAINS, SERIES, strict=True):
            samples = runs.get(gain, {}).get(key, [])
            if not samples:
                continue
            ts = [t for t, _ in samples]
            errors = [e for _, e in samples]
            ax.plot(ts, errors, color=color, linewidth=2, label=label, zorder=3)
            ax.annotate(f"{label}: {errors[-1]:+d}", (ts[-1], errors[-1]), textcoords="offset points",
                        xytext=(6, 0), va="center", fontsize=8, color=INK_2)
        ax.axhline(0, color=AXIS, linewidth=1.0, zorder=1)
        ax.set_xlim(0.6, 6.0)
        ax.set_ylim(-45, 45)
        ax.set_xlabel("Time after the command [s]")
        ax.set_title(title, fontsize=10, color=INK)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Shoulder position - target [counts]")
    axes[0].legend(loc="upper right", fontsize=8, frameon=False, labelcolor=INK_2)
    spread = ", ".join(f"{label} {SPREAD[g]:.1f}" for g, label in GAINS)
    fig.suptitle("Integral gain removes the offset, but settles slower and lands less repeatably"
                 f"  (spread at 3 s: {spread} counts)", fontsize=10, color=INK)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=140, facecolor=SURFACE)
    print(f"図を書きました: {OUT}")


if __name__ == "__main__":
    main()
