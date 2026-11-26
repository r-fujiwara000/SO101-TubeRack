"""机に当てた 11 回の、当たり始めの爪の高さ（モデル上）を、肘の補正の前後で並べる。

同じ 11 回の関節の読みを、二つの角度の対応で計算し直しただけで、測り直してはいない。
補正は、モデルの部品が可動域の端で当たる角度から出した値（肘 +60 カウント）で、この 11 回には合わせていない。
当たり始めは、折れ線の当てはめ（scripts/touch_calib.py の contact_points）で決める。

    python scripts/plot_touch.py
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import safe_move  # noqa: E402
from touch_calib import contact_points, jaw_bottom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "touch_calibration.png"
BEFORE_CENTER = 1951.5  # 可動域の真ん中を 0° とした肘の対応（angle_mapping_20260930.json）
AFTER_CENTER = 2011.5  # 部品の当たりから +60（angle_mapping_20261003.json）
TOUCHES = [f"touch_20261001_r{n}.csv" for n in range(2, 10)] + [
    "touch_20261002.csv", "touch_20261002_r2.csv", "touch_20261002_r3.csv"]

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
EMPHASIS, LINK = "#2a78d6", "#d6d5cf"


def load() -> list[dict]:
    rows = []
    entry = safe_move.MAPPING["joints"]["3"]
    original = entry["raw_center"]
    try:
        for name in TOUCHES:
            raw = list(csv.DictReader((ROOT / "data" / "raw" / name).open(encoding="utf-8")))
            steps = [{"pos": {k[3:]: int(v) for k, v in r.items() if k.startswith("pos")},
                      "baseline_set": r["baseline_set"] == "True"} for r in raw]
            row = {"name": name, "forward": float(raw[0]["forward"]), "lateral": float(raw[0]["lateral"]),
                   "pitch": float(raw[0].get("pitch") or 0), "date": raw[0]["measured_at"][5:]}
            for key, center in (("before", BEFORE_CENTER), ("after", AFTER_CENTER)):
                entry["raw_center"] = center
                heights = [jaw_bottom({int(j): p for j, p in s["pos"].items()}) for s in steps]
                row[key] = contact_points(steps, heights)["hinge"][1]
            rows.append(row)
    finally:
        entry["raw_center"] = original
    return rows


def label(row: dict) -> str:
    where = f"{row['forward']:.0f} mm" + (f", {row['lateral']:+.0f} side" if row["lateral"] else "")
    tool = f"tilted {row['pitch']:.0f}°" if row["pitch"] else "straight down"
    return f"{where}, {tool}  ({row['date']})"


def main() -> None:
    rows = load()
    before = [r["before"] for r in rows]
    after = [r["after"] for r in rows]
    print(f"補正前 平均 {statistics.fmean(before):+.2f} mm、補正後 平均 {statistics.fmean(after):+.2f} mm")

    plt.rcParams.update({"axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": INK_2,
                         "axes.labelcolor": INK_2})
    fig, ax = plt.subplots(figsize=(7.6, 5.0), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for i, row in enumerate(rows):
        ax.plot([row["before"], row["after"]], [i, i], color=LINK, linewidth=2, zorder=1,
                solid_capstyle="round")
    ax.scatter(before, range(len(rows)), s=42, color=MUTED, edgecolor=SURFACE, linewidth=1.5, zorder=2,
               label="range midpoint taken as 0° (before)")
    ax.scatter(after, range(len(rows)), s=48, color=EMPHASIS, edgecolor=SURFACE, linewidth=1.5, zorder=3,
               label="elbow origin moved by 60 counts (after)")
    ax.axvline(0, color=INK_2, linewidth=1.0, zorder=0)
    ax.text(0.25, len(rows) - 0.1, "table", fontsize=8, color=INK_2, va="center")
    top = -0.85
    ax.text(statistics.fmean(before), top, f"mean {statistics.fmean(before):+.1f} mm", ha="center",
            va="bottom", fontsize=9, color=INK_2)
    ax.text(statistics.fmean(after), top, f"mean {statistics.fmean(after):+.1f} mm", ha="center",
            va="bottom", fontsize=9, color=INK, fontweight="bold")
    ax.set_yticks(range(len(rows)), [label(r) for r in rows], fontsize=8)
    ax.set_ylim(len(rows) + 0.6, -1.6)
    ax.set_xlim(-16, 5)
    ax.set_xlabel("Jaw bottom at first contact, as computed by the model [mm above table]")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", fontsize=8, frameon=False, bbox_to_anchor=(0.0, -0.32))
    ax.set_title("11 table touches, same joint readings, two angle mappings\n"
                 "correction taken from CAD stop angles, not fitted to these touches",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=140, facecolor=SURFACE)
    print(f"図を書きました: {OUT}")


if __name__ == "__main__":
    main()
