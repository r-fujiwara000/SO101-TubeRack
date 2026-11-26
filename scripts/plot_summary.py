"""README の図。測り方の違う二つの結果を、別の枠に並べる。

左：つかむ点と置く点で、サーボが止まった位置のずれ（サーボのエンコーダの読みから先端に換算した値）を、
    補正なしと、重力と摩擦の補正（向きも考慮）で並べる。肘の補正の後に、日を変えた繰り返しとして取った記録
    （data/raw/pick_place_e60_smooth_*.csv）で、交互に各 10 回。
    前回のずれを足し込む段階（学習 1 回目は 3 回、学習 2 回目は 10 回）は、今の流れで使っていないので、
    表にだけ出す。
    同じ日の追加の記録（pick_place_e60b_*。送り方を直す前に 13 回で止めた）は入れない。
右：机に爪を当てた 11 回で、当たり始めの爪の高さ（モデル上）を、肘の原点を直す前と後で並べる
    （scripts/plot_touch.py と同じ計算。補正値は部品の形から出したもので、この 11 回には合わせていない）。

    python scripts/plot_summary.py
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_touch import load as load_touches  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "accuracy_summary.png"
STOPS = ("閉じる", "開く")  # つかむ点と置く点
# 肘の補正の前に取った段階ごとの記録。scripts/stats_summary.py が使う
STAGES = (
    ("pick_place_smooth_20260928_none*.csv", "as\ncommanded"),
    ("pick_place_smooth_20260928_gravity*.csv", "gravity\nfeed-forward"),
    ("pick_place_smooth_20260928_directional*.csv", "+ friction\nfeed-forward\nby direction"),
    ("pick_place_c001_smooth_20261001_directional*.csv", "+ pan servo\nreplaced\n(1:191 → 1:345)"),
    ("pick_place_c001_smooth_20261001_learn2*.csv", "+ last run's\nerror fed back\n(2 iterations)"),
)
# 図の左に使う、肘の補正の後の記録
E60_STAGES = (
    ("pick_place_e60_smooth_*_none*.csv", "as\ncommanded"),
    ("pick_place_e60_smooth_*_directional*.csv", "gravity + friction\nfeed-forward\nby direction"),
    ("pick_place_e60_smooth_*_learn1*.csv", "+ last run's\nerror fed back\n(once)"),
    ("pick_place_e60_smooth_*_learn2*.csv", "+ fed back\nagain\n(twice)"),
)
EMPHASIZED = 1  # 回数が揃っていて、言い切れる段階（向きも考慮）
# 図に載せる段階（E60_STAGES の先頭から）の日本語の名前。
# 足し込みの 2 段階は今の流れで使っていないので、表にだけ出す
FIGURE_NAMES = ("補正なし", "重力と摩擦の\nフィードフォワード補正")

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
EMPHASIS, EMPHASIS_DOT, NEUTRAL, NEUTRAL_DOT = "#2a78d6", "#0d366b", "#d6d5cf", "#52514e"


def japanese_font() -> str | None:
    """図の日本語に使うフォント。Windows の游ゴシック、なければ入っている日本語のフォント。
    jog_offsets.py と同じ選び方で、游ゴシックは太字も読み込む。"""
    for folder in ("/mnt/c/Windows/Fonts", "C:/Windows/Fonts"):
        if Path(folder, "YuGothM.ttc").exists():
            for name in ("YuGothM.ttc", "YuGothB.ttc"):  # 中と太
                if Path(folder, name).exists():
                    font_manager.fontManager.addfont(str(Path(folder, name)))
            return font_manager.FontProperties(fname=str(Path(folder, "YuGothM.ttc"))).get_name()
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Yu Gothic", "Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "Hiragino Sans", "Meiryo"):
        if name in installed:
            return name
    return None


def stop_errors(pattern: str) -> list[float]:
    """1 回の実行（1 ファイル）につき、つかむ点と置く点の先端のずれ[mm]を 1 つずつ集める。"""
    values = []
    for path in sorted((ROOT / "data" / "raw").glob(pattern)):
        seen = set()
        for row in csv.DictReader(path.open(encoding="utf-8")):
            if row["label"] in STOPS and row["label"] not in seen:
                seen.add(row["label"])
                values.append(float(row["tip_error_mm"]))
    return values


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> None:
    plt.rcParams.update({"font.family": japanese_font() or "sans-serif", "font.weight": "medium",
                         "axes.edgecolor": AXIS, "xtick.color": INK_2, "ytick.color": MUTED,
                         "axes.labelcolor": INK_2})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.9), facecolor=SURFACE,
                                      gridspec_kw={"width_ratios": [1, 1]})

    style(left)
    print("段階                  回数  平均[mm]")
    runs = []
    for i, (pattern, _) in enumerate(E60_STAGES):
        values = stop_errors(pattern)
        mean = statistics.fmean(values)
        runs.append(len(values) // 2)
        print(f"{pattern:48s} {len(values) // 2:3d}  {mean:5.2f}")
        if i >= len(FIGURE_NAMES):
            continue  # 足し込みの段階は表にだけ出す
        last = i == EMPHASIZED
        left.bar(i, mean, width=0.58, color=EMPHASIS if last else NEUTRAL, zorder=2)
        offsets = [-0.2 + 0.4 * j / max(1, len(values) - 1) for j in range(len(values))]
        left.scatter([i + o for o in offsets], values, s=14, color=EMPHASIS_DOT if last else NEUTRAL_DOT,
                     edgecolor=SURFACE, linewidth=0.8, zorder=3)
        shown = f"{mean:.2f} mm" if mean < 1 else f"{mean:.1f} mm"  # 1 mm 未満は段階どうしの差が小さい
        left.text(i, max(values) + 0.15, shown, ha="center", va="bottom", fontsize=9,
                  color=INK if last else INK_2, fontweight="bold" if last else "medium")
    names = [f"{name}\n{n}回" for name, n in zip(FIGURE_NAMES, runs[: len(FIGURE_NAMES)], strict=True)]
    left.set_xticks(range(len(FIGURE_NAMES)), names, fontsize=9)
    left.set_xlim(-0.6, len(FIGURE_NAMES) - 0.4)
    left.set_ylim(0, 6)
    left.set_ylabel("つかむ点・放す点で止まった位置のずれ [mm]")
    left.grid(axis="y", color=GRID, linewidth=0.6)
    left.set_title("サーボが止まった位置のずれ（2026年10月6日、物を持たない試験。交互に流した）\n"
                   "各10回・1回に止まる点が2つ。棒 = 平均、点 = 各停止点\n"
                   "エンコーダの読みからモデルで先端に換算した値。外から測った値ではない",
                   fontsize=9.5, color=INK, loc="left")

    style(right)
    touches = load_touches()
    for x, key, color, edge in ((0, "before", MUTED, NEUTRAL_DOT), (1, "after", EMPHASIS, EMPHASIS_DOT)):
        values = [t[key] for t in touches]
        mean = statistics.fmean(values)
        offsets = [-0.16 + 0.32 * j / max(1, len(values) - 1) for j in range(len(values))]
        right.scatter([x + o for o in offsets], values, s=22, color=color, edgecolor=SURFACE, linewidth=0.8,
                      zorder=3)
        right.hlines(mean, x - 0.28, x + 0.28, color=edge, linewidth=2, zorder=4)
        # 補正後の平均は机の線（0 mm）に重なるので、線の下に書く
        right.text(x + 0.31, mean - (0.6 if key == "after" else 0), f"{mean:+.1f} mm", ha="left",
                   va="top" if key == "after" else "center", fontsize=9,
                   color=INK if key == "after" else INK_2, fontweight="bold" if key == "after" else "medium")
    right.axhline(0, color=INK_2, linewidth=1.0, zorder=1)
    right.text(-0.45, 0.35, "机の面", fontsize=8.5, color=INK_2, ha="left", va="bottom")
    names = [
        "肘の原点を直す前\n（可動域の中央を 0°）",
        "直したあと\n（部品の形から +5.3°。\nこの11回には合わせていない）",
    ]
    right.set_xticks([0, 1], names, fontsize=9)
    right.set_xlim(-0.5, 1.7)
    right.set_ylim(-16, 4)
    right.set_ylabel("当たり始めの爪の高さ [mm]\n（モデルでの計算）")
    right.grid(axis="y", color=GRID, linewidth=0.6)
    right.set_title("机に爪を当てた同じ11回の記録を、肘の原点を直す前と後の\n"
                    "角度の対応で計算した爪の高さ（モデル上）\n横線 = 平均。机の面が 0 mm",
                    fontsize=9.5, color=INK, loc="left")

    fig.tight_layout(w_pad=3)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=140, facecolor=SURFACE)
    print(f"図を書きました: {OUT}")


if __name__ == "__main__":
    main()
