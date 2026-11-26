"""止まる位置のずれが、重力トルクで説明できるかを確かめ、係数を出す。

サーボの I ゲインは 0 なので、止まる位置は「P ゲイン × 位置の誤差 ＝ 外力」で決まる。
外力は「重力 ± 摩擦」であり、近づく向きで摩擦の符号が変わる。したがって
  系統ずれ     ≒ 重力 ÷ P       （向きによらず同じ方向に出る）
  ヒステリシス ≒ 2 × 摩擦 ÷ P   （向きで符号が変わる分の差）
という分解になるはず。これを実測で確かめる。

    python scripts/fit_gravity_model.py
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repeatability import POSES, gravity_torque, summarize  # noqa: E402
from safe_move import MAPPING, RANGES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STEP = MAPPING["deg_per_count"]
OUT = ROOT / "reports" / "gravity_model.png"


def load() -> list[dict]:
    """測定した CSV を読み、関節ごとに要約して重力トルクを添える。"""
    points = []
    for path in sorted((ROOT / "data" / "raw").glob("repeatability_*.csv")):
        parts = path.stem.split("_")
        if "onesided" in parts:
            continue  # 片側だけの測定にはヒステリシスが無いので、当てはめには使わない
        pose_key, compensated = parts[2], "compensated" in parts
        by_joint = defaultdict(list)
        for row in csv.DictReader(path.open(encoding="utf-8")):
            by_joint[int(row["joint"])].append(
                {"direction": row["direction"], "target": float(row["target"]),
                 "arrived": float(row["arrived"]), "cycle": int(row["cycle"])})
        for servo_id, records in sorted(by_joint.items()):
            stats = summarize(records)
            points.append({
                "pose": pose_key, "compensated": compensated, "joint": servo_id,
                "name": RANGES[str(servo_id)]["name"],
                "torque": gravity_torque(POSES[pose_key]["raw"], servo_id),
                "systematic": stats["系統ずれ[deg]"] / STEP,
                "hysteresis": stats["ヒステリシス[deg]"] / STEP,
                "spread": stats["傾向除去後[deg]"] / STEP,
            })
    return points


def fit_through_origin(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """原点を通る直線を当てはめ、(傾き, 決定係数, 残差の標準偏差) を返す。"""
    slope = sum(x * y for x, y in zip(xs, ys, strict=True)) / sum(x * x for x in xs)
    residuals = [y - slope * x for x, y in zip(xs, ys, strict=True)]
    total = sum(y * y for y in ys)
    r2 = 1 - sum(r * r for r in residuals) / total if total else float("nan")
    return slope, r2, math.sqrt(sum(r * r for r in residuals) / len(residuals))


def fit_with_intercept(xs: list[float], ys: list[float]) -> tuple[float, float, float, float]:
    """切片つきの直線を当てはめ、(切片, 傾き, 決定係数, 残差の標準偏差) を返す。

    摩擦は「荷重によらない分（予圧やシール）」と「荷重に比例する分」の和になる。
    切片がその前者にあたる。
    """
    n = len(xs)
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    denominator = sum((x - mean_x) ** 2 for x in xs)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / denominator
    intercept = mean_y - slope * mean_x
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys, strict=True)]
    total = sum((y - mean_y) ** 2 for y in ys)
    r2 = 1 - sum(r * r for r in residuals) / total if total else float("nan")
    return intercept, slope, r2, math.sqrt(sum(r * r for r in residuals) / n)


# 見積もり⑥⑦ は、この姿勢だけで作った式から出した（2026-09-27 の測定。どちらも肩を後ろへ倒した姿勢）
REFERENCE = ("A", "B")

# 図の色と線。散布図は色の組み合わせ全体が区別できる必要があり、既定の配色で保証されるのは先頭3色まで。
# 2群だけ使い、形（丸と四角）でも区別する。文字は系列の色ではなく、文字用の色で書く
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
GROUPS = (
    ("reference", "#2a78d6", "o", "poses A, B: shoulder tilted back (line fitted here)"),
    ("new", "#eb6834", "s", "poses C, D, E: shoulder tilted forward, as in the task"),
)


def report(points: list[dict]) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """当てはめを出力し、(系統ずれの式, ヒステリシスの式) を返す。"""
    xs = [p["torque"] for p in points]
    systematic = fit_through_origin(xs, [p["systematic"] for p in points])
    hysteresis = fit_with_intercept([abs(x) for x in xs], [abs(p["hysteresis"]) for p in points])
    print(f"  系統ずれ     = {systematic[0]:.1f} × 重力トルク"
          f"              R2 {systematic[1]:.3f}  残差 {systematic[2]:.1f} カウント")
    print(f"  ヒステリシス = {hysteresis[0]:.1f} + {hysteresis[1]:.1f} × |重力トルク|"
          f"   R2 {hysteresis[2]:.3f}  残差 {hysteresis[3]:.1f} カウント")
    return systematic, hysteresis


def main() -> None:
    points = load()
    plain = [p for p in points if not p["compensated"]]
    if not plain:
        raise SystemExit("測定データがありません")

    header = f"{'姿勢':>3} {'ID':>3} {'関節':<8} {'重力[N·m]':>10}"
    print(header + f" {'系統ずれ':>9} {'ヒステリシス':>11} {'σ':>6}")
    for p in plain:
        print(f"{p['pose']:>3} {p['joint']:>3} {p['name']:<8} {p['torque']:10.3f}"
              f" {p['systematic']:9.1f} {p['hysteresis']:11.1f} {p['spread']:6.1f}")

    reference = [p for p in plain if p["pose"] in REFERENCE]
    new = [p for p in plain if p["pose"] not in REFERENCE]
    print(f"\n姿勢 {'・'.join(REFERENCE)} だけで当てはめた式（見積もり⑥⑦ はここから出した）")
    (slope, _, _), (h_intercept, h_slope, _, _) = report(reference)
    if new:
        print("\n全姿勢で当てはめ直した式")
        report(plain)
        print("\n新しい姿勢での、式の予測と実測の差（実測 − 予測）[カウント]")
        for p in new:
            predicted_h = h_intercept + h_slope * abs(p["torque"])
            print(f"  {p['pose']} ID={p['joint']}  系統ずれ {p['systematic'] - slope * p['torque']:+6.1f}"
                  f"  ヒステリシス {abs(p['hysteresis']) - predicted_h:+6.1f}")

    plt.rcParams.update({"axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK_2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), facecolor=SURFACE)
    for ax, key, label in ((axes[0], "systematic", "Systematic offset"),
                           (axes[1], "hysteresis", "Hysteresis")):
        ax.set_facecolor(SURFACE)
        folded = key == "hysteresis"  # ヒステリシスは向きを持たないので、トルクの大きさに対して描く
        for group, color, marker, _ in GROUPS:
            chosen = reference if group == "reference" else new
            for p in chosen:
                x = abs(p["torque"]) if folded else p["torque"]
                y = abs(p[key]) if folded else p[key]
                ax.scatter(x, y, s=70, color=color, marker=marker, zorder=3,
                           edgecolor=SURFACE, linewidth=1.8)
            if chosen:
                # 名前は各群でいちばん荷重の大きい点にだけ付ける。全点に付けると重なって読めない
                p = max(chosen, key=lambda q: abs(q["torque"]))
                x = abs(p["torque"]) if folded else p["torque"]
                y = abs(p[key]) if folded else p[key]
                ax.annotate(f"shoulder, pose {p['pose']}", (x, y), textcoords="offset points",
                            xytext=(-8, 8) if x > 0 else (8, -12), ha="right" if x > 0 else "left",
                            fontsize=8, color=INK_2)
        xs = [abs(p["torque"]) if folded else p["torque"] for p in plain]
        lo, hi = (0.0, max(xs)) if folded else (min(0.0, min(xs)), max(xs))
        base, fitted = (h_intercept, h_slope) if folded else (0.0, slope)
        ax.plot([lo, hi], [base + fitted * lo, base + fitted * hi], color=INK_2, linewidth=1.5, zorder=2)
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
        if not folded:
            ax.axvline(0, color=AXIS, linewidth=0.8, zorder=1)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("|Gravity torque| [N m]" if folded else "Gravity torque [N m]")
        ax.set_ylabel(f"{label} [counts]")
        ax.set_title(f"{label} = {base:.1f} + {fitted:.1f} x |torque|" if folded
                     else f"{label} = {fitted:.1f} x torque", fontsize=11)
    handles = [plt.Line2D([], [], marker=marker, linestyle="", color=color, markersize=8,
                          markeredgecolor=SURFACE, label=text) for _, color, marker, text in GROUPS]
    handles.append(plt.Line2D([], [], color=INK_2, linewidth=1.5, label="fit on poses A, B only"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False,
               labelcolor=INK_2)
    fig.suptitle("Where the servo stops, against the gravity load it carries (J1, J5 carry no load)",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=140, facecolor=SURFACE)
    print(f"\n図を書きました: {OUT}")


if __name__ == "__main__":
    main()
