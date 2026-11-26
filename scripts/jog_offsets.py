"""jog で教えた点ごとに、カメラで読んだ穴の中心（予測）と、jog で合わせたときの腕の計算のチューブの軸
（上の板の高さ）を比べる。ずれを工具の向きと直角に分け、5 つのモデルを 1 点抜きで比べる（2026-11-12 の解析）。

    python scripts/jog_offsets.py                  数字だけなら data/raw だけで出る
    python scripts/jog_offsets.py --looks フォルダ   図も描く（真上の写真 2 枚が要る。リポジトリにはない）

ずれ = 予測 − jog（矢印は jog の点から予測の点へ）。
jog の点は「腕の関節の読み ＋ 腕のモデル ＋ 爪の中のチューブの位置のモデル（HELD_OFFSET_MM = 18）」で
計算した軸が、上の板の高さ（RACK_TOP_MM）を通る所。実際のチューブは穴に入っていた。
5 つのモデル（どれも 16 点の最新の記録で当て、1 点ずつ抜いて当てた残差で比べる）：
  C 机に固定の平行移動（パラメータ 2）
  D C ＋ 旋回軸まわりの回転（パラメータ 3。カメラと腕の座標変換の誤差の形）
  S 穴の位置の 1 次式（平面。scripts/hole_map.py と同じ形、パラメータ 6。ただし hole_map.py が
    当てるのは工具の先端の位置で、当てる量が違う。そちらの 1 点抜きは scripts/hole_map_loo.py）
  A 工具に固定のずれ（パラメータ 2）  B A ＋ 旋回軸まわりの回転（パラメータ 3）"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import matplotlib
import mujoco
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import camera_calib  # noqa: E402
import jog  # noqa: E402
import pick_tube as pt  # noqa: E402
import teach_report as tr  # noqa: E402
from repeatability import _scene  # noqa: E402
from safe_move import raw_to_angles  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "--looks",
    type=Path,
    default=Path.home() / "so101-looks",
    help="真上の写真のフォルダ（日付/時刻_rack_upright.jpg）。写真がなければ図は描かない",
)
parser.add_argument("--out", type=Path, default=ROOT / "reports", help="図を書くフォルダ")
args = parser.parse_args()
OUT = args.out


def japanese_font() -> str | None:
    """図の日本語に使うフォント。Windows の游ゴシック、なければ入っている日本語のフォント。"""
    for path in ("/mnt/c/Windows/Fonts/YuGothM.ttc", "C:/Windows/Fonts/YuGothM.ttc"):
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Yu Gothic", "Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "Hiragino Sans", "Meiryo"):
        if name in installed:
            return name
    return None


FONT = japanese_font()
plt.rcParams.update(
    {
        "font.family": FONT or "sans-serif",
        "font.size": 10,
        "font.weight": "medium",
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": "#52514e",
        "xtick.color": "#898781",
        "ytick.color": "#898781",
        "axes.titlecolor": "#0b0b0b",
        "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb",
        "savefig.facecolor": "#fcfcfb",
    }
)
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COLOUR = {"rack_20261104_2038.json": "#2a78d6", "rack_20261112_1201.json": "#eb6834"}
NAME = {"rack_20261104_2038.json": "置き方 1", "rack_20261112_1201.json": "置き方 3"}
TUBE_MEASURED_MM = (
    7.4  # 11-12 夜の定規の実測：爪の中のチューブは、モデルより爪の先の側（暫定。読みの幅 5〜10 mm）
)

raw_dir = ROOT / "data" / "raw"
model, data = _scene()
racks: dict[str, dict] = {}


def measure(r: dict) -> dict:
    rk = r["rack"]
    rack = racks.setdefault(rk, json.loads((raw_dir / rk).read_text(encoding="utf-8")))
    for name, a in raw_to_angles({s: int(r[f"raw{s}"]) for s in range(1, 7)}).items():
        data.qpos[model.joint(name).qposadr] = math.radians(a)
    mujoco.mj_forward(model, data)
    axis = data.xmat[model.body("gripper").id].reshape(3, 3)[:, 1].copy()
    axis = axis if axis[2] > 0 else -axis
    tip = data.site("gripperframe").xpos * 1000
    wrist = data.xpos[model.body("gripper").id] * 1000
    tool = (tip - wrist)[:2] / np.linalg.norm((tip - wrist)[:2])
    _, held = pt._held_from_qpos(model, data)
    cross = held + axis * ((pt.RACK_TOP_MM - held[2]) / axis[2])
    return {
        "rack": rk,
        "hole": int(r["hole"]),
        "at": r["measured_at"],
        "pred": np.array(rack["holes"][int(r["hole"]) - 1], float),
        "jog": cross[:2].copy(),
        "tool": tool,
        "perp": np.array([-tool[1], tool[0]]),
    }


marks = [
    measure(r)
    for p in sorted(raw_dir.glob("jog_tube_2026111*.csv"))
    for r in csv.DictReader(p.open(encoding="utf-8"))
    if r["kind"] == "mark" and r["label"] == jog.LABELS["2"] and r["measured_at"] >= jog.TAUGHT_SINCE
]
latest: dict[tuple, dict] = {}
for q in marks:
    if (q["rack"], q["hole"]) not in latest or q["at"] > latest[(q["rack"], q["hole"])]["at"]:
        latest[(q["rack"], q["hole"])] = q
L = sorted(latest.values(), key=lambda q: q["at"])
E = np.array([q["pred"] - q["jog"] for q in L])
T, P = np.array([q["tool"] for q in L]), np.array([q["perp"] for q in L])
C = np.array([q["jog"] for q in L])
Q = np.column_stack([-C[:, 1], C[:, 0]])  # 旋回軸まわりに 1 rad 回したときの動き
R = np.array([np.linalg.norm(q["pred"]) for q in L])  # 旋回軸から穴までの距離
ALONG, ACROSS = np.einsum("ij,ij->i", E, T), np.einsum("ij,ij->i", E, P)


HOLE = np.array([q["pred"] for q in L])  # 予測の穴の位置（腕の座標。机の座標とは 1 次式で厳密に移り合う）


def design(idx: np.ndarray, kind: str) -> np.ndarray:
    n = len(idx)
    if kind == "S":  # hole_map と同じ形：前・左それぞれを、穴の位置の 1 次式（平面）で
        z, o, x, y = np.zeros(n), np.ones(n), HOLE[idx, 0], HOLE[idx, 1]
        return np.column_stack([np.r_[x, z], np.r_[y, z], np.r_[o, z], np.r_[z, x], np.r_[z, y], np.r_[z, o]])
    cols = (
        [np.r_[np.ones(n), np.zeros(n)], np.r_[np.zeros(n), np.ones(n)]]
        if kind in "CD"
        else [np.r_[T[idx, 0], T[idx, 1]], np.r_[P[idx, 0], P[idx, 1]]]
    )
    if kind in "DB":
        cols.append(np.r_[Q[idx, 0], Q[idx, 1]])
    return np.column_stack(cols)


def fit(idx: np.ndarray, kind: str) -> np.ndarray:
    return np.linalg.lstsq(design(idx, kind), np.r_[E[idx, 0], E[idx, 1]], rcond=None)[0]


def guess(idx: np.ndarray, kind: str, coef: np.ndarray) -> np.ndarray:
    g = design(idx, kind) @ coef
    return np.column_stack([g[: len(idx)], g[len(idx) :]])


every = np.arange(len(L))
KINDS = {
    "C": "机に固定の平行移動（パラメータ 2）",
    "D": "机に固定の平行移動 ＋ 回転（パラメータ 3）",
    "S": "穴の位置の 1 次式（平面。hole_map と同じ形、パラメータ 6）",
    "A": "工具に固定のずれ（パラメータ 2）",
    "B": "工具に固定のずれ ＋ 回転（パラメータ 3）",
}
loo = {
    k: np.array([np.linalg.norm(E[i] - guess(np.array([i]), k, fit(every[every != i], k))[0]) for i in every])
    for k in KINDS
}
coef = {k: fit(every, k) for k in KINDS}

# 同じ穴を教え直したばらつき（jog の点の、平均からの距離）
repeats = {}
for key in latest:
    pts = np.array([q["jog"] for q in marks if (q["rack"], q["hole"]) == key])
    if len(pts) > 1:
        repeats[key] = np.linalg.norm(pts - pts.mean(axis=0), axis=1)

print(
    f"記録 {len(marks)} 本、教示点 {len(L)} 個"
    f"（{', '.join(f'{NAME[k]} {sum(q["rack"] == k for q in L)}' for k in NAME)}）"
)
print(
    f"ずれの大きさ {np.linalg.norm(E, axis=1).min():.1f}〜{np.linalg.norm(E, axis=1).max():.1f} mm、"
    f"工具の向き "
    f"{ALONG.mean():+.1f}（{ALONG.min():+.1f}〜{ALONG.max():+.1f}）、"
    f"直角 {ACROSS.mean():+.1f}（{ACROSS.min():+.1f}〜{ACROSS.max():+.1f}）"
)
for k, name in KINDS.items():
    c = coef[k]
    extra = (
        ""
        if k == "S"
        else f"{c[0]:+.1f}, {c[1]:+.1f} mm" + (f"、回転 {math.degrees(c[2]):+.2f}°" if k in "DB" else "")
    )
    print(
        f"{k} {name}：{extra}／1 点抜き 中央値 {np.median(loo[k]):.1f}、最大 {loo[k].max():.1f}、"
        f"RMS {math.sqrt((loo[k] ** 2).mean()):.2f} mm"
    )
for key, d in repeats.items():
    print(
        f"教え直し {NAME[key[0]]} {key[1]} 番 {len(d)} 回：平均からの距離 最大 {d.max():.2f}、"
        f"RMS {math.sqrt((d**2).mean()):.2f} mm"
    )

print("\n 点（置き方・穴）   距離  大きさ  工具の向き  直角   残差 C   D    A    B")
for i, q in enumerate(L):
    print(
        f" {NAME[q['rack']]} {q['hole']:>2} 番   {R[i]:4.0f}  {np.linalg.norm(E[i]):5.1f}"
        f"   {ALONG[i]:+6.1f}  {ACROSS[i]:+6.1f}"
        f"   {loo['C'][i]:4.1f} {loo['D'][i]:4.1f} {loo['A'][i]:4.1f} {loo['B'][i]:4.1f}"
    )


# ---- 写真の画素へ写す（棚を読んだのと同じ計算：腕の座標 → 机の座標 → その写真の机の目印で求め直したカメラ）
def projector(rk: str, image: np.ndarray):
    rack = racks[rk]
    arm, desk = np.array(rack["holes"], float), np.array(rack["holes_desk"], float)
    X = np.column_stack([arm, np.ones(len(arm))])
    M = np.linalg.lstsq(X, desk, rcond=None)[0]
    affine_err = np.abs(X @ M - desk).max()
    try:
        camera = pt.desk_camera(image)
    except SystemExit:
        camera = None
    if camera is not None:

        def to_px(pts):
            d = np.column_stack([np.atleast_2d(pts), np.ones(len(np.atleast_2d(pts)))]) @ M
            return camera_calib.to_pixel(np.column_stack([d, np.full(len(d), pt.RACK_TOP_MM)]), camera)

        how = "写真の机の目印から求め直したカメラ"
    else:
        seen = dict(zip(rack["seen_hole"], rack["seen_px"], strict=True))
        Hm = cv2.findHomography(arm, np.array([seen[k + 1] for k in range(len(arm))], float), 0)[0]

        def to_px(pts):
            return cv2.perspectiveTransform(np.atleast_2d(pts)[None].astype(float), Hm)[0]

        how = "ラックを読んだときの画素（目印が読めなかった）"
    return to_px, affine_err, how


names = sorted(p.name for p in raw_dir.glob("rack_2026*.json"))
# teach_report.photo_for は「次に棚を読むまで」の最新の写真を選ぶが、置き方 1 では 11-11 21:16 の写真の前に
# 棚を動かしていた（写した穴の中心が棚の外の机に来る）。置き方 1 は、教えていた 11-10 の夜の終わりの写真に
# する（写した穴の中心が写真の穴の真ん中に重なるのを、元の画素で目で確かめた。置き方 3 の写真も同じく
# 確かめた）
PHOTO = {"rack_20261104_2038.json": args.looks / "20261110" / "235539_rack_upright.jpg"}
photos, mapped = {}, {}
for rk in NAME:
    path = PHOTO.get(rk) or tr.photo_for(rk, names, looks=args.looks)
    image = cv2.imread(str(path)) if path is not None and path.exists() else None
    if image is None:
        print(f"{NAME[rk]}：真上の写真が見つからないので、図は描かない（--looks で写真のフォルダを渡す）")
        raise SystemExit(0)
    to_px, affine_err, how = projector(rk, image)
    photos[rk] = (path, image)
    mapped[rk] = to_px
    print(
        f"{NAME[rk]}：写真 {path.parent.name}/{path.name}、{how}、腕→机の当てはめの残差 {affine_err:.3f} mm"
    )
OUT.mkdir(parents=True, exist_ok=True)

outline = [pe.withStroke(linewidth=2.6, foreground="white")]
outline_dark = [pe.withStroke(linewidth=2.6, foreground="#0b0b0b")]


def arrow(ax, start, end, colour, lw=1.6, halo=True, shrink=0.0):
    if halo:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={
                "arrowstyle": "-|>",
                "color": "white",
                "lw": lw + 1.8,
                "shrinkA": 0,
                "shrinkB": shrink,
                "mutation_scale": 15,
            },
        )
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": colour,
            "lw": lw,
            "shrinkA": 0,
            "shrinkB": shrink,
            "mutation_scale": 13,
        },
    )


# ---- 図 1：真上の写真に重ねる（実寸）
fig, axes = plt.subplots(1, 2, figsize=(14, 7.2))
for ax, rk in zip(axes, NAME, strict=True):
    path, image = photos[rk]
    to_px = mapped[rk]
    colour = COLOUR[rk]
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    mine = [q for q in L if q["rack"] == rk]
    all_px = np.vstack(
        [to_px(np.array(racks[rk]["holes"], float))] + [to_px(np.array([q["jog"] for q in mine]))]
    )
    x0, y0 = all_px.min(axis=0) - 45
    x1, y1 = all_px.max(axis=0) + 45
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    hole_px = to_px(np.array(racks[rk]["holes"], float))
    ax.scatter(*hole_px.T, s=10, facecolor="none", edgecolor="white", linewidth=0.8, alpha=0.7)
    for q in mine:
        reps = [m for m in marks if (m["rack"], m["hole"]) == (rk, q["hole"])]
        jog_px = to_px(np.array([m["jog"] for m in reps]))
        pred_px = to_px(q["pred"])[0]
        start = to_px(q["jog"])[0]
        if len(reps) > 1:
            ax.scatter(*jog_px.T, s=10, color=INK, edgecolor="white", linewidth=0.5, zorder=4)
        arrow(ax, start, pred_px, INK, lw=1.5, shrink=5)
        ax.scatter(*start, s=36, color=INK, edgecolor="white", linewidth=1.0, zorder=5)
        ax.scatter(*pred_px, s=70, facecolor="none", edgecolor=INK, linewidth=3.4, zorder=5)
        ax.scatter(*pred_px, s=70, facecolor="none", edgecolor="white", linewidth=1.6, zorder=5)
        ax.text(
            pred_px[0] + 9,
            pred_px[1] - 9,
            str(q["hole"]),
            color="#0b0b0b",
            fontsize=10,
            path_effects=outline,
            zorder=6,
        )
    # 腕の根本（旋回軸）の向き
    base = to_px(np.zeros(2))[0]
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    d = (base - centre) / np.linalg.norm(base - centre)
    corner = centre + d * 0.42 * min(x1 - x0, y1 - y0)
    arrow(ax, corner - d * 40, corner + d * 20, "#0b0b0b", lw=1.4)
    ax.text(
        *(corner - d * 52),
        "腕の根元の方向",
        color="#0b0b0b",
        fontsize=9,
        ha="center",
        va="center",
        path_effects=outline,
    )
    # 物差し：20 mm
    mm_px = np.linalg.norm(
        to_px(np.array([[150.0, -150.0], [170.0, -150.0]]))[1] - to_px(np.array([[150.0, -150.0]]))[0]
    )
    sx, sy = x0 + 20, y1 - 22
    ax.plot([sx, sx + mm_px], [sy, sy], color="white", lw=4, solid_capstyle="butt")
    ax.plot([sx, sx + mm_px], [sy, sy], color="#0b0b0b", lw=2, solid_capstyle="butt")
    ax.text(sx + mm_px / 2, sy - 8, "20 mm", ha="center", fontsize=9, color="#0b0b0b", path_effects=outline)
    ax.set_title(
        f"{NAME[rk]}（ラックの記録 {rk[5:13]}、写真 {path.parent.name}/{path.stem[:6]}）  教示点 {len(mine)}",
        fontsize=11,
        loc="left",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(colour)
        spine.set_linewidth(3)
fig.suptitle(
    "教示点：白い輪 = カメラで読んだ穴の中心、"
    "黒い点 = 教示した姿勢でモデルが計算するチューブの軸（上の板の高さ）。矢印は黒い点から白い輪へ（実寸）",
    fontsize=11,
    x=0.01,
    ha="left",
    color=INK,
)
fig.text(
    0.01,
    0.015,
    "黒い小さな点 = 同じ穴を教え直した記録（7 番 6 回、25 番 2 回）。黒い点の計算では、チューブの軸を"
    "工具の先端から動く爪の側へ 18 mm の所に置いた（モデルの値）。実際のチューブは穴に入っていた。"
    "枠の色 = グラフの置き方の色。",
    fontsize=9,
    color=INK2,
)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(OUT / "jog_offsets_photo.png", dpi=130)
plt.close(fig)

# ---- 図 2：グラフ
fig = plt.figure(figsize=(14, 11))
gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.22)

# (1) 写真の範囲（画素）に、2 つの置き方の矢印を実寸で
ax = fig.add_subplot(gs[0, 0])
height, width = photos["rack_20261112_1201.json"][1].shape[:2]
ax.add_patch(plt.Rectangle((0, 0), width, height, fill=False, edgecolor=MUTED, lw=1.0, ls="--"))
for rk in NAME:
    to_px = mapped[rk]
    ax.scatter(*to_px(np.array(racks[rk]["holes"], float)).T, s=6, color=COLOUR[rk], alpha=0.25, linewidth=0)
    for q in (q for q in L if q["rack"] == rk):
        arrow(ax, to_px(q["jog"])[0], to_px(q["pred"])[0], COLOUR[rk], lw=1.4, halo=False)
        ax.scatter(*to_px(q["jog"])[0], s=16, color=COLOUR[rk], zorder=4)
base = mapped["rack_20261112_1201.json"](np.zeros(2))[0]
ax.scatter(*base, marker="+", s=120, color=INK, zorder=5)
ax.text(base[0] + 12, base[1], "旋回軸", fontsize=9, color=INK, va="center")
xs = [0, width, base[0]]
ys = [0, height, base[1]]
ax.set_xlim(min(xs) - 40, max(xs) + 40)
ax.set_ylim(max(ys) + 40, min(ys) - 40)
ax.set_aspect("equal")
ax.set_title("写真の範囲（破線）で見たずれ（矢印。実寸）", loc="left", fontsize=11)
ax.set_xlabel("写真の横 [画素]")
ax.set_ylabel("写真の縦 [画素]")
ax.grid(color=GRID, lw=0.6)
for rk in NAME:
    ax.plot([], [], color=COLOUR[rk], lw=2, label=NAME[rk])
ax.legend(frameon=False, loc="upper left", fontsize=9)

# (2) 5 つのモデルの 1 点抜きの残差
ax = fig.add_subplot(gs[0, 1])
order = ["C", "D", "S", "A", "B"]
rep_all = np.concatenate(list(repeats.values()))
rep_rms = math.sqrt((rep_all**2).mean())
ax.axhspan(0, rep_all.max(), color=GRID, alpha=0.8, lw=0)
ax.text(
    4.72,
    rep_all.max() / 2,
    f"教え直しの\nばらつき\n（最大 {rep_all.max():.1f} mm）",
    fontsize=8,
    color=INK2,
    va="center",
)
for i, k in enumerate(order):
    for q, v in zip(L, loo[k], strict=True):
        ax.scatter(
            i + (0.12 if q["rack"] == "rack_20261112_1201.json" else -0.12),
            v,
            s=26,
            color=COLOUR[q["rack"]],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
    med = np.median(loo[k])
    ax.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=2, zorder=4)
    ax.text(i + 0.32, med, f"{med:.1f}", fontsize=9, color=INK, va="center")
ax.set_xticks(range(5))
ax.set_xticklabels(
    [
        "C\n机に固定の\n平行移動\n（2）",
        "D\n机に固定の\n平行移動＋回転\n（3）",
        "平面\n穴の位置の\n1 次式\n（6）",
        "A\n工具に固定の\nずれ\n（2）",
        "B\n工具に固定の\nずれ＋回転\n（3）",
    ],
    fontsize=8.5,
)
ax.set_xlim(-0.6, 5.75)
ax.set_ylim(0, max(loo["C"].max(), loo["D"].max()) * 1.08)
ax.set_ylabel("1 点抜きの残差 [mm]")
ax.set_title("5 つのモデルの 1 点抜きの残差（16 点、太い横線 = 中央値）", loc="left", fontsize=11)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.text(
    -0.55,
    ax.get_ylim()[1] * 0.97,
    f"モデルなし：{np.linalg.norm(E, axis=1).min():.0f}〜{np.linalg.norm(E, axis=1).max():.0f} mm",
    fontsize=9,
    color=INK2,
    va="top",
)


# (3)(4) 工具の向き・直角の成分と、旋回軸からの距離
def components(ax, values, title, predicted, label):
    for rk in NAME:
        idx = [i for i, q in enumerate(L) if q["rack"] == rk]
        ax.scatter(
            R[idx],
            values[idx],
            s=40,
            color=COLOUR[rk],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
            label=NAME[rk],
        )
    for key in repeats:
        reps = [m for m in marks if (m["rack"], m["hole"]) == key]
        for m in reps:
            e = m["pred"] - m["jog"]
            v = e @ (m["tool"] if values is ALONG else m["perp"])
            ax.scatter(
                np.linalg.norm(m["pred"]),
                v,
                s=14,
                facecolor="none",
                edgecolor=COLOUR[key[0]],
                linewidth=0.8,
                zorder=2,
            )
    ax.scatter(R, predicted, marker="_", s=220, color=INK, linewidth=2, zorder=4, label=label)
    ax.axhline(0, color="#c3c2b7", lw=1)
    ax.set_xlabel("旋回軸から穴までの距離 [mm]")
    ax.set_ylabel("ずれ（穴の中心 − チューブの軸）[mm]")
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(color=GRID, lw=0.6)


cB = coef["B"]
pB = guess(every, "B", cB)
ax = fig.add_subplot(gs[1, 0])
components(
    ax,
    ALONG,
    "工具の向きの成分（＋ = 穴が外側）",
    np.einsum("ij,ij->i", pB, T),
    f"B の当てはめ（各点。工具の向き {cB[0]:+.1f} mm）",
)
ax.axhline(
    TUBE_MEASURED_MM,
    color=INK2,
    lw=1.2,
    ls="--",
    label=f"爪の中のチューブ（実測、暫定）{TUBE_MEASURED_MM:+.1f} mm",
)
ax.set_ylim(0, 18)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
ax = fig.add_subplot(gs[1, 1])
components(
    ax,
    ACROSS,
    "直角の成分（＋ = 外を向いて左）",
    np.einsum("ij,ij->i", pB, P),
    f"B の当てはめ（各点。横 {cB[1]:+.1f} mm ＋ 回転 {math.degrees(cB[2]):+.2f}°）",
)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
fig.suptitle(
    "教示点 16：カメラで読んだ穴の中心と、教示した姿勢でモデルが計算するチューブの軸のずれ",
    fontsize=12,
    x=0.01,
    ha="left",
    color=INK,
)
fig.text(
    0.01,
    0.01,
    "白抜きの小さな点 = 教え直しの記録。モデルの名前のかっこの中はパラメータ数。"
    "B = 工具に固定のずれ ＋ 旋回軸まわりの回転。"
    "チューブの軸は、工具の先端から動く爪の側へ 18 mm の所に置いて計算した（モデルの値）。",
    fontsize=9,
    color=INK2,
)
fig.savefig(OUT / "jog_offsets_graph.png", dpi=130, bbox_inches="tight")
plt.close(fig)

print("書きました:", OUT / "jog_offsets_photo.png", OUT / "jog_offsets_graph.png")
