"""主張ごとに、点数・差・ばらつきを並べ、今の点数で言えるかを見る。

つかむ動作は、1 回の実行につき、つかむ点と置く点の先端のずれを 1 つずつ使う
（scripts/plot_summary.py と同じ）。
1 回の中の 2 点は独立でなく、各回も同じ日に続けて流したので、p 値は実際より小さく出る。
机当ては、同じ 11 回の読みを補正前後の対応で計算し直したもので、補正値は机のデータに合わせていない。
見るべきは、補正後の平均の 95 % 区間が予測の 0 mm を含むかどうか。

    python scripts/stats_summary.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_summary import E60_STAGES, STAGES, stop_errors  # noqa: E402
from plot_touch import load as load_touches  # noqa: E402

NAMES = ("補正なし", "重力のみ", "向きも考慮", "旋回の交換後", "学習 2 回")
E60_NAMES = ("補正なし", "向きも考慮", "学習 1 回", "学習 2 回")


def compare(names, stages, title: str) -> None:
    print(f"== {title}")
    values = {name: np.array(stop_errors(pattern)) for name, (pattern, _) in zip(names, stages, strict=True)}
    print("段階            点数        平均[mm]  標準偏差")
    for name, v in values.items():
        print(f"{name:12s}  {len(v) // 2} 回 × 2 点   {v.mean():6.2f}   {v.std(ddof=1):6.2f}")
    print("\n比べる段階                     差[mm]  差÷ばらつき  Welch の p")
    for a, b in zip(names, names[1:], strict=False):
        x, y = values[a], values[b]
        _, p = stats.ttest_ind(x, y, equal_var=False)
        spread = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
        diff = x.mean() - y.mean()
        print(f"{a} → {b:12s}  {diff:+6.2f}   {diff / spread:8.1f}    {p:.2g}")
    print()


def main() -> None:
    compare(NAMES, STAGES, "肘の補正の前（各 3〜5 回、同じ日に続けて）")
    compare(E60_NAMES, E60_STAGES, "肘の補正の後（交互に各 10 回、学習 1 回目は 3 回）")
    touches = load_touches()
    print("\n机当て（11 回）     平均[mm]  標準偏差  平均の 95 % 区間")
    for key, label in (("before", "補正前"), ("after", "補正後")):
        v = np.array([t[key] for t in touches])
        half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        low, high = v.mean() - half, v.mean() + half
        print(f"{label:16s}  {v.mean():+7.2f}  {v.std(ddof=1):7.2f}   {low:+.2f} 〜 {high:+.2f}")


if __name__ == "__main__":
    main()
