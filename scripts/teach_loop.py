"""棚の穴を、決めた順番で 1 つずつ jog で教えていく。Pi の上で、自分の端末から流す（コントローラーと
キーを使う）。

    ssh -t pi 'cd ~/so101-metrology && ~/so101-venv/bin/python scripts/teach_loop.py'
    ssh -t pi 'cd ~/so101-metrology && ~/so101-venv/bin/python scripts/teach_loop.py --list'
        順番と、教え終えた穴を出すだけ（腕は動かない）

1 つの穴について、次をくり返す。順番の数字は scripts/teach_report.py の図と同じ（離れた穴から先に回る）。
1. 皿にチューブを 1 本置いて Enter（蓋は腕と反対の側）
2. 腕がつかんで縦に起こし、その穴の真上で止まる（pick_tube.py --rack --once --jog --hole N --run）。
   ほかの穴を 3 つ以上教えたあとは、教えた正解から当てた位置の 25 mm 上まで運んで止まる。教えた点は、
   棚の置き方をまたいで数える（棚を置き直すのは scripts/move_rack.py）
   （--mapped --stop-at-hole。scripts/hole_map.py。--no-map で、いつも最初の計算の位置にする）
3. jog が始まる（scripts/jog.py --pad）。放す深さで真上に合わせて ○ → R1 で残し、SHARE → OPTIONS で落として
   結果を選び、□ で終わる
4. チューブを棚から抜いて Enter。腕が待機の場所へ戻る（scripts/leave_rack.py --run）
1 つ終わるごとに、最初の計算と教えた正解の差を 1 行出す。教え終えた穴は飛ばす（--again で、もう一度回る）。

腕を動かす検査は、呼び出す 3 つのコマンドの中にある（ここでは足していない）。どれかが止まったら、その場で
くり返しも止まる（腕は、止まった所で保持したまま）。図と表は、PC で scripts/teach_report.py --pull。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
# グリッパの読みがこれより閉じていれば、まだチューブを持っている（落とすと 2300 まで開く）
STILL_HELD_BELOW = 2200


def remaining(order: list[int], taught: set[int], again: bool = False) -> list[int]:
    """これから教える穴（順番のまま）。again なら、教え終えた穴も含める。"""
    return [hole for hole in order if again or hole not in taught]


def read_answer(text: str, order: list[int]) -> tuple[str, int | None]:
    """Enter の前に打った文字の意味：("go", None) 進む、("skip", None) この穴を飛ばす、
    ("quit", None) 終わる、("jump", 穴) 順番の数字で指定した穴へ。分からない入力は ("again", None)
    （聞き直す）。"""
    word = text.strip().lower()
    if word == "":
        return "go", None
    if word in ("s", "q"):
        return ("skip" if word == "s" else "quit"), None
    if word.isdigit() and 1 <= int(word) <= len(order):
        return "jump", order[int(word) - 1]
    return "again", None


def summary(row: dict) -> str:
    """教えた穴の 1 行（scripts/teach_report.py の表の 1 行から）。"""
    import teach_report

    if "diff" not in row:
        return f"順番 {row['order']}（{row['hole']} 番）：正解は残っていない"
    diff = row["diff"]
    return (f"順番 {row['order']}（{row['hole']} 番）：最初の計算から 前 {diff['forward']:+.1f} "
            f"左 {diff['left']:+.1f} 高さ {diff['height']:+.1f} mm、ひねり {diff['roll']:+.1f}°"
            f"（{row['measured_at']}、{row['count']} 回目）"
            + (f"\n      → {guess}" if (guess := teach_report.guess_text(row)) else ""))


def run_shown(args: list[str]) -> tuple[int, list[str]]:
    """コマンドを流し、「==」で始まる行だけをその場で見せる。戻り値：終了の番号と、出力の終わりの 15 行。"""
    lines: list[str] = []
    with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, cwd=ROOT) as process:
        for line in process.stdout:
            lines.append(line.rstrip("\n"))
            if line.startswith("=="):
                print("  " + line.rstrip("\n"), flush=True)
    return process.returncode, lines[-15:]


def main() -> None:
    import hole_map
    import jog
    import pick_tube as pt
    import safe_move
    import teach_report
    from repeatability import _scene

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true",
                        help="順番と、教え終えた穴を出すだけ（腕は動かない）")
    parser.add_argument("--again", action="store_true", help="教え終えた穴も、もう一度回る")
    parser.add_argument("--no-map", action="store_true",
                        help="教えた正解から当てた位置を使わず、いつも最初の計算の位置の真上で止まる")
    parser.add_argument("--keys", action="store_true",
                        help="コントローラーではなく、キーボードで jog を動かす")
    parser.add_argument("--pad-view", type=int, default=2,
                        help="コントローラーの向き（scripts/jog.py --pad-view）")
    args = parser.parse_args()
    safe_move.ON_PI = pt.ON_PI

    rack = pt.rack_state()
    name = Path(rack["path"]).name
    print(f"棚の記録：{name}。教えられる穴を計算しています…", flush=True)
    model, data = _scene()
    plans, refused = teach_report.usable_holes(rack, model, data)
    order = teach_report.teach_order({k: tuple(rack["holes"][k]) for k in plans})

    def table() -> list[dict]:
        taught = hole_map.taught_rows(ROOT / "data" / "raw", name, jog.TAUGHT_SINCE)
        known = {k: v for k, v in taught.items() if k in plans}
        guesses = hole_map.predictions(ROOT / "data" / "raw", name, jog.TAUGHT_SINCE)
        return teach_report.table_rows(order, plans, known, model, data, guesses)

    rows = table()
    for row in rows:
        print("  " + summary(row))
    print("教えられない穴：" + ("、".join(f"{k + 1} 番" for k in sorted(refused)) or "なし"))
    if args.list:
        return
    if not sys.stdin.isatty():
        raise SystemExit("キーを読むので、自分の端末から ssh -t で流してください")

    python = sys.executable
    todo = remaining(order, {row["hole"] - 1 for row in rows if "diff" in row}, args.again)
    while todo:
        hole = todo[0]
        number = order.index(hole) + 1
        answer, wanted = read_answer(input(
            f"\n次は 順番 {number}（{hole + 1} 番の穴）。残り {len(todo)} 穴。皿にチューブを 1 本置いて"
            "（蓋は腕と反対の側）Enter。s＝飛ばす、q＝終わる、数字＝その順番の穴へ："), order)
        if answer == "quit":
            break
        if answer == "again":
            continue
        if answer == "skip":
            todo.pop(0)
            continue
        if answer == "jump":
            todo = [wanted] + [k for k in todo if k != wanted]
            continue

        began = datetime.now()
        # 当てるのに使える点：ほかの穴に教えた正解（前の置き方で教えた点も数える）
        everywhere = hole_map.all_taught(ROOT / "data" / "raw", jog.TAUGHT_SINCE)
        others = sum(1 for rack_name, holes in everywhere.items() for k in holes
                     if (rack_name, k) != (name, hole))
        how = (["--jog"] if args.no_map or others < hole_map.MIN_PLANE else ["--mapped", "--stop-at-hole"])
        code, tail = run_shown([python, "scripts/pick_tube.py", "--rack", "--once", *how, "--hole",
                                str(hole + 1), "--run"])
        context = jog.CONTEXT
        carried = (code == 0 and context.exists()
                   and datetime.fromtimestamp(context.stat().st_mtime) >= began
                   and json.loads(context.read_text(encoding="utf-8"))["place"].get("index") == hole)
        if not carried:
            print("\n".join(tail))
            raise SystemExit("穴の上まで運べませんでした。腕は、止まった所で保持しています。上の出力を見て、"
                             "直してからもう一度流してください")
        while True:
            pad = [] if args.keys else ["--pad", "--pad-view", str(args.pad_view)]
            subprocess.run([python, "scripts/jog.py", *pad], cwd=ROOT)
            if safe_move.read_raw()[6] >= STILL_HELD_BELOW:
                break
            if input("まだチューブを持っています。Enter でもう一度 jog、q で終わる"
                     "（腕は持ったまま止まる）：").strip().lower() == "q":
                return
        now = table()
        print("  " + summary(next(row for row in now if row["hole"] == hole + 1)), flush=True)
        run = teach_report.stop_run(now)
        print(f"  当てた位置と正解の横の差が {teach_report.STOP_MM:g} mm 以内：続けて {run} 穴"
              + (f"（{teach_report.STOP_RUN} 穴になったので、教えるのはここで終えてよい）"
                 if run >= teach_report.STOP_RUN else f"（{teach_report.STOP_RUN} 穴で終わり）"), flush=True)
        if input("チューブを棚から抜いたら Enter（腕が待機の場所へ戻ります）。"
                 "q＝ここで終わる：").strip().lower() == "q":
            return
        code, tail = run_shown([python, "scripts/leave_rack.py", "--run"])
        if code != 0:
            print("\n".join(tail))
            raise SystemExit("待機の場所へ戻れませんでした。腕は、止まった所で保持しています")
        if any(row["hole"] == hole + 1 and "diff" in row for row in table()):
            todo.pop(0)  # 正解を残さずに終えた穴は、次もこの穴から（s で飛ばせる）
    print("\nここまでの結果：")
    for row in table():
        print("  " + summary(row))


if __name__ == "__main__":
    main()
