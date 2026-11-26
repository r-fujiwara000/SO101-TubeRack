"""真上のカメラの露出・白の合わせ方・焦点を、手動の値に固定する。Pi の上で動かす。

自動のままだと、写っている物（腕が画面に入る、物をどける）や部屋の明るさで、色と明るさが変わる。
チューブは色で切り出しているので（scripts/pick_tube.py）、写りが変わると、しきい値から外れる。

    python scripts/camera_lock.py            今の設定と、固定したい値との違いを表示する（何も変えない）
    python scripts/camera_lock.py --match    固定したうえで、今の部屋の明るさに合わせてゲインを決め直す
    python scripts/camera_lock.py --apply    固定する（ゲインは、いちばん新しい --match の結果）
    python scripts/camera_lock.py --auto     自動に戻す

中継（camera_view.py）が動いていればその画像を使い、動いていなければカメラを直接開く。v4l2-ctl を使う。
scripts/pick_tube.py は、撮るたびに固定を入れ直し、机の基準の所の明るさが外れていたら自分で --match をする。
手で --match をするのは、Pi の再起動、カメラの抜き差し、部屋の明るさが変わったあとに、先に確かめたいとき。

固定は、カメラが画像を流している間に入れないと効かない（2026-10-13）。中継を立ち上げる前に入れたら、
読み返した値は合っているのに、画像は 5 倍ほど暗く、白の温度も 3965 に変わっていた。

明るさの合わせ方（--match）：机の木の面の、物を置かない所（REFERENCE_PATCH）の明るさが REFERENCE_V に
なるように、ゲインを動かす。露出・白・焦点は動かさない。結果は data/raw/camera_lock_日時.json に残す。
2026-10-13 の朝は、昨夜のゲイン（255）のままでは基準の所が 193 に写り、皿の上の 1 本を 12 枚中 0 枚しか
読めなかった。ゲインを 130〜190（基準の所が 155〜176）にすると、4 回中 4 回読めた。

値の決め方（2026-10-12 の夜、部屋の照明だけ、Logitech C920）。照明や置き場所を変えたら、決め直す。

- 自動のときにカメラが返してくる値（露出 333、白 3155）をそのまま手動で入れても、同じ写りにはならなかった
  （黒い皿が青く写り、皿の画素の 1 割が蓋の色に入った）。自動の間は、返す値と実際の値が合っていないらしい
- 白の温度を 3250〜3750 で振り、同じ場面を 4 枚ずつ撮って検出にかけた。4 枚とも 3 本読めたのは
  3450、3550、3750。皿の色相が範囲から外れ始める 3650 より下で、真ん中の 3500 にした
- 露出は 312（31.2 ms。333 を入れても 312 になる）、ゲインは最大の 255。部屋が暗く、下げると胴が暗く写る。
  露出 624・ゲイン 110 でも同じ明るさになり、細部は増えたが、検出のばらつきは変わらなかったので採らなかった
- 焦点は、自動が選んでいた 30（カメラから机まで約 56 cm）

確かめていないこと：昼の強い光、照明の種類を変えたとき（色が変わる。合わせているのは明るさだけ）。
基準の所に物や影があると、合わせ方が狂う。
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import glob
import json
import os
import subprocess
import time
import urllib.request
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_URL = "http://127.0.0.1:8080/snapshot"  # scripts/camera_view.py の、今の 1 枚
# 明るさの基準：机の木の面の、物を置かない所（1280 × 720 の画像での x0, x1, y0, y1）と、そこの明るさ
# （HSV の V の中央値）。2026-10-15 に、棚を前へ動かして元の所（200, 450, 470, 600：狙い 165）に棚がかかった
# ので、棚の手前（画像の下）の机に移した。狙いの値は、元の所を 165 に合わせたゲイン（179）で、新しい所が 168
REFERENCE_PATCH, REFERENCE_V = (200, 450, 600, 700), 168
REFERENCE_TOLERANCE = 10  # 基準の所の明るさが、これ以上外れていたら合わせ直す

# 先に「手動にする」を入れてから、値を入れる（自動の間は、値を受け付けない）
MANUAL = {"auto_exposure": 1, "white_balance_automatic": 0, "focus_automatic_continuous": 0}
AUTOMATIC = {"auto_exposure": 3, "white_balance_automatic": 1, "focus_automatic_continuous": 1}
VALUES = {"exposure_time_absolute": 312, "gain": 255, "white_balance_temperature": 3500, "focus_absolute": 30}
# --match で試している最中の値。frame() は撮るたびに固定を確かめるので、ここに入れておかないと、試したゲインを
# 保存済みの値に戻してしまう（2026-10-14：そのせいで、ゲイン 142 のまま測り続け、「暗すぎる」で止まった）
_TRYING: dict[str, int] = {}


def device() -> str:
    """USB カメラのデバイス。/dev/video の番号は起動のたびに変わることがあるので、つながり方の名前で探す。

    Pi では、基板のカメラ用の入口などにも /dev/video の番号が付き、USB カメラが何番になるかは決まっていない
    （2026-10-13 に、再起動で 8 番から 0 番に変わった）。USB カメラが 1 台だけつながっている前提。
    """
    found = device_id()
    return os.path.realpath(found) if found else "/dev/video0"


def device_id() -> str | None:
    """USB カメラの、起動しても変わらない名前（/dev/v4l/by-id/…）。見つからなければ None。
    記録には、変わる /dev/video の番号ではなく、こちらをカメラの識別に残す。"""
    found = sorted(glob.glob("/dev/v4l/by-id/usb-*-video-index0"))
    return found[0] if found else None


def parse(text: str) -> dict[str, int]:
    """v4l2-ctl -C の出力（「名前: 値」が 1 行ずつ。値のあとに説明が付くことがある）→ {名前: 値}。"""
    values = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        if rest.split():
            values[name.strip()] = int(rest.split()[0])
    return values


def differences(now: dict[str, int], wanted: dict[str, int]) -> list[str]:
    """固定したい値と違うものを、「名前 今の値（固定は …）」の形で並べる。"""
    return [f"{name} {now.get(name, '読めない')}（固定は {value}）"
            for name, value in wanted.items() if now.get(name) != value]


def read(names: list[str]) -> dict[str, int]:
    done = subprocess.run(["v4l2-ctl", "-d", device(), "-C", ",".join(names)], capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"{device()} の設定を読めません：{done.stderr.strip()}")
    return parse(done.stdout)


def write(values: dict[str, int]) -> None:
    pairs = ",".join(f"{name}={value}" for name, value in values.items())
    subprocess.run(["v4l2-ctl", "-d", device(), "-c", pairs], check=True)


def wanted() -> dict[str, int]:
    """固定したい値。ゲインだけは、いちばん新しい --match の結果（その時の部屋の明るさに合わせた値）。"""
    files = sorted((ROOT / "data" / "raw").glob("camera_lock_*.json"))
    matched = {"gain": json.loads(files[-1].read_text(encoding="utf-8"))["gain"]} if files else {}
    return MANUAL | VALUES | matched | _TRYING


def apply() -> None:
    """固定する。カメラが画像を流している間に呼ぶこと（流していないときに入れた値は、効かなかった）。"""
    values = wanted()
    write({name: values[name] for name in MANUAL})
    write({name: values[name] for name in VALUES})


def not_locked() -> list[str]:
    """今のカメラの設定のうち、固定したい値と違うもの。空なら、固定できている。"""
    return differences(read(list(wanted())), wanted())


def reference_brightness(image) -> float:
    """画像（BGR）の、明るさの基準の所の明るさ（HSV の V は、B・G・R のいちばん大きい値）の中央値。"""
    x0, x1, y0, y1 = REFERENCE_PATCH
    patch = image[y0:y1, x0:x1].reshape(-1, 3).max(axis=1)
    return float(sorted(patch)[len(patch) // 2])


def find_gain(brightness_at: Callable[[int], float], target: float) -> int:
    """基準の所の明るさが target にいちばん近くなるゲイン（0〜255）。上げると明るくなる前提の二分法。"""
    low, high = 0, 255
    while high - low > 1:
        middle = (low + high) // 2
        if brightness_at(middle) < target:
            low = middle
        else:
            high = middle
    return min((low, high), key=lambda gain: abs(brightness_at(gain) - target))


def snapshot():
    """中継（camera_view.py）が動いていれば、今の 1 枚（BGR）。動いていなければ None。"""
    import cv2
    import numpy as np

    try:
        with urllib.request.urlopen(SNAPSHOT_URL, timeout=3) as response:
            return cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        return None


@contextlib.contextmanager
def source():
    """固定を入れた状態のカメラから、画像を 1 枚取る関数を渡す。

    中継が動いていればそこから取り、動いていなければカメラを直接開く。どちらも、カメラが画像を流している間に
    固定を入れる（流していないときに入れた値は、効かなかった）。
    """
    import cv2

    if snapshot() is not None:
        apply()
        time.sleep(1.0)  # 入れた値が画像に出るまで待つ
        yield snapshot
        return
    camera = cv2.VideoCapture(device(), cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FOURCC, int.from_bytes(b"MJPG", "little"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not camera.read()[0]:
        camera.release()
        raise SystemExit(f"{device()} から画像を取れません。ほかのスクリプトが使っていないか確かめてください")
    apply()

    def grab():
        frames = [camera.read() for _ in range(12)]  # 変えた値が出るまで、古い画像を捨てる
        if not frames[-1][0]:
            raise SystemExit("カメラから画像を取れません")
        return frames[-1][1]

    try:
        yield grab
    finally:
        camera.release()


_OPEN: dict = {}  # このプロセスで開いたままにしているカメラ（source() の中身）


def frame():
    """固定を入れたカメラの、今の 1 枚（BGR）。カメラは最初の 1 回だけ開き、プロセスが終わるまで開いておく。

    見るたびに開け閉めすると、そのたびに 2〜3 秒かかり、腕が止まって待つ時間になっていた。
    """
    if "grab" not in _OPEN:
        manager = source()
        _OPEN["grab"] = manager.__enter__()
        atexit.register(manager.__exit__, None, None, None)
    image = _OPEN["grab"]()
    # 開いた直後に入れた値が、あとで元に戻っていることがあった（2026-10-13：別のプロセスが閉じた直後に
    # 開き直したとき、ゲインが 255 に戻った）。撮るたびに確かめ、外れていたら入れ直して撮り直す
    for _ in range(3):
        if not not_locked():
            break
        apply()
        time.sleep(0.5)
        image = _OPEN["grab"]()
    return image


def measuring_frame():
    """位置を測るのに使う 1 枚（BGR）。固定の値に入れ直しても固定できなければ、撮らずに止まる。

    frame は、3 回入れ直してだめでも、そのまま撮る（記録の写真ならそれでよい）。測る写真では、焦点が変わると
    レンズの校正（焦点の距離とゆがみ）が合わなくなり、ゲインが変わると色のしきい値が外れるので、止める。"""
    image = frame()
    wrong = not_locked()
    if wrong:
        raise SystemExit("カメラの設定を、固定の値にできません：" + "、".join(wrong))
    return image


def match() -> dict:
    """今の部屋の明るさに合わせて、ゲインを決め直し、結果を data/raw に残す。"""
    def brightness_at(gain: int) -> float:
        _TRYING["gain"] = gain
        write({"gain": gain})
        time.sleep(1.0)  # 変えた値が画像に出るまで待つ
        return reference_brightness(frame())

    try:
        gain = find_gain(brightness_at, REFERENCE_V)
        seen = brightness_at(gain)
    finally:
        _TRYING.clear()
    if abs(seen - REFERENCE_V) > REFERENCE_TOLERANCE:
        raise SystemExit(f"ゲイン {gain} で、基準の所の明るさが {seen:.0f} です（狙い {REFERENCE_V}）。"
                         "部屋が暗すぎるか明るすぎます。照明を変えるか、露出の値（VALUES）を決め直してください")
    now = datetime.now()
    result = {"measured_at": now.isoformat(timespec="seconds"), "gain": gain, "brightness": seen,
              "target": REFERENCE_V, "patch": list(REFERENCE_PATCH)}
    path = ROOT / "data" / "raw" / f"camera_lock_{now:%Y%m%d_%H%M}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"ゲイン {gain} で、基準の所の明るさ {seen:.0f}（狙い {REFERENCE_V}）。書きました: {path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--apply", action="store_true", help="露出・白・焦点・ゲインを、決めた値に固定する")
    group.add_argument("--match", action="store_true",
                       help="固定したうえで、今の部屋の明るさに合わせてゲインを決め直す")
    group.add_argument("--auto", action="store_true", help="自動に戻す")
    args = parser.parse_args()

    if args.match:
        match()
    elif args.apply:
        apply()
    elif args.auto:
        write(AUTOMATIC)
    now = read([*MANUAL, *VALUES])
    print("今の設定：" + "、".join(f"{name} {value}" for name, value in now.items()))
    wrong = not_locked()
    print("固定したい値と違うもの：" + ("、".join(wrong) if wrong else "なし（固定できています）"))


if __name__ == "__main__":
    main()
