"""真上のカメラと腕の位置関係を、腕に貼った丸いシールを写して求める。

カメラは支柱に付いているだけなので、ケーブルを引いたり支柱に触れたりすると動く。2026-10-12 には、
机の上の物を動かしたときにケーブルが引かれ、位置が約 5 cm ずれて、つかむ試験を続けられなくなった。
動くたびにやり直せるように、位置合わせを腕とカメラだけで済ませる。

やり方
1. 腕を ALIGN_POSES の位置へ順に動かす。写真を撮るので 1 か所ごとに止まるが、間はなめらかに動かす。
2. それぞれで関節の角度を読み、シールが画像のどこに写ったかを取る。
3. 関節の角度からモデルで計算したシールの位置が、画像の上で実際の位置に重なるように、
   カメラの位置と向き（6 つの数）と、シールが腕のどこに貼ってあるか（3 つの数）を最小二乗で求める。

    python scripts/camera_align.py              動かす位置と経路の検査だけ（腕は動かない）
    python scripts/camera_align.py --run        実際に動かして求め、data/raw/camera_align_日付.json に書く
    python scripts/camera_align.py --check      今の姿勢のまま、シールが見込みの位置に写っているかを見る
                                                （カメラが動いていないかの確認）

座標は腕が基準：原点は旋回軸の真下の机の面、前が +x、腕から見て左が +y、上が +z、単位は mm。

前提と限界
- レンズは歪みのないものとして扱う。歪みの分は、残りに入る。焦点距離は、2026-10-15 から一緒に求める
  （それまでは FOCAL_PX に固定していた。シールの高さが 185〜230 mm、画像の中ほどだけの姿勢で合わせていたので、
  画像の左の端にある棚の上の板（高さ 55 mm）では、腕で教えた穴の位置から 9〜12 mm ずれた）。
  焦点距離とカメラの高さを分けるには、シールの高さがばらついていることが要る。棚の上に低い姿勢を足してある
- モデルの腕の形（リンクの長さ、関節の原点）が正しいとして合わせる。腕のモデルのずれは、カメラの位置に混ざる。
  求まるのは「このカメラで見た位置へ、この腕の計算で行くための対応」で、カメラ単体の正確な位置ではない。
- シールは、工具を真下に向けたときに真上から見える面に貼る。手首とグリッパのどちらの部品に付いているかは、
  両方で合わせて、残りが小さいほうを取る（手首をひねった姿勢を混ぜてあるので区別できる）。
- 皿の上の物はどけてから動かす。腕は机から 40 mm 以上の高さを通るが、物の上を越える検査はしていない。
- 棚は、いちばん新しく読んだ位置（data/raw/rack_*.json）にあるとして、その上の板（外形に 15 mm の余裕）の
  上では、爪の先が上の板から RACK_CLEAR_MM 以上離れない姿勢と、その姿勢へ向かう経路を使わない。棚にチューブが
  立っていないこと（立っていると、蓋が 121 mm まで来る）
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_lock  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FOCAL_PX = 908.0  # 1280 画素幅での焦点距離。仕様の水平の画角（約 70°）と、物の写る大きさから
IMAGE_CENTRE = (640.0, 360.0)
STICKER_MM = 8.0
# シールの色（OpenCV の HSV の範囲。赤は色相の両端にまたがるので 2 つ）
STICKER_HSV = {"red": [((0, 90, 110), (18, 255, 255)), ((168, 90, 110), (180, 255, 255))],
               "green": [((40, 70, 60), (90, 255, 255))], "yellow": [((20, 90, 120), (38, 255, 255))],
               "pink": [((140, 60, 120), (167, 255, 255))]}
BODIES = ("gripper", "wrist")  # シールが付いている部品の候補
GRIP_RAW = 2020  # 動かす間は爪を閉じておく
FLOOR_MM = 35.0  # 動かす間の先端の下限
# 先端を置く位置（旋回軸からの距離 mm、左への向き 度、高さ mm、手首のひねり 度、工具を前へ傾ける角度 度）。
# 画面の広い範囲と、2 つの高さ、3 つのひねりを混ぜる。工具を傾けた姿勢も入れる：真下向きだけだと、
# 「シールが部品のどの高さに付いているか」と「カメラの高さ」が区別できず、どちらも決まらない
ALIGN_POSES = (
    (130, -50, 50, 0, 0), (130, -15, 50, 50, 0), (130, 20, 50, -50, 0), (130, 50, 50, 0, 0),
    (170, 50, 50, 50, 0), (170, 20, 50, 0, 0), (170, -15, 50, -50, 0), (170, -50, 50, 50, 0),
    (210, -50, 50, 0, 0), (210, -15, 50, 50, 0), (210, 20, 50, -50, 0), (210, 50, 50, 0, 0),
    (150, 30, 80, 50, 0), (150, -30, 80, -50, 0), (170, 0, 80, 0, 0),
    (230, 40, 60, 0, 30), (230, 0, 60, 40, 30), (230, -40, 60, -40, 30),
    (260, 20, 70, 0, 40), (260, -20, 70, 0, 40),
)
# 棚の上（2026-10-15 の配置で、棚は旋回軸から前 95〜290 mm、左 −100〜−270 mm）。爪の先が上の板から 33 mm と
# 78 mm 上になる 2 つの高さで、届く傾きのうちいちばん小さいもの（モデルで調べた）。皿の側の列から順に回る
RACK_POSES = (
    (191, -43, 95, 0, 10), (191, -43, 140, 50, 30), (239, -33, 95, 0, 20), (239, -33, 140, 50, 30),
    (291, -27, 95, 0, 30), (291, -27, 140, 50, 30), (319, -35, 95, 50, 30), (319, -35, 140, -50, 40),
    (272, -43, 95, 50, 20), (272, -43, 140, -50, 30), (232, -53, 95, 50, 10), (232, -53, 140, -50, 30),
    (278, -60, 95, -50, 20), (278, -60, 140, 0, 30), (312, -50, 95, -50, 30), (312, -50, 140, 0, 40),
    (354, -43, 95, -50, 40),
)
MIN_POSES = 8
RACK_CLEAR_MM = 30.0  # 棚の上では、爪の先を上の板からこれ以上離す
RACK_MARGIN_MM = 15.0  # 棚の外形に足す余裕（読んだ位置のずれの分）
RACK_HALF_MM = (100.0, 85.0)  # 上の板の半分の大きさ（列の向き、列どうしの向き）。製品の図で 200 × 170 mm


def capture() -> np.ndarray:
    """今のカメラの画像。露出・白・焦点・ゲインを固定の値に入れ直してから撮る（scripts/camera_lock.py）。"""
    return camera_lock.frame()


def find_sticker(image: np.ndarray, colour: str = "red",
                 px_per_mm: float = 2.1) -> tuple[float, float] | None:
    """丸いシールの中心の画素。色で切り出し、大きさがシールらしく、いちばん丸いかたまりを取る。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(image.shape[:2], np.uint8)
    for low, high in STICKER_HSV[colour]:
        mask |= cv2.inRange(hsv, np.array(low), np.array(high))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    expected = math.pi * (STICKER_MM / 2 * px_per_mm) ** 2
    best = None
    for contour in contours:
        area, around = cv2.contourArea(contour), cv2.arcLength(contour, True)
        if not expected / 2.5 <= area <= expected * 2.5 or around == 0:
            continue
        roundness = 4 * math.pi * area / around**2
        if roundness > 0.75 and (best is None or roundness > best[0]):
            moments = cv2.moments(contour)
            best = (roundness, moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
    return None if best is None else (best[1], best[2])


def looking_down(under: tuple[float, float] = (190.0, 0.0), height: float = 540.0) -> dict:
    """真下を向いたカメラ（合わせ始めの見当）。画像の右が腕の左、画像の下が腕の前に写る向き。"""
    rotation = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    position = np.array([under[0], under[1], height])
    rvec, _ = cv2.Rodrigues(rotation)
    return {"rvec": rvec.ravel().tolist(), "tvec": (-rotation @ position).tolist(),
            "focal_px": FOCAL_PX, "centre": list(IMAGE_CENTRE)}


def project(points: np.ndarray, camera: dict) -> np.ndarray:
    """腕の座標の点（N × 3、mm）が、画像のどこに写るか（N × 2）。"""
    rotation, _ = cv2.Rodrigues(np.asarray(camera["rvec"], np.float64))
    seen = np.asarray(points, np.float64).reshape(-1, 3) @ rotation.T + np.asarray(camera["tvec"], np.float64)
    return np.asarray(camera["centre"]) + camera["focal_px"] * seen[:, :2] / seen[:, 2:3]


def to_table(pixel: tuple[float, float], height: float, camera: dict) -> tuple[float, float]:
    """画素を、机から height[mm] の高さの面の上の点（前、左）に直す。

    カメラは 1 台なので、高さは与えるしかない。高さを読み違えると、カメラの真下から離れた所ほど横にずれる。
    """
    rotation, _ = cv2.Rodrigues(np.asarray(camera["rvec"], np.float64))
    position = -rotation.T @ np.asarray(camera["tvec"], np.float64)
    ray = rotation.T @ np.array([(pixel[0] - camera["centre"][0]) / camera["focal_px"],
                                 (pixel[1] - camera["centre"][1]) / camera["focal_px"], 1.0])
    point = position + ray * (height - position[2]) / ray[2]
    return float(point[0]), float(point[1])


def camera_position(camera: dict) -> np.ndarray:
    """カメラの位置（腕の座標、mm）。"""
    rotation, _ = cv2.Rodrigues(np.asarray(camera["rvec"], np.float64))
    return -rotation.T @ np.asarray(camera["tvec"], np.float64)


def body_frames(raw: dict[int, int]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """関節の読みから、候補の部品それぞれの位置（腕の座標、mm）と向きを、モデルで計算する。"""
    import mujoco
    from arm import PAN_AXIS_X, TABLE_Z
    from repeatability import _scene
    from safe_move import raw_to_angles

    model, data = _scene()
    for name, angle in raw_to_angles(raw).items():
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    mujoco.mj_kinematics(model, data)
    frames = {}
    for name in BODIES:
        body = model.body(name).id
        origin = data.xpos[body] * 1000 - np.array([PAN_AXIS_X, 0.0, TABLE_Z])
        frames[name] = (origin, data.xmat[body].reshape(3, 3).copy())
    return frames


def solve(frames: list[tuple[np.ndarray, np.ndarray]], pixels: np.ndarray, start: dict | None = None,
          focal: bool = False) -> dict:
    """部品の位置・向きと、そのときにシールが写った画素の組から、カメラとシールの位置を求める。

    frames は 1 姿勢ごとの（部品の原点、向きの行列）。求めるのは、カメラの回転ベクトルと並進、
    部品の座標で見たシールの位置の、合わせて 9 つの数。focal なら、焦点距離も（10 個目）。
    """
    start = start or looking_down()
    origins = np.array([origin for origin, _ in frames])
    turns = np.array([turn for _, turn in frames])

    def unpack(values):
        camera = {**start, "rvec": values[:3].tolist(), "tvec": values[3:6].tolist()}
        if focal:
            camera["focal_px"] = float(values[9])
        return camera, origins + turns @ values[6:9]

    def residual(values):
        camera, points = unpack(values)
        return (project(points, camera) - pixels).ravel()

    first = np.concatenate([start["rvec"], start["tvec"], np.zeros(3)])
    if focal:
        first = np.concatenate([first, [start["focal_px"]]])
    fit = least_squares(residual, first, loss="soft_l1", f_scale=3.0)
    camera, points = unpack(fit.x)
    errors = np.linalg.norm(project(points, camera) - pixels, axis=1)
    return {**camera, "offset_mm": fit.x[6:9].tolist(), "rms_px": float(np.sqrt(np.mean(errors**2))),
            "max_px": float(errors.max()), "errors_px": errors.round(2).tolist()}


def solve_either_body(observed: list[dict], focal: bool = False) -> dict:
    """シールが付いている部品の候補それぞれで合わせて、残りの小さいほうを返す。"""
    pixels = np.array([item["pixel"] for item in observed], np.float64)
    results = []
    for name in BODIES:
        result = solve([item["frames"][name] for item in observed], pixels, focal=focal)
        results.append({**result, "body": name})
    return min(results, key=lambda result: result["rms_px"])


def rack_frame() -> tuple[np.ndarray, np.ndarray] | None:
    """いちばん新しく読んだ棚の、上の板の中心と、列の向きの単位ベクトル（腕の座標）。なければ None。"""
    files = sorted((ROOT / "data" / "raw").glob("rack_[0-9]*.json"))
    if not files:
        return None
    rack = json.loads(files[-1].read_text(encoding="utf-8"))
    if rack.get("filled"):
        raise SystemExit("棚にチューブが立っている記録があります。抜いてから、"
                         "scripts/pick_tube.py --locate-rack で棚を読み直してください")
    angle = math.radians(rack.get("angle_deg", 0.0))
    return np.array(rack["centre"], float), np.array([math.cos(angle), math.sin(angle)])


def too_low_over_rack(tip: tuple[float, float, float], rack: tuple[np.ndarray, np.ndarray] | None,
                      rack_top: float = 55.0) -> bool:
    """爪の先（前、左、高さ）が、棚の上の板の外形（余裕込み）の上にあって、板から RACK_CLEAR_MM 以内か。"""
    if rack is None:
        return False
    centre, along = rack
    offset = np.array(tip[:2]) - centre
    inside = (abs(offset @ along) <= RACK_HALF_MM[0] + RACK_MARGIN_MM
              and abs(offset @ np.array([-along[1], along[0]])) <= RACK_HALF_MM[1] + RACK_MARGIN_MM)
    return inside and tip[2] < rack_top + RACK_CLEAR_MM


def path_too_low_over_rack(start: dict[int, int], goal: dict[int, int],
                           rack: tuple[np.ndarray, np.ndarray] | None, model, data, steps: int = 20) -> bool:
    """関節を一緒に、まっすぐ（関節の空間で）動かす経路のどこかで、爪の先が棚の上で低すぎるか。"""
    from teach_point import jaw_tip

    if rack is None:
        return False
    for k in range(steps + 1):
        point = {sid: round(start[sid] + (goal[sid] - start[sid]) * k / steps) for sid in goal}
        if too_low_over_rack(jaw_tip(point, model, data), rack):
            return True
    return False


def sticker_position(raw: dict[int, int], camera: dict) -> np.ndarray:
    """今の関節の読みから計算した、シールの位置（腕の座標、mm）。"""
    origin, turn = body_frames(raw)[camera["body"]]
    return origin + turn @ np.asarray(camera["offset_mm"])


def latest() -> dict:
    """いちばん新しい位置合わせの結果。なければ、やり方を示して止まる。"""
    files = sorted((ROOT / "data" / "raw").glob("camera_align_*.json"))
    if not files:
        raise SystemExit("カメラと腕の位置合わせがまだありません。"
                         "scripts/camera_align.py --run を先に実行してください")
    return json.loads(files[-1].read_text(encoding="utf-8"))


def drift(camera: dict, raw: dict[int, int], image: np.ndarray,
          colour: str | None = None) -> float | None:
    """今の姿勢で、シールが見込みの位置から何 mm ずれて写っているか（シールの高さの面で）。なければ None。"""
    seen = find_sticker(image, colour or camera.get("colour", "red"))
    if seen is None:
        return None
    point = sticker_position(raw, camera)
    there = to_table(seen, float(point[2]), camera)
    return float(math.hypot(there[0] - point[0], there[1] - point[1]))


def pose_raw(distance: float, bearing_deg: float, height: float, roll_deg: float,
             pitch_deg: float = 0.0) -> tuple[dict[int, int], float]:
    """先端をこの位置に置く姿勢の生値と、逆運動学の残り[mm]。pitch_deg は工具を前へ傾ける角度（0 で真下）。"""
    from arm import PAN_AXIS_X, TABLE_Z, solve_ik
    from repeatability import _scene
    from safe_move import MAPPING

    model, data = _scene()
    data.qpos[model.joint("wrist_roll").qposadr] = math.radians(roll_deg)
    bearing = math.radians(bearing_deg)
    target = [PAN_AXIS_X + distance * math.cos(bearing), distance * math.sin(bearing), TABLE_Z + height]
    angles, error = solve_ik(model, data, target, pitch_deg=pitch_deg)
    step = MAPPING["deg_per_count"]
    centre = {int(k): v["raw_center"] for k, v in MAPPING["joints"].items()}
    raw = {sid: round(centre[sid] + angle / step) for sid, angle in zip((1, 2, 3, 4), angles, strict=True)}
    raw[5], raw[6] = round(centre[5] + roll_deg / step), GRIP_RAW
    return raw, error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="実際に動かして求める（既定は検査だけ）")
    parser.add_argument("--check", action="store_true", help="今の姿勢で、カメラが動いていないかを見る")
    parser.add_argument("--colour", choices=sorted(STICKER_HSV), default="red",
                        help="シールの色（既定 red）")
    args = parser.parse_args()

    import os

    from safe_move import RANGES, check_path, hold_all, read_raw, stream_to

    if (Path.home() / "trajectory.py").exists():  # Pi の上では、サーボへの命令をその場で実行する
        os.environ["SO101_ON_PI"] = "1"
        import safe_move
        safe_move.ON_PI = True

    if args.check:
        camera = latest()
        moved = drift(camera, read_raw(), capture())
        if moved is None:
            raise SystemExit("シールが見つかりません（腕がシールを上に向けていないか、色が違います）")
        print(f"シールは、見込みの位置から {moved:.1f} mm の所に写っています（位置合わせのときの残りは "
              f"{camera['rms_mm']:.1f} mm）")
        return

    from repeatability import _scene
    from teach_point import jaw_tip

    model, data = _scene()
    rack = rack_frame()
    poses = []
    for distance, bearing, height, roll, pitch in (*ALIGN_POSES, *RACK_POSES):
        raw, error = pose_raw(distance, bearing, height, roll, pitch)
        inside = all(RANGES[str(sid)]["min"] + 100 <= value <= RANGES[str(sid)]["max"] - 100
                     for sid, value in raw.items())
        note = "" if error < 1.0 and inside else "  ← 届かないので飛ばす"
        if not note and too_low_over_rack(jaw_tip(raw, model, data), rack):
            note = "  ← 棚の上で低すぎるので飛ばす"
        print(f"距離 {distance} mm、左へ {bearing:+d}°、高さ {height} mm、ひねり {roll:+d}°、"
              f"傾き {pitch}°{note}")
        if not note:
            poses.append(raw)
    current = read_raw()
    usable = []
    for raw in poses:
        ok, problems, lowest = check_path(current, raw, floor=FLOOR_MM)
        if ok and path_too_low_over_rack(current, raw, rack, model, data):
            ok, problems = False, ["途中で、棚の上を低く通る"]
        if ok:
            usable.append(raw)
            current = {**current, **raw}
        else:
            print(f"  検査に通らない姿勢を飛ばす: {problems[0]}")
    print(f"動かす姿勢 {len(usable)} か所（{MIN_POSES} か所以上要る）")
    if len(usable) < MIN_POSES:
        raise SystemExit("使える姿勢が足りません")
    if not args.run:
        print("確認のみです。実行するには --run を付けてください（皿の上の物は、先にどけること）")
        return

    import pick_tube  # ここでだけ使う（pick_tube のほうも、このファイルを使うため）

    unknown: list = []  # 蓋は見えるのに向きを決められない物も、チューブがあるとみなす
    if pick_tube.find_tubes(capture(), px_per_mm=1.74, on_tray=False, missed=unknown) or unknown:
        raise SystemExit("チューブ（か、蓋の色の物）が写っています。腕が上を通るので、"
                         "カメラに写らない所へどけてから実行してください")
    hold_all()
    observed = []
    for index, raw in enumerate(usable, start=1):
        stream_to(raw, floor=FLOOR_MM)  # 全関節を同時に、なめらかに動かす
        time.sleep(0.5)  # 揺れが収まるのを待つ
        actual = read_raw()
        pixel = find_sticker(capture(), args.colour)
        print(f"{index:2d}/{len(usable)}: " + ("シールが見つからない" if pixel is None
                                           else f"シール（{pixel[0]:.1f}, {pixel[1]:.1f}）"))
        if pixel is not None:
            frames = body_frames(actual)
            observed.append({"raw": actual, "pixel": list(pixel), "frames": frames})
    if len(observed) < MIN_POSES:
        raise SystemExit(f"シールが写ったのは {len(observed)} か所だけでした（{MIN_POSES} か所以上要る）")

    result = solve_either_body(observed, focal=True)
    position = camera_position(result)
    under = to_table(IMAGE_CENTRE, 0.0, result)
    mm_per_px = (position[2] - 100.0) / result["focal_px"]  # シールの高さ（机から約 100 mm）での 1 画素
    result.update({"measured_at": datetime.now().isoformat(timespec="seconds"), "colour": args.colour,
                   "poses": len(observed), "rms_mm": result["rms_px"] * mm_per_px,
                   "camera_mm": position.round(1).tolist(),
                   "image_centre_on_table_mm": [round(v, 1) for v in under],
                   "observations": [{"raw": item["raw"], "pixel": item["pixel"]} for item in observed]})
    out = ROOT / "data" / "raw" / f"camera_align_{datetime.now():%Y%m%d_%H%M}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"シールは {result['body']} に付いているとして合わせた。残り {result['rms_px']:.1f} 画素"
          f"（約 {result['rms_mm']:.1f} mm）、最大 {result['max_px']:.1f} 画素")
    print(f"カメラの位置：前 {position[0]:.0f}、左 {position[1]:.0f}、高さ {position[2]:.0f} mm、"
          f"焦点距離 {result['focal_px']:.0f} 画素")
    print(f"書きました: {out}")


if __name__ == "__main__":
    main()
