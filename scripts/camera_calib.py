"""真上のカメラを測る道具にする。格子の写真からレンズの歪みを求め、机に置いた格子からカメラの位置と向きを求める。

座標は机に置いた格子で決める。原点は画像で左下に写る交点、x と y は格子の辺の向き、z は机から上向き（mm）。
格子を板に貼っているときは、板の厚みだけ交点が机から浮くので、--thickness で与える。
刷った格子の 1 マスを物差しで測ったら、その値を --square で与える（既定は刷る前の 30 mm）。

    python scripts/camera_calib.py shoot 写真のフォルダ --until 15 --every 2
        Pi の上で、真上のカメラ（露出などを固定した状態）で 2 秒ごとに撮り、格子の交点が全部写った写真を
        15 枚ためる。人が格子を手に持って、撮られる合間に位置と傾きを変える（キーボードを触らずに
        済むように）。格子が画面からはみ出さないよう、手に持つ人は camera_view.py の画面を見ながら動かす
    python scripts/camera_calib.py lens 写真のフォルダ lens.json --square 30.0
        格子（内側の交点 12 × 8、1 マス 30 mm）を、位置と傾きを変えて 15 枚ほど撮った写真から、歪みを求める
    python scripts/camera_calib.py pose 写真 lens.json camera.json --thickness 5
        机に平らに置いた格子が写った 1 枚から、カメラの位置と向きを求める。
        同じ写真に写っている目印（ArUco）の机の上の位置も記録する。あとで、カメラが動いていないかを見るのに使う
    python scripts/camera_calib.py check 写真 camera.json --thickness 5
        別の場所に平らに置いた格子の、交点の間隔（30 mm のはず）を測る。カメラ側の誤差の目安
    python scripts/camera_calib.py drift 写真 camera.json
        目印が、記録した位置から何 mm 動いて見えるか。カメラか机が動いたら大きくなる
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

SQUARE_MM, INNER = 30.0, (12, 8)  # scripts/print_targets.py の格子（内側の交点の数）
DICTIONARY = cv2.aruco.DICT_4X4_50


def board_points(square: float = SQUARE_MM, inner: tuple[int, int] = INNER) -> np.ndarray:
    """格子の交点の位置[mm]（格子の面の上、z = 0）。find_corners が返す順。

    上から見下ろすカメラで z を上向きにするため、画像で下の行ほど y が小さくなるように振る
    （画像の右が +x、画像の上が +y）。原点は、画像で左下に写る交点になる。
    """
    cols, rows = inner
    grid = np.zeros((rows * cols, 3), np.float64)
    for row in range(rows):
        for col in range(cols):
            grid[row * cols + col, :2] = (col * square, (rows - 1 - row) * square)
    return grid


def find_corners(gray: np.ndarray, inner: tuple[int, int] = INNER) -> np.ndarray | None:
    """格子の交点の画素位置（N × 2）。見つからなければ None。

    格子は鏡に映しても同じ模様なので、検出が返す順は、鏡写しの向きになることがある。
    画像の上で「行の向き × 列の向き」が右回りになるようにそろえる。180° 回った向きは区別できない。
    """
    found, corners = cv2.findChessboardCornersSB(gray, inner, flags=cv2.CALIB_CB_ACCURACY)
    if not found:
        return None
    grid = corners.reshape(inner[1], inner[0], 2).astype(np.float64)
    along, down = grid[0, -1] - grid[0, 0], grid[-1, 0] - grid[0, 0]
    if along[0] * down[1] - along[1] * down[0] < 0:
        grid = grid[::-1]
    return grid.reshape(-1, 2)


def calibrate_lens(corner_sets: list[np.ndarray], size: tuple[int, int],
                   square: float = SQUARE_MM) -> tuple[np.ndarray, np.ndarray, float]:
    """何枚かの格子の交点から、カメラの行列と歪みの係数を求める。3 つ目は、当てはめの残り[画素]。"""
    objects = [board_points(square).astype(np.float32) for _ in corner_sets]
    images = [c.astype(np.float32).reshape(-1, 1, 2) for c in corner_sets]
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(objects, images, size, None, None)
    return matrix, distortion.ravel(), float(rms)


def camera_pose(corners: np.ndarray, matrix: np.ndarray, distortion: np.ndarray,
                thickness: float = 0.0, square: float = SQUARE_MM) -> tuple[np.ndarray, np.ndarray, float]:
    """机に平らに置いた格子の交点から、カメラの位置と向き（回転ベクトル、並進）を求める。

    机の面を z = 0 にするので、格子の交点は z = thickness にあるとして解く。3 つ目は残り[画素]。
    """
    points = board_points(square)
    points[:, 2] = thickness
    ok, rvec, tvec = cv2.solvePnP(points, corners.reshape(-1, 1, 2), matrix, distortion)
    if not ok:
        raise ValueError("カメラの位置を解けませんでした")
    again, _ = cv2.projectPoints(points, rvec, tvec, matrix, distortion)
    residual = float(np.sqrt(np.mean(np.sum((again.reshape(-1, 2) - corners) ** 2, axis=1))))
    return rvec.ravel(), tvec.ravel(), residual


def to_pixel(points_mm: np.ndarray, camera: dict) -> np.ndarray:
    """机の座標の点[mm]（N × 3）が、画像のどこに写るか（N × 2）。"""
    pixels, _ = cv2.projectPoints(np.asarray(points_mm, np.float64).reshape(-1, 1, 3),
                                  np.asarray(camera["rvec"]), np.asarray(camera["tvec"]),
                                  np.asarray(camera["matrix"]), np.asarray(camera["distortion"]))
    return pixels.reshape(-1, 2)


def to_table(pixels: np.ndarray, height: float, camera: dict) -> np.ndarray:
    """画素（N × 2）を、机から height[mm] の高さの面の上の点（N × 2）に直す。

    カメラは 1 台なので、高さは与えるしかない。高さを h 読み違えると、カメラの真下から r 離れた所で、
    およそ h × r ÷ カメラの高さ だけ横にずれる。
    """
    matrix, distortion = np.asarray(camera["matrix"]), np.asarray(camera["distortion"])
    wanted = np.asarray(pixels, np.float64).reshape(-1, 1, 2)
    rays = cv2.undistortPoints(wanted, matrix, distortion).reshape(-1, 2)
    rotation, _ = cv2.Rodrigues(np.asarray(camera["rvec"], np.float64))
    centre = -rotation.T @ np.asarray(camera["tvec"], np.float64)  # カメラの位置（机の座標）
    directions = (rotation.T @ np.column_stack([rays, np.ones(len(rays))]).T).T
    scale = (height - centre[2]) / directions[:, 2]
    return centre[:2] + directions[:, :2] * scale[:, None]


def camera_height(camera: dict) -> float:
    """カメラの、机からの高さ[mm]。"""
    rotation, _ = cv2.Rodrigues(np.asarray(camera["rvec"], np.float64))
    return float(abs((-rotation.T @ np.asarray(camera["tvec"], np.float64))[2]))


def find_markers(gray: np.ndarray) -> dict[int, np.ndarray]:
    """写っている目印（ArUco）の番号と、4 つの角の画素位置（画素より細かく読む）。

    角を細かく読み直さないと、位置は整数の画素になる。机の上で 1 画素は約 0.63 mm なので、角が 1 画素
    跳ぶだけで「0.63 mm 動いた」と読めてしまった（2026-10-21、カメラも机も動いていないのに 0.62〜0.66 mm）。
    """
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTIONARY), parameters)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(np.float64)
            for i, c in zip(ids.ravel(), corners, strict=True)}


def repose(camera: dict, seen: dict[int, np.ndarray]) -> dict:
    """写っている机の目印の角から、カメラの位置と向きだけを求め直す（レンズはそのまま）。

    目印の机の上の位置は、pose を求めたときに記録したもの（camera["markers_mm"]）。机に触れていなくても、
    カメラの写りは 1 時間ほどで 1 mm ずれていった（2026-10-21、4 個の目印がそろって同じ向きに）。
    """
    known = [(np.array(camera["markers_mm"][str(key)]), corners) for key, corners in seen.items()
             if str(key) in camera["markers_mm"]]
    if len(known) < 2:
        raise ValueError(f"記録した目印が {len(known)} 個しか写っていないので、カメラの向きを求め直せません")
    points = np.vstack([np.column_stack([desk, np.zeros(len(desk))]) for desk, _ in known])
    pixels = np.vstack([corners for _, corners in known])
    ok, rvec, tvec = cv2.solvePnP(points, pixels.reshape(-1, 1, 2), np.asarray(camera["matrix"]),
                                  np.asarray(camera["distortion"]), np.asarray(camera["rvec"], np.float64),
                                  np.asarray(camera["tvec"], np.float64), useExtrinsicGuess=True)
    if not ok:
        raise ValueError("カメラの位置を解けませんでした")
    again, _ = cv2.projectPoints(points, rvec, tvec, np.asarray(camera["matrix"]),
                                 np.asarray(camera["distortion"]))
    residual = float(np.sqrt(np.mean(np.sum((again.reshape(-1, 2) - pixels) ** 2, axis=1))))
    return {**camera, "rvec": rvec.ravel().tolist(), "tvec": tvec.ravel().tolist(),
            "reposed_markers": len(known), "repose_rms_px": round(residual, 3)}


def marker_agreement(camera: dict, seen: dict[int, np.ndarray]) -> dict[int, float]:
    """記録した目印 1 枚ずつについて、ほかの目印だけで求め直したカメラで、その目印の写った中心を机の上に置き、
    記録した中心からのずれ[mm]。目印が動いたり、読み違えたりすると、その 1 枚だけが大きくなる。

    1 枚抜いても 3 枚残るよう、記録した目印が 4 枚以上写っているときだけ求める（2 枚では、2 枚を結ぶ線の
    まわりの傾きが決まらない）。"""
    known = {key: corners for key, corners in seen.items() if str(key) in camera["markers_mm"]}
    if len(known) < 4:
        raise ValueError(f"記録した目印が {len(known)} 枚しか写っていないので、1 枚ずつ確かめられません")
    offsets = {}
    for key, corners in known.items():
        others = repose(camera, {k: v for k, v in known.items() if k != key})
        landed = to_table(corners, 0.0, others).mean(axis=0)
        recorded = np.asarray(camera["markers_mm"][str(key)], np.float64).mean(axis=0)
        offsets[key] = float(np.linalg.norm(landed - recorded))
    return offsets


def spacing_errors(corners_mm: np.ndarray, inner: tuple[int, int] = INNER,
                   square: float = SQUARE_MM) -> np.ndarray:
    """机の座標に直した格子の交点（N × 2）について、隣り合う交点の間隔と square の差[mm]を全部返す。"""
    grid = corners_mm.reshape(inner[1], inner[0], 2)
    along = np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel()
    across = np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel()
    return np.concatenate([along, across]) - square


def load_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise SystemExit(f"{path} を読めません")
    return image


def is_new(corners: np.ndarray, kept: list[np.ndarray], apart: float) -> bool:
    """残した写真のどれとも、交点が平均 apart 画素以上ずれているか（同じような置き方の写真を重ねない）。

    find_corners は 180° 回った向きを区別しないので、逆順に並べたものとも比べる。
    """
    return all(min(np.abs(corners - other).mean(), np.abs(corners[::-1] - other).mean()) >= apart
               for other in kept)


def shoot(folder: Path, until: int, every: float, wait: float, max_seconds: float,
          apart: float = 15.0) -> int:
    """真上のカメラで every 秒ごとに撮り、格子の交点が全部写った写真だけを folder に PNG で残す（Pi の上で）。

    前に残したのと同じような置き方の写真は残さない。until 枚たまるか、max_seconds 秒たったら止める。
    残した枚数を返す。画像は部屋も写るので、リポジトリの外に置く。

    2026-10-19 の 1 回目は、20 枚すべてで格子の一部が画面の下の端からはみ出し、1 枚も使えなかった
    （手に持つ人には、カメラの画面が見えない）。決まった枚数を撮るのをやめ、使える写真がたまるまで撮る形にした。
    """
    import camera_lock  # Pi の上でだけ要る（v4l2-ctl とカメラ）

    folder.mkdir(parents=True, exist_ok=True)
    camera_lock.frame()  # カメラを開いて固定を入れる（最初の 1 回は 2〜3 秒かかる）
    print(f"{wait:.0f} 秒後に撮り始めます。{every:.0f} 秒ごとに撮り、使える写真が {until} 枚たまったら"
          f"止めます（長くても {max_seconds:.0f} 秒）", flush=True)
    time.sleep(wait)
    kept: list[np.ndarray] = []
    tries = 0
    deadline = time.monotonic() + max_seconds
    while len(kept) < until and time.monotonic() < deadline:
        started = time.monotonic()
        image = camera_lock.frame()
        tries += 1
        corners = find_corners(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        if corners is None:
            note = "格子が全部は写っていない"
        elif not is_new(corners, kept, apart):
            note = "前と同じような置き方なので残さない"
        else:
            kept.append(corners)
            cv2.imwrite(str(folder / f"board_{len(kept):02d}.png"), image)
            note = f"残した（{len(kept)}/{until}）"
        print(f"{tries:3d}: {note}", flush=True)
        time.sleep(max(0.0, every - (time.monotonic() - started)))
    print(f"{tries} 回撮って、{len(kept)} 枚を残しました。書きました: {folder}")
    return len(kept)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    take = commands.add_parser("shoot")
    take.add_argument("folder", type=Path)
    take.add_argument("--until", type=int, default=15, help="使える写真がこれだけたまったら止める")
    take.add_argument("--every", type=float, default=2.0, help="撮る間隔[秒]")
    take.add_argument("--wait", type=float, default=5.0, help="1 枚目の前に待つ時間[秒]")
    take.add_argument("--max-seconds", type=float, default=180.0, help="長くてもこれだけで止める[秒]")
    lens = commands.add_parser("lens")
    lens.add_argument("folder", type=Path)
    lens.add_argument("out", type=Path)
    lens.add_argument("--square", type=float, default=SQUARE_MM, help="刷った格子の 1 マス[mm]（実測）")
    pose = commands.add_parser("pose")
    pose.add_argument("image", type=Path)
    pose.add_argument("lens", type=Path)
    pose.add_argument("out", type=Path)
    pose.add_argument("--thickness", type=float, default=0.0, help="格子を貼った板の厚み[mm]")
    pose.add_argument("--square", type=float, default=SQUARE_MM, help="刷った格子の 1 マス[mm]（実測）")
    check = commands.add_parser("check")
    check.add_argument("image", type=Path)
    check.add_argument("camera", type=Path)
    check.add_argument("--thickness", type=float, default=0.0)
    check.add_argument("--square", type=float, default=None,
                       help="刷った格子の 1 マス[mm]。省くと、pose のときに使った値")
    drift = commands.add_parser("drift")
    drift.add_argument("image", type=Path)
    drift.add_argument("camera", type=Path)
    args = parser.parse_args()

    if args.command == "shoot":
        shoot(args.folder, args.until, args.every, args.wait, args.max_seconds)
        return

    if args.command == "lens":
        sets, size = [], None
        for path in sorted(args.folder.glob("*.*")):
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            corners = None if gray is None else find_corners(gray)
            print(f"{path.name}: " + ("格子が見つかりません" if corners is None else "使う"))
            if corners is not None:
                sets.append(corners)
                size = gray.shape[::-1]
        if len(sets) < 8:
            raise SystemExit(f"格子が見つかった写真が {len(sets)} 枚しかありません（8 枚以上要ります）")
        matrix, distortion, rms = calibrate_lens(sets, size, args.square)
        result = {"size": size, "matrix": matrix.tolist(), "distortion": distortion.tolist(),
                  "rms_px": round(rms, 3), "images": len(sets), "square_mm": args.square}
        args.out.write_text(json.dumps(result, indent=1))
        print(f"{len(sets)} 枚、当てはめの残り {rms:.3f} 画素、"
              f"焦点距離 {matrix[0, 0]:.0f} / {matrix[1, 1]:.0f} 画素")
        return

    gray = load_gray(args.image)
    if args.command == "pose":
        lens_data = json.loads(args.lens.read_text())
        if tuple(lens_data["size"]) != gray.shape[::-1]:
            raise SystemExit(f"画像の大きさが違います（歪みを求めたときは {lens_data['size']}）")
        corners = find_corners(gray)
        if corners is None:
            raise SystemExit("格子が見つかりません")
        matrix, distortion = np.array(lens_data["matrix"]), np.array(lens_data["distortion"])
        rvec, tvec, residual = camera_pose(corners, matrix, distortion, args.thickness, args.square)
        camera = {**lens_data, "rvec": rvec.tolist(), "tvec": tvec.tolist(),
                  "pose_residual_px": round(residual, 3), "square_mm": args.square,
                  "thickness_mm": args.thickness}
        camera["markers_mm"] = {str(i): to_table(c, 0.0, camera).round(2).tolist()
                                for i, c in sorted(find_markers(gray).items())}
        args.out.write_text(json.dumps(camera, indent=1))
        print(f"カメラの高さ {camera_height(camera):.0f} mm、残り {residual:.3f} 画素、"
              f"目印 {len(camera['markers_mm'])} 個の位置を記録しました")
        return

    camera = json.loads(args.camera.read_text())
    if args.command == "check":
        corners = find_corners(gray)
        if corners is None:
            raise SystemExit("格子が見つかりません")
        square = args.square if args.square is not None else camera.get("square_mm", SQUARE_MM)
        errors = spacing_errors(to_table(corners, args.thickness, camera), square=square)
        print(f"交点の間隔 {len(errors)} か所：平均のずれ {errors.mean():+.3f} mm、"
              f"ばらつき {errors.std():.3f} mm、最大 {np.abs(errors).max():.3f} mm")
    else:
        seen = find_markers(gray)
        for key, before in camera["markers_mm"].items():
            if int(key) not in seen:
                print(f"目印 {key}: 写っていません")
                continue
            moved = to_table(seen[int(key)], 0.0, camera) - np.array(before)
            print(f"目印 {key}: 平均 ({moved[:, 0].mean():+.2f}, {moved[:, 1].mean():+.2f}) mm、"
                  f"最大 {np.linalg.norm(moved, axis=1).max():.2f} mm")


if __name__ == "__main__":
    main()
