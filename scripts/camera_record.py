"""真上のカメラを 1 つの処理だけで持ち、今の 1 枚を中継し（scripts/camera_view.py と同じ /snapshot）、
記録の間は画像を時刻付きで残す（模倣学習の生記録の frames.csv と images/。形式は scripts/episode_log.py）。
Pi の上で動かす。

今の流れの撮り方（scripts/camera_lock.py）は、中継が動いていればそこから撮り、動いていなければカメラを開いて、
処理が終わるまで開いておく。だから記録する回は、pick_tube.py より先にこれを起動し、終わるまで動かしておく
（pick_tube.py --record がする）。カメラの焦点・露出・白の合わせ方には触らない（固定は camera_lock が
中継越しに入れる）。部屋が写るので、127.0.0.1 でだけ待ち受ける。

    python scripts/camera_record.py --parent PID --max-seconds 900
    GET /status                            → {"frames": …, "recording": …, …}
    GET /snapshot                          → 今の 1 枚（JPEG）
    GET /start?dir=フォルダ&camera_id=top    → そのフォルダの images/top/ と frames.csv に残し始める
    GET /stop                              → 残すのをやめる（中継は続ける）。数を返す

時刻はすべて単調時計の整数 ns。sample_ns は read() が返った直後（time_kind=read_complete。露光の時刻ではなく、
ドライバの中で待っていた時間は分からない）。available_ns は、その画像を中継で渡せるようにした直後。
画像は、カメラが送ってきた MJPG のまま残す（作り直さない）。OpenCV が生の MJPG を返さないときだけ作り直し、
そのことを camera_<id>.json の format に書く。始まり（FF D8）と終わりの印（FF D9）がそろっていない画像は、
無効の行（error に理由）にして中継にも出さない。カメラの印のあとには 0〜31 バイトの余りが付くので（11-15 の
901 枚）、終わりの印は末尾ではなく中を探す。カメラの識別は、変わらない名前（device_id、/dev/v4l/by-id/…）と、
その回の番号（device_path、/dev/videoN。起動で変わる）に分けて残す。
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import episode_log as el  # noqa: E402

HOST, PORT = "127.0.0.1", 8080  # camera_lock.SNAPSHOT_URL と同じ
WIDTH, HEIGHT = 1280, 720  # camera_lock.source と同じ
CONTROLS = ("auto_exposure", "exposure_time_absolute", "gain", "white_balance_automatic",
            "white_balance_temperature", "focus_automatic_continuous", "focus_absolute")
QUEUE_LIMIT = 300  # 書き出しを待てる枚数（約 10 秒分）。超えたら、その画像は無効の行として残す


class Session:
    """1 回の記録の書き出し先。書き出しの処理（1 つ）だけが触る。"""

    def __init__(self, folder: Path, camera_id: str):
        self.folder, self.camera_id = folder, camera_id
        (folder / "images" / camera_id).mkdir(parents=True, exist_ok=True)
        self.rows = el.RowWriter(folder / "frames.csv", el.FRAME_FIELDS, flush_every=30)
        self.written = self.invalid = 0
        self.first_ns = self.last_ns = None
        # 書き出しが追いつかず、残さなかった画像（取り込み側が足す）
        self.dropped: list[tuple[int, int, int]] = []

    def write(self, index: int, sample: int, available: int, data: bytes | None, error: str = "") -> None:
        row = {"frame_index": index, "camera_id": self.camera_id, "sample_ns": sample,
               "available_ns": available}
        if data is None or error:
            self.rows.write({**row, "valid": 0, "error": error or "read_failed", "path": ""})
            self.invalid += 1
            return
        path = Path("images") / self.camera_id / f"{index:07d}.jpg"
        (self.folder / path).write_bytes(data)
        self.rows.write({**row, "valid": 1, "error": "", "path": path.as_posix()})
        self.written += 1
        self.first_ns = sample if self.first_ns is None else self.first_ns
        self.last_ns = sample

    def close(self) -> dict:
        for index, sample, available in list(self.dropped):  # 残さなかった画像も、理由付きの行にする
            self.write(index, sample, available, None, "dropped_queue_full")
        self.rows.close()
        return {"written": self.written, "invalid": self.invalid, "dropped": len(self.dropped),
                "first_sample_ns": self.first_ns, "last_sample_ns": self.last_ns}


class Frames:
    """今の 1 枚と、残す先。取り込み（1 つ）・中継と制御（HTTP）・書き出し（1 つ）の間で共有する。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.latest: bytes | None = None
        self.count, self.latest_index, self.recent = 0, -1, []
        self.session: Session | None = None
        self.queue: queue.Queue = queue.Queue(maxsize=QUEUE_LIMIT)
        self.format = "unknown"

    def publish(self, index: int, sample: int, data: bytes | None, error: str = "") -> int:
        """取り込んだ 1 枚を中継で渡せるようにし、その時刻（available_ns）を返す。
        記録中なら書き出しへ回す（無効の画像は、理由 error 付きの行になる）。"""
        with self.lock:
            if data is not None:
                self.latest, self.latest_index = data, index
            self.count += 1
            self.recent = (self.recent + [sample])[-31:]
            session = self.session
        available = time.monotonic_ns()
        if session is not None:
            try:
                self.queue.put_nowait((session, index, sample, available, data, error))
            except queue.Full:  # 書き出しが追いつかない。取り込みは待たせず、閉じるときに無効の行として残す
                session.dropped.append((index, sample, available))
        return available

    def fps(self) -> float | None:
        with self.lock:
            recent = list(self.recent)
        if len(recent) < 2:
            return None
        return (len(recent) - 1) / ((recent[-1] - recent[0]) / 1e9)


def to_jpeg(cv2, ok: bool, buffer) -> tuple[bytes | None, str, str]:
    """read() の結果 → JPEG のバイト列、形式、無効の理由（有効なら ""）。生の MJPG（1 行のバイト列）なら
    そのまま、画像なら作り直す。"""
    if not ok or buffer is None:
        return None, "unknown", "read_failed"
    if buffer.ndim < 3:  # 生のバイト列。作り直さない（大きな 1 行を作り直そうとすると落ちる）
        data = buffer.reshape(-1).tobytes()
        if data[:2] != b"\xff\xd8":  # JPEG の始まりがない（開いた直後など）
            return None, "camera_mjpeg", "jpeg_no_soi"
        if data.rfind(b"\xff\xd9") < 2:  # 終わりの印がない＝途中で切れた（11-15 の 1419 番）
            return None, "camera_mjpeg", "jpeg_no_eoi"
        return data, "camera_mjpeg", ""
    done, encoded = cv2.imencode(".jpg", buffer, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not done:
        return None, "reencoded_jpeg_q95", "encode_failed"
    return encoded.tobytes(), "reencoded_jpeg_q95", ""


def camera_info(device: str, camera, cv2, fmt: str, device_id: str | None = None) -> dict:
    """残す前に、カメラの大きさと設定（v4l2-ctl -C）を読む。読めない値は null（仮の値で埋めない）。
    device_id は変わらない名前（同じカメラか比べる用）、device_path はその回の番号（比べない）。"""
    words = ["v4l2-ctl", "-d", device, "-C", ",".join(CONTROLS)]
    done = subprocess.run(words, capture_output=True, text=True)
    controls = {}
    for line in done.stdout.splitlines():
        name, _, value = line.partition(":")
        if value.strip():
            controls[name.strip()] = int(value.split()[0])
    fourcc = int(camera.get(cv2.CAP_PROP_FOURCC))
    return {"device_id": device_id, "device_path": device, "width": int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fourcc": fourcc.to_bytes(4, "little").decode(errors="replace"),
            "fps_setting": camera.get(cv2.CAP_PROP_FPS), "format": fmt, "time_kind": "read_complete",
            "controls": {name: controls.get(name) for name in CONTROLS},
            "controls_error": done.stderr.strip()[-300:]}


def writer_loop(frames: Frames) -> None:
    while True:
        item = frames.queue.get()
        if item is None:
            return
        if item[0] == "close":
            item[2]["result"] = item[1].close()
            item[3].set()
            continue
        session, index, sample, available, data, error = item
        try:
            session.write(index, sample, available, data, error)
        except OSError as failure:
            session.invalid += 1
            print(f"書き出せませんでした（{index}）：{failure}", file=sys.stderr, flush=True)


def make_handler(frames: Frames, start_session):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # 1 枚ごとの記録は出さない
            pass

        def reply(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def json(self, code: int, data: dict) -> None:
            self.reply(code, json.dumps(data, ensure_ascii=False).encode())

        def do_GET(self):  # noqa: N802
            url = urllib.parse.urlparse(self.path)
            query = dict(urllib.parse.parse_qsl(url.query))
            if url.path == "/snapshot":
                with frames.lock:
                    data = frames.latest
                if not data:
                    return self.json(503, {"error": "まだ画像がない"})
                return self.reply(200, data, "image/jpeg")
            if url.path == "/status":
                with frames.lock:
                    status = {"frames": frames.count, "latest_index": frames.latest_index,
                              "recording": frames.session is not None, "queue": frames.queue.qsize(),
                              "format": frames.format}
                return self.json(200, {**status, "fps": frames.fps(), "now_ns": time.monotonic_ns()})
            if url.path == "/start":
                if "dir" not in query:
                    return self.json(400, {"error": "dir がない"})
                try:
                    info = start_session(Path(query["dir"]), query.get("camera_id", "top"))
                except (OSError, RuntimeError) as failure:
                    return self.json(409, {"error": str(failure)})
                return self.json(200, info)
            if url.path == "/stop":
                with frames.lock:
                    session, frames.session = frames.session, None
                if session is None:
                    return self.json(409, {"error": "記録していない"})
                done, box = threading.Event(), {}
                frames.queue.put(("close", session, box, done))
                done.wait(timeout=30)
                return self.json(200, {"stopped_ns": time.monotonic_ns(), **box.get("result", {})})
            return self.json(404, {"error": "ない"})

    return Handler


def serve(parent: int | None, max_seconds: float) -> None:
    import cv2
    from camera_lock import device as find_device
    from camera_lock import device_id as find_id

    device, stable = find_device(), find_id()
    camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FOURCC, int.from_bytes(b"MJPG", "little"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    camera.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # 生の MJPG のまま受け取る（作り直さない）
    first, fmt = None, "unknown"
    for _ in range(30):  # 開いた直後の画像は壊れていることがある（camera_lock も 12 枚捨てる）
        first, fmt, _ = to_jpeg(cv2, *camera.read())
        if first is not None:
            break
    if first is None:
        camera.release()
        raise SystemExit(f"{device} から画像を取れません。"
                         "ほかの処理（camera_view.py など）が使っていないか確かめてください")
    frames = Frames()
    frames.format = fmt

    def start_session(folder: Path, camera_id: str) -> dict:
        if not (folder / "meta.json").exists():
            raise RuntimeError(f"meta.json がないフォルダです：{folder}")
        info = {**camera_info(device, camera, cv2, frames.format, stable), "camera_id": camera_id,
                "started_ns": time.monotonic_ns()}
        el.write_json(folder / f"camera_{camera_id}.json", info)
        with frames.lock:
            if frames.session is not None:
                raise RuntimeError("もう記録しています")
            frames.session = Session(folder, camera_id)
        return info

    try:
        server = ThreadingHTTPServer((HOST, PORT), make_handler(frames, start_session))
    except OSError as failure:
        camera.release()
        raise SystemExit(f"{HOST}:{PORT} を使えません（camera_view.py が動いていませんか）："
                         f"{failure}") from None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    writer = threading.Thread(target=writer_loop, args=(frames,), daemon=True)
    writer.start()
    # 止める合図（stop_server の terminate）でも、下の finally で書きかけの表を閉じてから終わる
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"カメラ係：{device}、{fmt}、http://{HOST}:{PORT}", flush=True)
    began, index = time.monotonic(), 0
    frames.publish(index, time.monotonic_ns(), first)
    try:
        while time.monotonic() - began < max_seconds:
            if parent is not None and os.getppid() != parent:  # 起動した処理が終わったら止まる
                break
            ok, buffer = camera.read()
            sample = time.monotonic_ns()
            data, fmt_now, error = to_jpeg(cv2, ok, buffer)
            index += 1
            if data is not None and fmt_now != frames.format:
                frames.format = f"{frames.format}+{fmt_now}"
            frames.publish(index, sample, data, error)
    finally:
        with frames.lock:
            session, frames.session = frames.session, None
        if session is not None:
            done, box = threading.Event(), {}
            frames.queue.put(("close", session, box, done))
            done.wait(timeout=30)
        frames.queue.put(None)
        writer.join(timeout=30)
        server.shutdown()
        camera.release()


# ---- 呼ぶ側（pick_tube.py、record_probe.py）から使う
def request(path: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(f"http://{HOST}:{PORT}{path}", timeout=timeout) as response:
        return json.loads(response.read())


def start_server(max_seconds: float = 900.0, wait_s: float = 15.0) -> subprocess.Popen:
    """カメラ係を起動し、画像が出始めるまで待つ。だめなら止めて SystemExit（腕を動かす前に止まる）。"""
    try:
        request("/status", timeout=1)
        raise SystemExit(f"{HOST}:{PORT} でもう中継が動いています（camera_view.py など）。"
                         "止めてから記録してください")
    except OSError:
        pass
    words = [sys.executable, str(Path(__file__).resolve()), "--parent", str(os.getpid()),
             "--max-seconds", str(max_seconds)]
    process = subprocess.Popen(words, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            output = (process.stdout.read() or "").strip()[-300:]
            raise SystemExit("カメラ係が起動できませんでした：" + output)
        try:
            if request("/status", timeout=1)["frames"] > 1:
                return process
        except OSError:
            pass
        time.sleep(0.2)
    process.terminate()
    raise SystemExit(f"カメラ係が {wait_s:.0f} 秒で画像を出しませんでした")


def stop_server(process: subprocess.Popen) -> str:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
    return (process.stdout.read() if process.stdout else "") or ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parent", type=int, help="この処理が終わったら止まる（起動した側の PID）")
    parser.add_argument("--max-seconds", type=float, default=900.0, help="これを過ぎたら止まる")
    args = parser.parse_args()
    serve(args.parent, args.max_seconds)


if __name__ == "__main__":
    main()
