"""真上のカメラが今映しているものを、ブラウザで見る。Pi の上で動かす。

配置を決めるとき（カメラの位置、拾う場所と穴が画面に入るか、照明の照り返し）に使う。測定には使わない。

部屋が映るので、Pi の中（127.0.0.1）でだけ待ち受ける。見る側は、ssh でポートをつなぐ。

    ssh -tt -L 8080:127.0.0.1:8080 pi '~/so101-venv/bin/python so101-metrology/scripts/camera_view.py'
    ブラウザで http://localhost:8080 を開く（/snapshot は、今の 1 枚）

ssh を切ると、こちらも止まる（-tt を付けているため）。動いている間は、ほかのスクリプトからカメラを開けない。
カメラの焦点、露出、白の合わせ方には触らない（--save-to のときだけ、撮る前に固定を入れる）。
画像の大きさと形式（MJPG）だけ変える。

    python camera_view.py                    1280 × 720、中心に十字なし
    python camera_view.py --cross            画像の中心に十字を重ねる（カメラの真下の点の目安）
    python camera_view.py --size 1920 1080
    python camera_view.py --save-to フォルダ    画面に「撮る」ボタンを出す（スペースキーでも撮れる）

--save-to は、カメラの確かめ（scripts/camera_calib.py lens）の写真を、格子を持つ人が自分で撮るため。
押した瞬間の 1 枚を、格子の交点が全部写っていれば PNG で残し、写っていなければ残さない。
どちらになったかを、画面の文字と枠の色と音（残したら高い音 1 回、残さなかったら低い音 2 回）で返す。
2026-10-19：決まった間隔で自動に撮ると、持つ人には撮られた瞬間が分からず、20 枚とも格子がはみ出していた。
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import camera_lock  # 同じフォルダにある。カメラのデバイスを探すのに使う
import cv2

HOST, PORT = "127.0.0.1", 8080
FPS = 30
QUALITY = 80
MJPG = int.from_bytes(b"MJPG", "little")
PAGE = (
    b'<!doctype html><html><head><meta charset="utf-8"><title>camera</title>'
    b"<style>body{margin:0;background:#111}img{display:block;max-width:100vw;max-height:100vh;margin:auto}"
    b'</style></head><body><img src="/stream"></body></html>'
)
TAKE_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>camera</title><style>
body{margin:0;background:#111;color:#eee;font:18px sans-serif}
#bar{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center;justify-content:center;padding:10px}
button{font-size:20px;padding:8px 28px;cursor:pointer}
img{display:block;max-width:calc(100vw - 16px);max-height:calc(100vh - 80px);margin:auto;
border:6px solid #111}
img.ok{border-color:#3c3}img.bad{border-color:#e83}
</style></head><body>
<div id="bar"><button id="take">撮る（スペースキー）</button>
<span id="note">格子の全体が画面に入ったら押す</span></div>
<img id="view" src="/stream">
<script>
const note = document.getElementById("note"), view = document.getElementById("view");
let busy = false, sound = null;
function beep(freq, times) {
  sound = sound || new AudioContext();
  for (let k = 0; k < times; k++) {
    const tone = sound.createOscillator(), level = sound.createGain(), at = sound.currentTime + k * 0.22;
    tone.frequency.value = freq; level.gain.setValueAtTime(0.2, at); level.gain.setValueAtTime(0, at + 0.15);
    tone.connect(level).connect(sound.destination); tone.start(at); tone.stop(at + 0.16);
  }
}
async function take() {
  if (busy) return;
  busy = true; note.textContent = "確かめています…";
  try {
    const result = await (await fetch("/take", {method: "POST"})).json();
    note.textContent = result.message; view.className = result.kept ? "ok" : "bad";
    beep(result.kept ? 880 : 220, result.kept ? 1 : 2);
  } catch (error) { note.textContent = "撮れませんでした：" + error; }
  busy = false; setTimeout(() => { view.className = ""; }, 900);
}
document.getElementById("take").onclick = take;
document.addEventListener("keydown", (event) => {
  if (event.code === "Space") { event.preventDefault(); take(); }
});
</script></body></html>""".encode()


class Latest:
    """いちばん新しい 1 枚（JPEG と、元の画像）を持つ。見る側は、次の 1 枚が来るまで待つ。"""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.jpeg = b""
        self.frame = None
        self.count = 0

    def put(self, jpeg: bytes, frame=None) -> None:
        with self.condition:
            self.jpeg, self.frame, self.count = jpeg, frame, self.count + 1
            self.condition.notify_all()

    def after(self, seen: int) -> tuple[bytes, int]:
        with self.condition:
            if not self.condition.wait_for(lambda: self.count > seen, timeout=5.0):
                raise TimeoutError("カメラから新しい画像が来ません")
            return self.jpeg, self.count

    def newest(self):
        """元の画像（JPEG にする前、十字を重ねる前）の写し。"""
        with self.condition:
            if not self.condition.wait_for(lambda: self.frame is not None, timeout=5.0):
                raise TimeoutError("カメラから新しい画像が来ません")
            return self.frame.copy()


class Saver:
    """押された瞬間の 1 枚を、格子の交点が全部写っていれば、フォルダに PNG で残す。"""

    def __init__(self, folder: Path, locked=None, relock=None) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.count = len(list(folder.glob("board_*.png")))  # 続きから撮るときは、番号を続ける
        self.lock = threading.Lock()
        self.locked = locked if locked is not None else (lambda: not camera_lock.not_locked())
        self.relock = relock if relock is not None else camera_lock.apply

    def take(self, frame) -> dict:
        import camera_calib  # 同じフォルダにある。格子の交点を探すのに使う

        with self.lock:
            if not self.locked():
                self.relock()  # 焦点などが外れた写真は、レンズの確かめに使えない
                return {"kept": False, "count": self.count,
                        "message": "カメラの固定が外れていたので入れ直しました。もう一度押してください"}
            if camera_calib.find_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)) is None:
                return {"kept": False, "count": self.count,
                        "message": f"残しませんでした：格子が全部は写っていません（{self.count} 枚まで）"}
            self.count += 1
            cv2.imwrite(str(self.folder / f"board_{self.count:02d}.png"), frame)
            return {"kept": True, "count": self.count, "message": f"{self.count} 枚目を残しました"}


def handler(latest: Latest, saver: Saver | None = None) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/take" or saver is None:
                self.send_error(404)
                return
            result = saver.take(latest.newest())
            self.reply("application/json", json.dumps(result, ensure_ascii=False).encode())

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                self.reply("text/html", PAGE if saver is None else TAKE_PAGE)
            elif self.path == "/snapshot":
                self.reply("image/jpeg", latest.after(0)[0])
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seen = 0
                try:
                    while True:
                        jpeg, seen = latest.after(seen)
                        head = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                        self.wfile.write(head.encode() + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass  # 見る側が閉じた
            else:
                self.send_error(404)

        def reply(self, kind: str, body: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 720), metavar=("幅", "高さ"))
    parser.add_argument("--cross", action="store_true", help="画像の中心に十字を重ねる")
    parser.add_argument("--save-to", type=Path,
                        help="画面に「撮る」ボタンを出し、格子が全部写った 1 枚をここに残す")
    args = parser.parse_args()

    where = camera_lock.device()
    camera = cv2.VideoCapture(where, cv2.CAP_V4L2)
    if not camera.isOpened():
        raise SystemExit(f"{where} を開けません。ほかのスクリプトが使っていないかを確かめてください。")
    camera.set(cv2.CAP_PROP_FOURCC, MJPG)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.size[0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.size[1])
    camera.set(cv2.CAP_PROP_FPS, FPS)

    latest = Latest()
    saver = Saver(args.save_to) if args.save_to else None
    server = ThreadingHTTPServer((HOST, PORT), handler(latest, saver))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()

    reported = False
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("カメラから読めません")
            if not reported:
                if saver is not None:  # 固定は、カメラが画像を流している間に入れないと効かない
                    camera_lock.apply()
                    time.sleep(1.0)
                saving = f"、撮った写真は {args.save_to}（いま {saver.count} 枚）" if saver else ""
                print(f"http://{HOST}:{PORT}  画像 {frame.shape[1]} × {frame.shape[0]}{saving}", flush=True)
                reported = True
            raw = frame.copy() if saver is not None else None
            if args.cross:
                centre = (frame.shape[1] // 2, frame.shape[0] // 2)
                cv2.drawMarker(frame, centre, (0, 0, 255), cv2.MARKER_CROSS, 60, 1)
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
            if ok:
                latest.put(encoded.tobytes(), raw)
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        server.shutdown()


if __name__ == "__main__":
    main()
