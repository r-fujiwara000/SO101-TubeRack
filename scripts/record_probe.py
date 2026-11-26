"""腕を動かさずに、記録の仕組み（カメラ係・関節の読み取り・時計・保存）を短く確かめる。Pi の上で動かす。

サーボには何も書かない（目標・ゲイン・トルク・加速度に触らない）。ポートを開き、位置を同期読み出しで読むだけ。
カメラ係（scripts/camera_record.py）を起動して数秒残し、関節は 0.02 秒ごとに読んで、同じ単調時計で残す。
残す先は ~/so101-il-data/probe/probe_日時/（リポジトリの外。部屋が写るので外へ出さない）。最後に、
画像の数・間隔・
抜け、読み取りの間隔と所要時間、保存の大きさ、Pi の温度を出す。

    python scripts/record_probe.py --seconds 10
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
import urllib.parse
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_record as cr  # noqa: E402
import episode_log as el  # noqa: E402

PROBE_ROOT = Path.home() / "so101-il-data" / "probe"


def read_loop(folder: Path, seconds: float, dt: float = 0.02) -> None:
    """位置を読むだけの繰り返し（書き込みはしない）。joints.csv に残す。"""
    import scservo_sdk as scs
    import trajectory as tj

    port = scs.PortHandler(sorted(glob.glob("/dev/ttyACM*"))[0])
    port.openPort()
    port.setBaudRate(tj.BAUDRATE)
    reader = scs.GroupSyncRead(port, scs.PacketHandler(0), tj.PRESENT, 2)
    for sid in el.JOINT_IDS:
        reader.addParam(sid)
    recorder = tj.Recorder({"dir": str(folder), "parts": 1, "flush_every": 25})
    try:
        began, step = time.monotonic(), 0
        while time.monotonic() - began < seconds:
            tj.read_positions(reader, list(el.JOINT_IDS), recorder)
            step += 1
            wait = began + step * dt - time.monotonic()
            if wait > 0:
                time.sleep(wait)
    finally:
        recorder.close()
        port.closePort()


def spread(values_ns: list[int]) -> dict:
    """ns の並み → ms の数・平均・95 %・最大。"""
    if not values_ns:
        return {"n": 0}
    ordered = sorted(values_ns)
    return {"n": len(ordered), "mean_ms": round(sum(ordered) / len(ordered) / 1e6, 3),
            "p95_ms": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] / 1e6, 3),
            "max_ms": round(ordered[-1] / 1e6, 3)}


def summarize(folder: Path) -> dict:
    """残したものの数と間隔（推測を入れず、数えたものだけ）。"""
    frames, joints = el.read_rows(folder / "frames.csv"), el.read_rows(folder / "joints.csv")
    valid = [row for row in frames if row["valid"] == "1"]
    delays = [int(row["available_ns"]) - int(row["sample_ns"]) for row in valid]
    samples = [int(row["sample_ns"]) for row in valid]
    indexes = sorted(int(row["frame_index"]) for row in frames)
    reads = [int(row["read_start_ns"]) for row in joints]
    images = list((folder / "images").rglob("*.jpg"))
    shape = None
    if images:
        import cv2

        decoded = cv2.imread(str(images[0]))  # OpenCV で開くと BGR の順
        shape = list(decoded.shape) if decoded is not None else None
    try:
        temp_c = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except OSError:
        temp_c = None
    return {
        "frames": {"rows": len(frames), "valid": len(valid),
                   "invalid_reasons": sorted({row["error"] for row in frames if row["valid"] != "1"}),
                   "index_gaps": (indexes[-1] - indexes[0] + 1 - len(set(indexes))) if indexes else None,
                   "interval": spread([b - a for a, b in zip(samples, samples[1:], strict=False)]),
                   "available_minus_sample": spread(delays),
                   "decoded_shape_bgr": shape},
        "joints": {"rows": len(joints), "valid": sum(row["valid"] == "1" for row in joints),
                   "errors": sorted({row["error"] for row in joints if row["valid"] != "1"}),
                   "interval": spread([b - a for a, b in zip(reads, reads[1:], strict=False)]),
                   "duration": spread([int(r["read_end_ns"]) - int(r["read_start_ns"]) for r in joints])},
        "images_mb": round(sum(path.stat().st_size for path in images) / 1e6, 2),
        "cpu_temp_c": temp_c}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=10.0, help="残す長さ[秒]")
    args = parser.parse_args()
    folder = el.create_episode(PROBE_ROOT, f"probe_{datetime.now():%Y%m%d_%H%M%S}",
                               {"method": "probe", "split": "none", "condition_id": "probe",
                                "purpose": "記録の仕組みの確認（腕は動かさない。位置を読むだけ）"})
    server = cr.start_server(max_seconds=args.seconds + 120)
    stopped, start_ns = {}, None
    try:
        cr.request(f"/start?dir={urllib.parse.quote(str(folder))}&camera_id=top")
        start_ns = time.monotonic_ns()
        read_loop(folder, args.seconds)
        stopped = cr.request("/stop", timeout=40)
    finally:
        log = cr.stop_server(server)
        el.update_meta(folder, start_ns=start_ns, end_ns=time.monotonic_ns(), camera_stop=stopped,
                       recording_complete=bool(stopped), reason="" if stopped else "途中で止まった")
    print(json.dumps({"folder": str(folder), **summarize(folder), "camera_log": log.strip()[-300:]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
