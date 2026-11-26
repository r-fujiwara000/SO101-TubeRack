"""模倣学習の生記録（pick_tube.py --record）まわりを、実機なしで確かめる。

- episode_log：狙いと送った点の対応、表の書き方、meta の作り方
- trajectory.py の記録：偽のサーボの SDK で流し、sent.csv と joints.csv の行と時刻の順を見る。
記録しないときは何も書かない
- 補正の持ち越し：一続きで補正して割った列と、区切って状態を持ち越した列が、生値で一致する
- camera_record：画像の形式の判定（終わりの印も）、書き出し、中継と制御（HTTP）、カメラの名前の残し方
- 流す側と pick_tube の記録の締め方（止まった段階、教師の計画、置いた条件、記録の回の速さとゲイン）
- placement_check：置き直しのばらつきの計算
"""

from __future__ import annotations

import io
import json
import math
import sys
import threading
import types
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import episode_log as el  # noqa: E402

STANDBY = {1: 2397, 2: 2245, 3: 2265, 4: 3049, 5: 2105, 6: 2700}


# ---- episode_log
def test_target_of_send_matches_split_path():
    """狙い k は、分けた点の parts×k 番に入る（split_path）。その点は狙い k へ向かう点の最後。"""
    import pick_place_run as ppr

    targets = [{1: 0}, {1: 30}, {1: 60}, {1: 60}]
    sends = ppr.split_path(targets, 3)
    assert len(sends) == 3 * (len(targets) - 1) + 1
    for k in range(len(targets)):
        assert sends[3 * k] == targets[k]
        assert el.target_of_send(3 * k, 3) == k
    assert [el.target_of_send(j, 3) for j in range(len(sends))] == [0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert [el.target_of_send(j, 1) for j in range(4)] == [0, 1, 2, 3]


def test_target_rows_write_only_sent_targets():
    targets = [dict(STANDBY), {**STANDBY, 1: 2400}, {**STANDBY, 1: 2410}]
    sent = [{"target_index": 0, "send_start_ns": 100}, {"target_index": 1, "send_start_ns": 200},
            {"target_index": 1, "send_start_ns": 220}]  # 狙い 2 は送らなかった
    rows = el.target_rows(targets, el.decision_times(sent))
    assert [row["target_index"] for row in rows] == [0, 1]
    assert [row["decision_ns"] for row in rows] == [100, 200]
    assert list(rows[0]) == list(el.TARGET_FIELDS)
    assert rows[1]["q1"] == 2400


def test_joint_row_keeps_failures_blank():
    good = el.joint_row(0, 10, 12, dict(STANDBY))
    assert good["valid"] == 1 and good["error"] == "" and good["q6"] == 2700
    partial = el.joint_row(1, 20, 23, {**STANDBY, 3: None})
    assert partial["valid"] == 0 and partial["error"] == "missing:3" and partial["q3"] == ""
    failed = el.joint_row(2, 30, 31, None, error="timeout")
    assert failed["valid"] == 0 and failed["error"] == "timeout" and failed["q1"] == ""


def test_episode_files(tmp_path):
    folder = el.create_episode(tmp_path, "20261115_120000", {"method": "rule_based", "hole_id": 10})
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["recording_complete"] is False and meta["policy_outcome"] == "unknown"
    assert meta["clock"]["kind"] == "monotonic_ns" and meta["target_dt_ns"] == 60_000_000
    with pytest.raises(FileExistsError):  # 同じ名前を上書きしない
        el.create_episode(tmp_path, "20261115_120000", {})
    el.update_meta(folder, policy_outcome="stopped")
    assert json.loads((folder / "meta.json").read_text(encoding="utf-8"))["policy_outcome"] == "stopped"
    writer = el.RowWriter(folder / "joints.csv", el.JOINT_FIELDS, flush_every=1)
    writer.write(el.joint_row(0, 1, 2, dict(STANDBY)))
    assert len(el.read_rows(folder / "joints.csv")) == 1  # 閉じる前でも、流した行は読める
    writer.close()
    again = el.RowWriter(folder / "joints.csv", el.JOINT_FIELDS)  # 足すときは見出しを書かない
    again.write(el.joint_row(1, 3, 4, dict(STANDBY)))
    again.close()
    assert [row["read_index"] for row in el.read_rows(folder / "joints.csv")] == ["0", "1"]


# ---- trajectory.py の記録（偽のサーボの SDK）
class FakeBus:
    def __init__(self, fail_reads=()):
        self.position = dict(STANDBY)
        self.reads, self.fail_reads, self.sent = 0, set(fail_reads), []


def fake_sdk(bus: FakeBus) -> types.ModuleType:
    sdk = types.ModuleType("scservo_sdk")
    sdk.COMM_SUCCESS = 0

    class PortHandler:
        def __init__(self, name):
            pass

        def openPort(self):  # noqa: N802
            return True

        def setBaudRate(self, rate):  # noqa: N802
            return True

        def closePort(self):  # noqa: N802
            pass

    class PacketHandler:
        def __init__(self, protocol):
            pass

        def read1ByteTxRx(self, port, sid, addr):  # noqa: N802
            return {85: 254, 55: 1}.get(addr, 32), 0, 0

        def read2ByteTxRx(self, port, sid, addr):  # noqa: N802
            return 0, 0, 0

        def write1ByteTxRx(self, port, sid, addr, value):  # noqa: N802
            return 0, 0

        def write2ByteTxRx(self, port, sid, addr, value):  # noqa: N802
            return 0, 0

    class GroupSyncWrite:
        def __init__(self, port, packet, addr, length):
            self.params = {}

        def clearParam(self):  # noqa: N802
            self.params = {}

        def addParam(self, sid, data):  # noqa: N802
            self.params[sid] = data[0] | (data[1] << 8)
            return True

        def txPacket(self):  # noqa: N802
            bus.sent.append(dict(self.params))
            bus.position.update(self.params)
            return 0

    class GroupSyncRead:
        def __init__(self, port, packet, addr, length):
            pass

        def addParam(self, sid):  # noqa: N802
            return True

        def txRxPacket(self):  # noqa: N802
            bus.reads += 1
            return 1 if bus.reads in bus.fail_reads else 0

        def isAvailable(self, sid, addr, length):  # noqa: N802
            return True

        def getData(self, sid, addr, length):  # noqa: N802
            return bus.position[sid]

    for name, value in (("PortHandler", PortHandler), ("PacketHandler", PacketHandler),
                        ("GroupSyncWrite", GroupSyncWrite), ("GroupSyncRead", GroupSyncRead)):
        setattr(sdk, name, value)
    return sdk


def run_trajectory(monkeypatch, tmp_path, points, record=None, fail_reads=()):
    bus = FakeBus(fail_reads)
    monkeypatch.setitem(sys.modules, "scservo_sdk", fake_sdk(bus))
    for name in ("trajectory", "move_to", "pose_to"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import glob

    import trajectory

    monkeypatch.setattr(glob, "glob", lambda pattern: ["/dev/ttyACM0"])
    message = {"points": [{str(k): v for k, v in p.items()} for p in points], "sample": [len(points) - 1],
               "log": False, "log_phases": [0.5]}
    if record is not None:
        message["record"] = record
    path = tmp_path / "points.json"
    path.write_text(json.dumps(message))
    monkeypatch.setattr(sys, "argv", ["trajectory.py", str(path), "0.001", "0", "254"])
    monkeypatch.setattr(trajectory.time, "sleep", lambda seconds: None)
    out = io.StringIO()
    with redirect_stdout(out):
        trajectory.main()
    return json.loads(out.getvalue()), bus


def three_targets():
    import pick_place_run as ppr

    targets = [dict(STANDBY), {**STANDBY, 2: 2260, 3: 2250}, {**STANDBY, 2: 2275, 3: 2240}]
    return ppr.split_path(targets, 3)


def test_trajectory_records_sends_and_reads(monkeypatch, tmp_path):
    folder = el.create_episode(tmp_path, "e", {})
    points = three_targets()
    result, bus = run_trajectory(monkeypatch, tmp_path, points,
                                 record={"dir": str(folder), "parts": 3, "pre_reads": 2, "flush_every": 2})
    sent, joints = el.read_rows(folder / "sent.csv"), el.read_rows(folder / "joints.csv")
    assert list(sent[0]) == list(el.SENT_FIELDS) and list(joints[0]) == list(el.JOINT_FIELDS)
    assert [int(row["send_index"]) for row in sent] == list(range(len(points)))
    assert [int(row["target_index"]) for row in sent] == [0, 1, 1, 1, 2, 2, 2]
    assert all(int(row[f"q{sid}"]) == points[i][sid] for i, row in enumerate(sent) for sid in el.JOINT_IDS)
    starts = [int(row["send_start_ns"]) for row in sent]
    assert starts == sorted(starts) and all(int(r["send_end_ns"]) >= int(r["send_start_ns"]) for r in sent)
    # 読んだ回数：流す前 2 回、毎区間 1 回（記録のときは log を入れる）、最後の止まる点 1 回、終わったあと 
    # 1 回
    assert len(joints) == 2 + len(points) + 1 + 1
    assert int(joints[1]["read_end_ns"]) <= starts[0]  # 流す前の読み取りは、最初の指令より前に終わっている
    assert all(row["valid"] == "1" for row in joints)
    assert result["record"]["sent_rows"] == len(points) and result["record"]["first_send_ns"] == starts[0]
    assert bus.sent[0] == points[0]


def test_trajectory_record_keeps_failed_reads(monkeypatch, tmp_path):
    folder = el.create_episode(tmp_path, "e", {})
    run_trajectory(monkeypatch, tmp_path, three_targets(),
                   record={"dir": str(folder), "parts": 3, "pre_reads": 2}, fail_reads={3})
    failed = [row for row in el.read_rows(folder / "joints.csv") if row["valid"] != "1"]
    assert len(failed) == 1 and failed[0]["error"] == "missing:1,2,3,4,5,6" and failed[0]["q1"] == ""


def test_trajectory_without_record_writes_nothing(monkeypatch, tmp_path):
    result, bus = run_trajectory(monkeypatch, tmp_path, three_targets())
    assert "record" not in result and not list(tmp_path.glob("*.csv"))
    assert bus.reads == 2  # 止まる点 1 回と、終わったあと 1 回（今までと同じ）


def test_trajectory_columns_match_episode_log(monkeypatch):
    monkeypatch.setitem(sys.modules, "scservo_sdk", fake_sdk(FakeBus()))
    for name in ("trajectory", "move_to", "pose_to"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import trajectory

    assert trajectory.RECORD_SENT == el.SENT_FIELDS and trajectory.RECORD_JOINTS == el.JOINT_FIELDS


# ---- 補正の持ち越し（一続き＝区切り）
def wavy_targets(count: int = 40) -> list[dict[int, int]]:
    """折り返しと、止まっている所を含む狙いの列。"""
    targets = []
    for k in range(count):
        hold = 10 <= k < 14  # 止まっている区間
        step = 10 if hold else k
        wave = {sid: STANDBY[sid] + round(30 * np.sin(step / 4 + sid)) for sid in (1, 2, 3, 4, 5)}
        targets.append({**wave, 6: STANDBY[6]})
    return targets


@pytest.mark.parametrize("sizes", [[40], [1, 39], [4, 13, 1, 22], [10, 1, 1, 2, 26], [3] * 13 + [1]])
def test_correction_in_chunks_matches_one_pass(sizes):
    import pick_place_run as ppr

    targets = wavy_targets()
    whole, _ = ppr.correct_points(targets, directional=True)
    sends_whole = ppr.split_path(whole, 3)
    corrected, sends, state, previous, at = [], [], None, None, 0
    for size in sizes:
        chunk = targets[at:at + size]
        at += size
        points, state = ppr.correct_points(chunk, directional=True, state=state)
        corrected += points
        sends += ppr.split_from(previous, points, 3)
        previous = points[-1]
    assert corrected == whole
    assert sends == sends_whole


def test_correct_points_same_as_before_refactor():
    """切り出す前の dense_path の中身（2026-11-12 の版）を写したものと、同じ値になる。"""
    import pick_place_run as ppr

    def before(wanted, directional):
        points, direction, friction, previous = [], {}, {}, wanted[0]
        for point in wanted:
            corrected = dict(point)
            for sid in ppr.MEASURED_JOINTS:
                torque = ppr.gravity_torque(point, sid)
                scale = ppr.COMP_SCALE.get(sid, 1.0)
                corrected[sid] += round(-ppr.GRAVITY_GAIN * torque * scale)
                if directional:
                    if point[sid] != previous[sid]:
                        direction[sid] = 1 if point[sid] > previous[sid] else -1
                    band = ppr.FRICTION_BASE + ppr.FRICTION_GAIN * abs(torque)
                    goal = direction.get(sid, 0) * band / 2 * scale
                    now = friction.get(sid, 0.0)
                    now += max(-ppr.FRICTION_RAMP, min(ppr.FRICTION_RAMP, goal - now))
                    friction[sid] = now
                    corrected[sid] += round(now)
            points.append(corrected)
            previous = point
        return points

    targets = wavy_targets()
    for directional in (True, False):
        assert ppr.correct_points(targets, directional)[0] == before(targets, directional)


# ---- camera_record
def test_to_jpeg_keeps_camera_bytes_and_reencodes_images():
    import camera_record as cr
    import cv2

    # カメラの MJPG は、終わりの印（FF D9）のあとに余りが付く（11-15 の 901 枚で 0〜31 バイト）
    body = b"\xff\xd8\xff\xe0" + b"\x00" * 20 + b"\xff\xd9" + b"\x00" * 15
    raw = np.frombuffer(body, np.uint8).reshape(1, -1)
    assert cr.to_jpeg(cv2, True, raw) == (raw.tobytes(), "camera_mjpeg", "")
    image = np.zeros((8, 8, 3), np.uint8)
    data, fmt, error = cr.to_jpeg(cv2, True, image)
    assert data[:2] == b"\xff\xd8" and fmt == "reencoded_jpeg_q95" and error == ""
    assert cr.to_jpeg(cv2, False, None) == (None, "unknown", "read_failed")
    # 生のバイト列が JPEG でない（開いた直後など）ときは、作り直さずに無効にする
    # （大きな 1 行を作り直そうとすると落ちる。2026-11-15 に Pi で起きた）
    broken = np.zeros((1, 200_000), np.uint8)
    assert cr.to_jpeg(cv2, True, broken) == (None, "camera_mjpeg", "jpeg_no_soi")
    # 終わりの印がない＝途中で切れた（11-15 の 1419 番。Pillow で読み切れなかった）
    cut = np.frombuffer(b"\xff\xd8\xff\xe0" + b"\x01" * 40, np.uint8).reshape(1, -1)
    assert cr.to_jpeg(cv2, True, cut) == (None, "camera_mjpeg", "jpeg_no_eoi")


def test_invalid_frame_is_kept_with_its_reason_and_not_relayed(tmp_path):
    import camera_record as cr

    frames = cr.Frames()
    folder = el.create_episode(tmp_path, "e", {})
    frames.session = cr.Session(folder, "top")
    writer = threading.Thread(target=cr.writer_loop, args=(frames,), daemon=True)
    writer.start()
    frames.publish(0, 10, b"\xff\xd8a\xff\xd9")
    frames.publish(1, 43, None, "jpeg_no_eoi")
    assert frames.latest == b"\xff\xd8a\xff\xd9"  # 壊れた 1 枚は中継に出さない
    done, box = threading.Event(), {}
    frames.queue.put(("close", frames.session, box, done))
    assert done.wait(5)
    frames.queue.put(None)
    rows = el.read_rows(folder / "frames.csv")
    assert [(row["valid"], row["error"]) for row in rows] == [("1", ""), ("0", "jpeg_no_eoi")]


def test_camera_info_keeps_a_stable_id_apart_from_the_device_number(monkeypatch):
    import camera_record as cr

    class FakeCamera:
        def get(self, prop):
            return {"w": 1280, "h": 720, "f": int.from_bytes(b"MJPG", "little"), "fps": 30.0}[prop]

    fake_cv2 = SimpleNamespace(CAP_PROP_FRAME_WIDTH="w", CAP_PROP_FRAME_HEIGHT="h", CAP_PROP_FOURCC="f",
                               CAP_PROP_FPS="fps")
    shown = SimpleNamespace(stdout="gain: 183\nfocus_absolute: 30 (int)\n", stderr="")
    monkeypatch.setattr(cr.subprocess, "run", lambda *a, **k: shown)
    stable = "/dev/v4l/by-id/usb-X-video-index0"
    info = cr.camera_info("/dev/video0", FakeCamera(), fake_cv2, "camera_mjpeg", stable)
    # 番号（/dev/videoN）は起動で変わるので、同じカメラかは device_id で見る
    # （学習側の照合は device_path を比べない）
    assert info["device_id"] == stable and info["device_path"] == "/dev/video0"
    assert "device" not in info and info["fourcc"] == "MJPG"
    assert info["controls"]["gain"] == 183 and info["controls"]["exposure_time_absolute"] is None


def test_camera_lock_device_id_is_the_by_id_name(monkeypatch):
    import camera_lock

    monkeypatch.setattr(camera_lock.glob, "glob", lambda pattern: ["/dev/v4l/by-id/usb-X-video-index0"])
    monkeypatch.setattr(camera_lock.os.path, "realpath", lambda path: "/dev/video8")
    assert camera_lock.device_id() == "/dev/v4l/by-id/usb-X-video-index0"
    assert camera_lock.device() == "/dev/video8"
    monkeypatch.setattr(camera_lock.glob, "glob", lambda pattern: [])
    assert camera_lock.device_id() is None and camera_lock.device() == "/dev/video0"


def test_session_writes_frames_and_marks_failures(tmp_path):
    import camera_record as cr

    folder = el.create_episode(tmp_path, "e", {})
    session = cr.Session(folder, "top")
    session.write(0, 100, 105, b"\xff\xd8jpeg")
    session.write(1, 133, 0, None)  # 読めなかった
    session.dropped.append((2, 166, 170))  # 書き出しが追いつかなかった
    result = session.close()
    rows = el.read_rows(folder / "frames.csv")
    assert list(rows[0]) == list(el.FRAME_FIELDS)
    assert [(r["frame_index"], r["valid"], r["error"]) for r in rows] == [
        ("0", "1", ""), ("1", "0", "read_failed"), ("2", "0", "dropped_queue_full")]
    assert (folder / rows[0]["path"]).read_bytes() == b"\xff\xd8jpeg"
    assert result["written"] == 1 and result["invalid"] == 2 and result["dropped"] == 1


def test_relay_and_control_over_http(tmp_path):
    from http.server import ThreadingHTTPServer

    import camera_record as cr

    frames = cr.Frames()
    folder = el.create_episode(tmp_path, "e", {})

    def start_session(where: Path, camera_id: str) -> dict:
        frames.session = cr.Session(where, camera_id)
        return {"camera_id": camera_id}

    server = ThreadingHTTPServer(("127.0.0.1", 0), cr.make_handler(frames, start_session))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    writer = threading.Thread(target=cr.writer_loop, args=(frames,), daemon=True)
    writer.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path: str):
        with urllib.request.urlopen(base + path, timeout=5) as response:
            return response.read()

    try:
        with pytest.raises(urllib.error.HTTPError):  # まだ画像がない
            get("/snapshot")
        frames.publish(0, 10, b"\xff\xd8a")
        # camera_lock.snapshot が受け取るのと同じ形（JPEG のバイト列）
        assert get("/snapshot") == b"\xff\xd8a"
        assert json.loads(get(f"/start?dir={folder}&camera_id=top")) == {"camera_id": "top"}
        frames.publish(1, 20, b"\xff\xd8b")
        stopped = json.loads(get("/stop"))
        assert stopped["written"] == 1
        assert json.loads(get("/status"))["recording"] is False
        assert [row["frame_index"] for row in el.read_rows(folder / "frames.csv")] == ["1"]
    finally:
        frames.queue.put(None)
        server.shutdown()


# ---- 流す側と pick_tube の締め方
def test_record_result_writes_targets_from_sent(tmp_path):
    import pick_place_run as ppr

    folder = el.create_episode(tmp_path, "e", {})
    planned = [dict(STANDBY), {**STANDBY, 2: 2260}, {**STANDBY, 2: 2275}]
    writer = el.RowWriter(folder / "sent.csv", el.SENT_FIELDS)
    # 狙い 0 と、狙い 1 へ向かう 3 点（狙い 2 は送れなかった）
    for index, start in enumerate([100, 120, 140, 160]):
        writer.write({"send_index": index, "target_index": el.target_of_send(index, 3),
                      "send_start_ns": start, "send_end_ns": start + 1,
                      **{f"q{sid}": STANDBY[sid] for sid in el.JOINT_IDS}})
    writer.close()
    result = SimpleNamespace(stdout=json.dumps({"points": 7, "elapsed": 0.1, "late_steps": 0}), stderr="",
                             returncode=0)
    ppr.record_result(folder, planned, result)
    rows = el.read_rows(folder / "targets.csv")
    got = [(r["target_index"], r["decision_ns"], r["in_scope"]) for r in rows]
    assert got == [("0", "100", "1"), ("1", "120", "1")]
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["stream_result"]["targets_sent"] == 2 and meta["stream_result"]["late_steps"] == 0


def test_command_adds_record_dir_only_for_the_seat_run(monkeypatch, tmp_path):
    import pick_tube

    chosen = {"forward": 120.0, "left": 30.0, "roll": -40, "tilt": 0.0, "height": 13.0}
    monkeypatch.setattr(pick_tube, "RECORD", {"folder": tmp_path})
    seat = pick_tube.command(chosen, run=True, until="開く")
    assert seat[seat.index("--record-dir") + 1] == str(tmp_path) and seat[-1] == "--run"
    # 記録の回は、速すぎても 1 刻みの上限を下げない（回ごとに速さが変わると混ぜられない。通らなければ止まる）
    assert "--auto-pace" not in seat
    assert "--record-dir" not in pick_tube.command(chosen, run=True, until="持ち上げる")
    assert "--auto-pace" in pick_tube.command(chosen, run=True, until="持ち上げる")
    assert "--record-dir" not in pick_tube.command(chosen, run=False, until="開く")
    monkeypatch.setattr(pick_tube, "RECORD", {})
    plain = pick_tube.command(chosen, run=True, until="開く")
    assert "--record-dir" not in plain and "--auto-pace" in plain


def test_finish_recording_marks_a_stop_before_the_policy_run(monkeypatch, tmp_path):
    import pick_tube

    folder = el.create_episode(tmp_path, "e", {})
    # カメラ係を起動する前に止まった
    monkeypatch.setattr(pick_tube, "RECORD", {"folder": folder, "frames": False})
    pick_tube.finish_recording()
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["policy_outcome"] == "stopped" and meta["retreat_outcome"] == "not_attempted"
    assert meta["recording_complete"] is False and meta["end_ns"] > 0 and meta["stop_stage"] == "setup"
    pick_tube.finish_recording()  # 2 回目は何もしない


def test_stop_reason_is_kept(monkeypatch, tmp_path):
    import pick_tube

    folder = el.create_episode(tmp_path, "e", {})
    monkeypatch.setattr(pick_tube, "RECORD", {"folder": folder, "frames": False})

    def stopped() -> None:
        raise SystemExit("机の目印 5 番が見えません")

    monkeypatch.setattr(pick_tube, "main", stopped)
    with pytest.raises(SystemExit):
        pick_tube.run_main()
    pick_tube.finish_recording()
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["reason"] == "机の目印 5 番が見えません" and meta["policy_outcome"] == "stopped"


@pytest.mark.parametrize(("meta", "stage", "want"), [
    ({}, "setup", {"stop_stage": "setup", "policy_outcome": "stopped", "retreat_outcome": "not_attempted"}),
    ({}, "policy", {"stop_stage": "plan"}),  # 記録の区間に入る前（経路の検査など）で止まった
    ({"stream_result": {"targets_sent": 40}, "targets_planned": 292}, "policy",
     {"stop_stage": "policy", "policy_outcome": "stopped"}),
    ({"stream_result": {"targets_sent": 292}, "targets_planned": 292, "retreat_outcome": "failed"}, "policy",
     {"stop_stage": "retreat"}),
    ({"stream_result": {"targets_sent": 292}, "targets_planned": 292, "retreat_outcome": "success"}, "policy",
     {"stop_stage": None}),
    ({"stream_result": {"targets_sent": 292}, "targets_planned": 292}, "policy",
     {"stop_stage": "retreat", "retreat_outcome": "not_attempted"}),
])
def test_stop_stage_comes_from_what_was_sent(meta, stage, want):
    import pick_tube

    got = pick_tube.stop_fields({"policy_outcome": "unknown", "retreat_outcome": "unknown", "reason": "",
                                 **meta}, stage)
    assert {key: got.get(key) for key in want} == want
    assert got["stop_stage"] in (None, *el.STOP_STAGES)


def test_episode_starts_without_a_stop_stage(tmp_path):
    folder = el.create_episode(tmp_path, "e", {})
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["stop_stage"] is None and "plan" in el.STOP_STAGES and "demo" in el.PURPOSES


def test_recording_runs_do_not_rematch_the_gain():
    import camera_lock
    import pick_tube

    near = camera_lock.REFERENCE_V + 2
    far = camera_lock.REFERENCE_V + camera_lock.REFERENCE_TOLERANCE + 5
    assert pick_tube.brightness_action(near, False, True) == "ok"
    assert pick_tube.brightness_action(far, False, True) == "stop_record"  # 記録の回は合わせ直さずに止める
    assert pick_tube.brightness_action(far, False, False) == "match"
    assert pick_tube.brightness_action(far, True, False) == "stop"


def test_teacher_plan_and_placement_are_plain_json():
    import pick_tube

    chosen = {"tube_forward": np.float64(173.3), "tube_left": 87.8, "tube_yaw_deg": 7.87,
              "tube_sides": "both",
              "forward": 170.0, "left": 80.0, "roll": -109.5, "tilt": 10.0, "height": 13.0, "shift": 20.0,
              "side": -1, "jaw_off_deg": 0.4, "trouble": 0, "distance": 190.0}
    plan = pick_tube.teacher_record(chosen, {"upright": "x.jpg"}, 1)
    assert plan["tube"]["forward"] == 173.3 and type(plan["tube"]["forward"]) is float
    assert plan["grasp"]["roll"] == -109.5 and plan["looks"] == {"upright": "x.jpg"}
    json.dumps(plan)
    placed = pick_tube.placement_record("c1", [170.0, 90.0, 359.0], chosen)
    assert placed["difference"]["forward"] == pytest.approx(3.3)
    assert placed["difference"]["yaw_deg"] == pytest.approx(8.87)  # 359° と 7.87° は 8.87° 違い
    assert pick_tube.placement_record("c1", None, chosen)["difference"] is None


def test_record_plan_keeps_the_path_settings(monkeypatch, tmp_path):
    import pick_place_run as ppr

    folder = el.create_episode(tmp_path, "e", {})
    planned = [dict(STANDBY), {**STANDBY, 2: 2260}]
    monkeypatch.setattr(ppr, "dense_labels", lambda: ["待機", "つかむ場所の上"])
    args = SimpleNamespace(compensate=True, directional=True, learn=None, split=3, stream="free",
                           keep_gains=False, auto_pace=False)
    ppr.record_plan(folder, planned, args, 0, 254)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    path = meta["path_config"]
    assert path["pace"] == ppr.MAX_STEP[1] and path["auto_pace"] is False
    assert path["speed_factor"] == ppr.SPEED_FACTOR and path["smooth_speed"] == ppr.SMOOTH_SPEED
    assert isinstance(path["flyby"], list) and path["dt_s"] == ppr.DT
    assert meta["correction_initial_state"]["kind"] == "fresh" and "policy_start" not in meta


def test_record_plan_marks_a_carried_initial_state(monkeypatch, tmp_path):
    import pick_place_run as ppr

    folder = el.create_episode(tmp_path, "e", {})
    state = {"previous": dict(STANDBY), "direction": {1: -1, 2: 1, 3: -1, 4: -1, 5: 1},
             "friction": {1: -9.0, 2: 7.5, 3: -6.0, 4: -3.0, 5: 2.0}}
    monkeypatch.setattr(ppr, "START_STATE", state)
    monkeypatch.setattr(ppr, "START_POSE", dict(STANDBY))
    monkeypatch.setattr(ppr, "START_INFO", {"id": "fixed-standby-v1"})
    monkeypatch.setattr(ppr, "dense_labels", lambda: ["開始", "皿の側へ"])
    args = SimpleNamespace(compensate=True, directional=True, learn=None, split=3, stream="free",
                           keep_gains=False, auto_pace=False)
    ppr.record_plan(folder, [dict(STANDBY), {**STANDBY, 1: 2380}], args, 0, 254)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    initial = meta["correction_initial_state"]
    assert initial["kind"] == "carried" and initial["direction"][:2] == [-1, 1]
    assert initial["friction"][0] == -9.0
    assert initial["direction"][5] is None and initial["friction"][5] is None  # グリッパは補正しない
    assert meta["policy_start"] == {"id": "fixed-standby-v1"}


def test_correction_state_file_round_trip(tmp_path):
    import pick_place_run as ppr

    state = {"previous": dict(STANDBY), "direction": {1: -1, 2: 1}, "friction": {1: -12.5, 2: 8.0}}
    ppr.save_state(tmp_path / "s.json", state, holds=4)
    assert ppr.load_state(tmp_path / "s.json") == state
    assert json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))["holds"] == 4


def test_chunks_from_a_settled_prep_state_match_one_pass():
    """準備の終わりの状態から始めても、区切って状態を持ち越した補正は、一続きの補正と生値で一致する。"""
    import pick_place_run as ppr

    start = {1: 2429, 2: 2196, 3: 2336, 4: 3056, 5: 853, 6: 2700}
    prep = ppr.prep_targets({1: 2352, 2: 2216, 3: 2326, 4: 3056, 5: 3126, 6: 2696}, start,
                            {1: 30, 2: -30, 3: 30, 4: 30, 5: -30})
    _, state = ppr.settle(prep, True)
    targets = [start, *({**t, 6: start[6]} for t in wavy_targets())]
    one, _ = ppr.correct_points(targets, True, state)
    pieces, carried = [], state
    for at in range(0, len(targets), 17):
        part, carried = ppr.correct_points(targets[at:at + 17], True, carried)
        pieces += part
    assert pieces == one


def test_command_passes_the_fixed_start(monkeypatch, tmp_path):
    import pick_tube

    chosen = {"forward": 120.0, "left": 30.0, "roll": -40, "tilt": 0.0, "height": 13.0}
    monkeypatch.setattr(pick_tube, "RECORD", {})
    pose, state = tmp_path / "p.json", tmp_path / "s.json"
    run = pick_tube.command(chosen, run=True, until="開く", policy_start={"pose": pose, "state": state})
    assert run[run.index("--start-pose") + 1] == str(pose)
    assert run[run.index("--start-state") + 1] == str(state)
    assert "--pose-now" not in run
    # 確認のみ：今の姿勢を読まず（Pi に触れず）、開始の姿勢にいるとして本体の道を見る
    dry = pick_tube.command(chosen, run=False, until="開く",
                            policy_start={"pose": pose, "now": dict(STANDBY)})
    assert json.loads(dry[dry.index("--pose-now") + 1]) == {str(k): v for k, v in STANDBY.items()}
    assert "--run" not in dry and "--start-pose" not in pick_tube.command(chosen, run=True, until="開く")


def test_start_problems_stop_a_run_that_is_not_at_the_start_or_whose_tube_moved():
    import pick_tube

    start, tolerance = dict(STANDBY), {sid: 12 for sid in STANDBY}
    planned = {"tube_forward": 173.3, "tube_left": 87.8, "tube_yaw_deg": 7.9}
    good = [{**start, 1: start[1] + 2}, {**start, 1: start[1] + 3}, dict(start)]
    tube = {"forward": 174.0, "left": 88.5, "yaw": math.radians(8.5)}
    problems, record = pick_tube.start_problems(good, start, tolerance, tube, planned)
    assert problems == [] and record["tube_difference"]["moved_mm"] == pytest.approx(0.99, abs=0.01)
    json.dumps(record)
    def reasons(reads, seen) -> str:
        return "；".join(pick_tube.start_problems(reads, start, tolerance, seen, planned)[0])

    assert "外れている" in reasons([{**start, 1: start[1] + 20}] * 3, tube)
    assert "落ち着いていない" in reasons([dict(start), {**start, 2: start[2] + 8}, dict(start)], tube)
    assert "動いている" in reasons(good, {"forward": 180.0, "left": 87.8, "yaw": math.radians(7.9)})
    assert "見つからない" in reasons(good, None)


# ---- placement_check
def test_placement_rows_and_spread():
    import placement_check as pc

    row = pc.row_for([{"forward": 173.31, "left": 87.84, "yaw": math.radians(7.9)}], "A", 1, "replaced",
                     "x.jpg", "21:00:00")
    assert row["tubes"] == 1 and row["yaw_deg"] == pytest.approx(7.9)
    # 見えない・2 本以上のときは、値を残さない
    assert pc.row_for([], "A", 2, "replaced", "y.jpg", "t")["forward"] == ""
    rows = [pc.row_for([{"forward": f, "left": 88.0, "yaw": math.radians(y)}], "A", i, "replaced", "", "")
            for i, (f, y) in enumerate([(173.0, 179.0), (174.0, -179.0), (175.0, 178.0)])]
    result = pc.spread(rows, "replaced")
    assert result["n"] == 3 and result["forward_range"] == pytest.approx(2.0)
    assert result["yaw_range"] == pytest.approx(3.0)  # ±180° をまたいでも、近い向きとして見る
    assert pc.spread(rows, "still") is None
