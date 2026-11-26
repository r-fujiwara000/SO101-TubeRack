"""細かく刻んだ経路を、止まらずに流す。Pi の上で動かす。

経由点ごとに指令すると、そのたびに停止する。
ここでは PC 側で刻んだ姿勢の列を受け取り、一定間隔で目標位置を書き換え続ける。

速度の上限を全関節で固定すると（2026-10-06 まで）、サーボは区間の前半で次の点に着いて止まり、次の点を待つ。
経路が要る速さは 100〜200 カウント/秒、上限は 400 だったので、1 秒に 17 回、進んでは止まっていた。
そこで、点ごとに、その区間で要る速さを位置と一緒に送った（PC 側で計算した "speeds"、2026-10-07 まで）。
今は LeRobot と同じく、速さの上限なし（0）・加速度 254 で目標位置だけを流す。
動きの形は PC 側の点の列で決まる。
加速度の上限（85 番、工場出荷 50）が指定の加速度より低い関節は、流す間だけ上げて、終わったら戻す。
"gains" があれば、その P も流す間だけ書き、SETTLE_S 秒待ってから流し始め、終わったら戻す。
どちらも書き込みロックが 1 のときだけ書く（電源を切れば元に戻る）。
6 個への指令は 1 回の同期書き込みにまとめる。返事を返さないので、流しながら同期読み出しで位置を読める。

安全の判断は PC 側（scripts/safe_move.py の check_path）が全点について済ませている。
ここは最後の砦として、可動範囲の端から 80 カウント以内に入らないことだけを見る。

    python trajectory.py points.json 0.06 400 50
        points.json = {"points": [{"1": 1990, ...}, ...], "sample": [止まる点の番号],
                       "speeds": [{"1": 120, ...}, ...]（なければ全点で上限の速さ）, "log": true/false,
                       "gains": {"1": 16, "2": 64, ...}（流す間の P。なければ書かない）}
        間隔 0.06 秒、速度上限 400、加速度 50
    python trajectory.py points.json 0.02 0 254
        速度上限 0 は上限なし（サーボの最高速）。"speeds" を付けずに使う（LeRobot と同じ送り方）

log のとき、各区間の 1/3 と 2/3 の時点（"log_phases" で変えられる）で全関節の位置を読み、時刻と一緒に返す。

"record": {"dir": フォルダ, "parts": 分けた数, "pre_reads": 3, "flush_every": 25} を付けたときだけ（模倣学習の
生記録。scripts/episode_log.py と同じ形式）、送った指令と読んだ位置を、単調時計の整数 ns と一緒に、
そのフォルダの
sent.csv と joints.csv へ少しずつ書く。流し始める前に pre_reads 回だけ位置を読み、log も入れる。付けなければ、
動きも出力も今までと同じ。
"""

from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import scservo_sdk as scs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from move_to import MARGIN, _range_file, read  # noqa: E402
from pose_to import DEFAULT_TORQUE, TORQUE_LIMITS  # noqa: E402

BAUDRATE = 1_000_000
GOAL = 42  # 目標位置（2 バイト）、時間（2 バイト、使わない）、速度（2 バイト）の順に並ぶ
PRESENT = 56
P_GAIN = 21
MAX_ACC = 85  # 加速度の上限（工場出荷 50）
LOCK = 55
SETTLE_S = 0.5  # P を書いてから流し始めるまで。硬さが変わり、重力で沈んでいた分が戻るのを待つ


def read1(packet, port, servo_id: int, addr: int) -> int:
    value, comm, _ = packet.read1ByteTxRx(port, servo_id, addr)
    if comm != scs.COMM_SUCCESS:
        raise SystemExit(f"ID={servo_id} の {addr} 番を読めませんでした")
    return value


def positions(reader, joints) -> dict[int, int | None]:
    """同期読み出しで、全関節の今の位置を読む。"""
    if reader.txRxPacket() != scs.COMM_SUCCESS:
        return {i: None for i in joints}
    return {i: reader.getData(i, PRESENT, 2) if reader.isAvailable(i, PRESENT, 2) else None for i in joints}


# 生記録の列（scripts/episode_log.py の SENT_FIELDS・JOINT_FIELDS と同じ。Pi のホームでも動くよう、
# ここに持つ）
RECORD_JOINT_IDS = (1, 2, 3, 4, 5, 6)
RECORD_SENT = ("send_index", "target_index", "send_start_ns", "send_end_ns",
               *(f"q{sid}" for sid in RECORD_JOINT_IDS))
RECORD_JOINTS = ("read_index", "read_start_ns", "read_end_ns", "valid", "error",
                 *(f"q{sid}" for sid in RECORD_JOINT_IDS))


class Recorder:
    """送った指令と読んだ位置を、episode の sent.csv と joints.csv へ少しずつ書く（"record" のときだけ）。"""

    def __init__(self, config: dict):
        import csv

        folder = Path(config["dir"])
        if not folder.is_dir():
            raise SystemExit(f"記録のフォルダがありません：{folder}")
        self.parts = int(config.get("parts", 1))
        self.pre_reads = int(config.get("pre_reads", 3))
        self.flush_every = max(1, int(config.get("flush_every", 25)))
        self.files, self.writers, self.counts = {}, {}, {"sent": 0, "joints": 0}
        for name, fields in (("sent", RECORD_SENT), ("joints", RECORD_JOINTS)):
            path = folder / f"{name}.csv"
            new = not path.exists() or path.stat().st_size == 0
            self.files[name] = path.open("a", newline="", encoding="utf-8")
            self.writers[name] = csv.DictWriter(self.files[name], fieldnames=list(fields))
            if new:
                self.writers[name].writeheader()
        self.first_send_ns = self.last_send_ns = None

    def _write(self, name: str, row: dict) -> None:
        self.writers[name].writerow(row)
        self.counts[name] += 1
        if self.counts[name] % self.flush_every == 0:
            self.files[name].flush()

    def send(self, index: int, start_ns: int, end_ns: int, point: dict[int, int]) -> None:
        target = 0 if index == 0 else (index + self.parts - 1) // self.parts
        self._write("sent", {"send_index": index, "target_index": target, "send_start_ns": start_ns,
                             "send_end_ns": end_ns,
                             **{f"q{sid}": point.get(sid, "") for sid in RECORD_JOINT_IDS}})
        self.first_send_ns = start_ns if self.first_send_ns is None else self.first_send_ns
        self.last_send_ns = start_ns

    def read(self, start_ns: int, end_ns: int, values: dict[int, int | None]) -> None:
        missing = [sid for sid in RECORD_JOINT_IDS if values.get(sid) is None]
        reason = f"missing:{','.join(map(str, missing))}" if missing else ""
        self._write("joints", {"read_index": self.counts["joints"], "read_start_ns": start_ns,
                               "read_end_ns": end_ns, "valid": int(not reason), "error": reason,
                               **{f"q{sid}": ("" if values.get(sid) is None else values[sid])
                                  for sid in RECORD_JOINT_IDS}})

    def close(self) -> None:
        for handle in self.files.values():
            if not handle.closed:
                handle.flush()
                handle.close()

    def summary(self) -> dict:
        return {"sent_rows": self.counts["sent"], "joint_rows": self.counts["joints"],
                "first_send_ns": self.first_send_ns, "last_send_ns": self.last_send_ns,
                "clock": "monotonic_ns"}


def read_positions(reader, joints, recorder: Recorder | None = None) -> dict[int, int | None]:
    """positions と同じ。記録のときは、読み始めと読み終わりの単調時計と一緒に joints.csv へ書く。"""
    start = time.monotonic_ns()
    values = positions(reader, joints)
    if recorder is not None:
        recorder.read(start, time.monotonic_ns(), values)
    return values


def main() -> None:
    loaded = json.loads(Path(sys.argv[1]).read_text())
    raw_points = loaded["points"] if isinstance(loaded, dict) else loaded
    sample_at = set(loaded.get("sample", [])) if isinstance(loaded, dict) else set()
    raw_speeds = loaded.get("speeds") if isinstance(loaded, dict) else None
    log = bool(loaded.get("log")) if isinstance(loaded, dict) else False
    phases = loaded.get("log_phases", [1 / 3, 2 / 3]) if isinstance(loaded, dict) else []
    points = [{int(k): int(v) for k, v in p.items()} for p in raw_points]
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
    speed = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    acceleration = int(sys.argv[4]) if len(sys.argv) > 4 else 50
    speeds = ([{int(k): min(speed, int(v)) for k, v in s.items()} for s in raw_speeds] if raw_speeds
              else [{i: speed for i in p} for p in points])
    if len(speeds) != len(points):
        raise SystemExit("速さの列と点の列の長さが違います")
    record = loaded.get("record") if isinstance(loaded, dict) else None
    recorder = Recorder(record) if record else None
    log = log or recorder is not None  # 記録のときは、流しながら毎区間読む

    limits = json.loads(_range_file().read_text())["joints"]
    for point in points:
        for servo_id, goal in point.items():
            low = limits[str(servo_id)]["min"] + MARGIN
            high = limits[str(servo_id)]["max"] - MARGIN
            if not low <= goal <= high:
                raise SystemExit(f"ID={servo_id}: 目標 {goal} は安全範囲 {low}〜{high} の外です")

    port = scs.PortHandler(sorted(glob.glob("/dev/ttyACM*"))[0])
    port.openPort()
    port.setBaudRate(BAUDRATE)
    packet = scs.PacketHandler(0)

    joints = sorted(points[0])
    gains = {int(k): int(v) for k, v in loaded.get("gains", {}).items()} if isinstance(loaded, dict) else {}
    raised, saved = {}, {}  # 流す間だけ書き換えた、加速度の上限と P の元の値
    try:
        for servo_id in joints:
            limit = read1(packet, port, servo_id, MAX_ACC)
            wanted = gains.get(servo_id)
            if acceleration <= limit and wanted is None:
                continue
            if read1(packet, port, servo_id, LOCK) != 1:
                raise SystemExit(f"ID={servo_id} の書き込みロックが 1 ではありません。"
                                 "電源を切っても残る書き込みになるので中止します")
            if acceleration > limit:
                packet.write1ByteTxRx(port, servo_id, MAX_ACC, acceleration)
                raised[servo_id] = limit
            if wanted is not None:
                before = read1(packet, port, servo_id, P_GAIN)
                if before != wanted:
                    packet.write1ByteTxRx(port, servo_id, P_GAIN, wanted)
                    saved[servo_id] = before
                    if read1(packet, port, servo_id, P_GAIN) != wanted:
                        raise SystemExit(f"ID={servo_id} の P を {wanted} にできませんでした")
        for servo_id in joints:
            packet.write1ByteTxRx(port, servo_id, 41, acceleration)
            packet.write2ByteTxRx(port, servo_id, 46, speeds[0][servo_id])
            packet.write2ByteTxRx(port, servo_id, 48, TORQUE_LIMITS.get(servo_id, DEFAULT_TORQUE))
            packet.write1ByteTxRx(port, servo_id, 40, 1)
        if saved:
            time.sleep(SETTLE_S)
        writer = scs.GroupSyncWrite(port, packet, GOAL, 6)
        reader = scs.GroupSyncRead(port, packet, PRESENT, 2)
        for servo_id in joints:
            reader.addParam(servo_id)
        # 最初の指令より前の観測（最初の指令のあとに読んだ値を、最初の観測に使わないため）
        if recorder is not None:
            for _ in range(recorder.pre_reads):
                read_positions(reader, joints, recorder)
                time.sleep(dt)

        started, late, samples, trace = time.time(), 0, {}, []
        for step, point in enumerate(points):
            writer.clearParam()
            for servo_id in joints:
                goal, rate = point[servo_id], speeds[step][servo_id]
                writer.addParam(servo_id, [goal & 0xFF, goal >> 8, 0, 0, rate & 0xFF, rate >> 8])
            send_start = time.monotonic_ns()
            writer.txPacket()
            if recorder is not None:
                recorder.send(step, send_start, time.monotonic_ns(), point)
            if step in sample_at:
                reading = time.time()
                samples[step] = read_positions(reader, joints, recorder)
                started += time.time() - reading  # 読んだ時間だけ、以後の予定を後ろへずらす
            if log:
                for phase, fraction in enumerate(phases, 1):
                    wait = started + (step + fraction) * dt - time.time()
                    if wait > 0:
                        time.sleep(wait)
                    trace.append([round(time.time() - started, 4), step, phase,
                                  read_positions(reader, joints, recorder)])
            due = started + (step + 1) * dt
            if time.time() > due:
                late += 1
            else:
                time.sleep(due - time.time())

        time.sleep(0.5)
        after = read_positions(reader, joints, recorder)
        loads = {i: read(packet, port, i, 60) for i in joints}
    finally:
        for servo_id, limit in raised.items():
            packet.write1ByteTxRx(port, servo_id, MAX_ACC, limit)
        for servo_id, gain in saved.items():
            packet.write1ByteTxRx(port, servo_id, P_GAIN, gain)
        port.closePort()
        if recorder is not None:
            recorder.close()
    print(json.dumps({"points": len(points), "dt": dt, "speed": speed, "matched": bool(raw_speeds),
                      "acceleration": acceleration,
                      "elapsed": round(time.time() - started, 2), "late_steps": late,
                      "after": after, "load": loads, "raised_max_acc": {str(k): v for k, v in raised.items()},
                      "gains": {str(k): v for k, v in gains.items()},
                      "restored_p": {str(k): v for k, v in saved.items()},
                      "samples": {str(k): v for k, v in samples.items()},
                      "trace": [[t, s, ph, {str(k): v for k, v in pos.items()}] for t, s, ph, pos in trace],
                      **({"record": recorder.summary()} if recorder is not None else {})},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
