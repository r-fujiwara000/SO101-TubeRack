"""模倣学習の生記録（1 回 = 1 フォルダ）を書く小さな部品。Pi の上で使う。LeRobot にも学習側にも頼らない。

形式は「生記録の受け渡し v1」（列の並びは、下の *_FIELDS のとおりに固定）。時刻はすべて、同じ Pi の
単調時計（time.monotonic_ns）の整数 ns。途中で止まっても、そこまでの行が残るよう、行は少しずつ書いて流す
（fsync はしない。処理が落ちても OS に渡した分は残る）。meta.json は、始めに未完了
（recording_complete=false）で作り、あとから書き足す（置き換えは一時ファイル経由）。

送った点と狙いの対応（send_assignment = "toward_target"）：狙い k は、分けた点の parts×k 番に入る
（pick_place_run.split_path）。k ≥ 1 の狙いへ向かう点は parts×(k−1)+1 … parts×k の parts 個で、狙い k の
decision_ns は、その最初の点を書き始める直前の時刻（= sent.csv のその狙いの最初の send_start_ns）。0 番の点は
0 番の狙いそのもの。
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

SCHEMA_VERSION = 1
JOINT_IDS = (1, 2, 3, 4, 5, 6)
Q_FIELDS = tuple(f"q{sid}" for sid in JOINT_IDS)
TARGET_FIELDS = ("target_index", "decision_ns", "chunk_index", "in_scope", *Q_FIELDS)
SENT_FIELDS = ("send_index", "target_index", "send_start_ns", "send_end_ns", *Q_FIELDS)
JOINT_FIELDS = ("read_index", "read_start_ns", "read_end_ns", "valid", "error", *Q_FIELDS)
FRAME_FIELDS = ("frame_index", "camera_id", "sample_ns", "available_ns", "valid", "error", "path")
PLAN_FIELDS = ("target_index", "label", *Q_FIELDS)  # 送る前に残す計画（v1 の必須ではない、照合用）
TARGET_DT_NS, SEND_DT_NS = 60_000_000, 20_000_000
SEND_ASSIGNMENT = "toward_target"
# 止まった段階（meta の stop_stage。止まらずに終わった回は null）。setup＝撮る・見る・確かめる、plan＝計画と
# 経路の検査（送る前）、prep・start_check＝決まった待機へ行く準備と始める前の確かめ（固定開始のとき）、
# policy＝記録する区間（最初の送信から）、retreat＝放したあとの戻り。学習側の台帳と同じ語彙にする
STOP_STAGES = ("setup", "plan", "prep", "start_check", "policy", "retreat")
# 記録の用途（meta の purpose）。学習に使うかは、変換する側が用途で選ぶ（この値だけで決めない）
PURPOSES = ("collection_check", "start_check", "demo", "dev_trial", "eval_trial")


def target_of_send(send_index: int, parts: int) -> int:
    """送った点の番号 → その点が向かう狙いの番号（上の説明の対応）。"""
    if parts < 1 or send_index < 0:
        raise ValueError("parts は 1 以上、send_index は 0 以上")
    return 0 if send_index == 0 else (send_index + parts - 1) // parts


def decision_times(sent_rows: list[dict]) -> dict[int, int]:
    """sent.csv の行 → 狙いの番号ごとの、最初に書き始めた時刻（decision_ns）。"""
    first: dict[int, int] = {}
    for row in sent_rows:
        target = int(row["target_index"])
        first.setdefault(target, int(row["send_start_ns"]))
    return first


def target_rows(targets: list[dict[int, int]], decisions: dict[int, int], chunk_index: int = 0,
                in_scope: int = 1) -> list[dict]:
    """補正前の狙いの列 → targets.csv の行。実際に送った狙い（decision がある、0 から続く番号）だけを書き、
    送らなかった狙いに時刻を補わない。"""
    rows = []
    for index, target in enumerate(targets):
        if index not in decisions:
            break
        rows.append({"target_index": index, "decision_ns": decisions[index], "chunk_index": chunk_index,
                     "in_scope": in_scope, **{f"q{sid}": int(target[sid]) for sid in JOINT_IDS}})
    return rows


def joint_row(read_index: int, start_ns: int, end_ns: int, values: dict[int, int | None] | None,
              error: str = "") -> dict:
    """読んだ位置 → joints.csv の 1 行。読めなかった関節は空欄にし、理由を error に書く（0 で埋めない）。"""
    missing = [sid for sid in JOINT_IDS if values is None or values.get(sid) is None]
    reason = error or (f"missing:{','.join(map(str, missing))}" if missing else "")
    return {"read_index": read_index, "read_start_ns": start_ns, "read_end_ns": end_ns,
            "valid": int(not reason), "error": reason,
            **{f"q{sid}": ("" if values is None or values.get(sid) is None else int(values[sid]))
               for sid in JOINT_IDS}}


class RowWriter:
    """CSV に行を足していく。見出しは新しいファイルのときだけ書く。flush_every 行ごとに OS へ流す。"""

    def __init__(self, path: Path, fields: tuple[str, ...], flush_every: int = 25):
        new = not path.exists() or path.stat().st_size == 0
        self.handle = path.open("a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=list(fields), extrasaction="raise")
        self.flush_every, self.rows = max(1, flush_every), 0
        if new:
            self.writer.writeheader()
            self.handle.flush()

    def write(self, row: dict) -> None:
        self.writer.writerow(row)
        self.rows += 1
        if self.rows % self.flush_every == 0:
            self.handle.flush()

    def close(self) -> None:
        if not self.handle.closed:
            self.handle.flush()
            self.handle.close()


def write_rows(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    """表を一度に書く（置き換えは一時ファイル経由）。"""
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, data: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temp, path)


def clock_id() -> str:
    """単調時計の区別（起動ごとに変わる boot_id）。同じ回の処理は同じ起動の上で動くので、これでそろう。"""
    try:
        return "boot:" + Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return "boot:unknown"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def create_episode(root: Path, episode_id: str, fields: dict) -> Path:
    """フォルダと、未完了の meta.json を作る。同じ名前のフォルダがあれば止める（上書きしない）。"""
    folder = root / episode_id
    folder.mkdir(parents=True, exist_ok=False)
    meta = {"schema_version": SCHEMA_VERSION, "episode_id": episode_id, "synthetic": False,
            "joint_ids": list(JOINT_IDS), "target_dt_ns": TARGET_DT_NS, "send_dt_ns": SEND_DT_NS,
            "send_assignment": SEND_ASSIGNMENT, "clock": {"kind": "monotonic_ns", "id": clock_id()},
            "policy_outcome": "unknown", "retreat_outcome": "unknown", "reason": "", "stop_stage": None,
            "recording_complete": False, **fields}
    write_json(folder / "meta.json", meta)
    return folder


def update_meta(folder: Path, **fields) -> dict:
    """meta.json に書き足す（上の段の名前ごとに置き換える）。"""
    path = folder / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.update(fields)
    write_json(path, meta)
    return meta
