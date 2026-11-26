"""繰り返し性の測定計画が、危なくないことを実機なしで確かめる。

測定姿勢を書き換えたときに、机に近づく姿勢を選んでしまっていないかを、ここで捕まえる。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "so101" / "so101_new_calib.xml"

pytestmark = pytest.mark.skipif(
    not MODEL.exists(), reason="公式モデルが未取得（scripts/fetch_model.sh で取得する）"
)


def _repeatability():
    spec = importlib.util.spec_from_file_location("repeatability", ROOT / "scripts" / "repeatability.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_measurement_poses_keep_the_tip_far_from_the_table():
    """これから測る姿勢は、どの関節を ±DELTA 動かしても、先端が机から 200 mm 以上離れている。"""
    rp = _repeatability()
    for name, pose in rp.POSES.items():
        if name in rp.RETIRED:
            continue
        lowest = rp.check_excursions(pose["raw"])
        assert min(lowest.values()) > 200.0, f"姿勢 {name} の最低高さ {min(lowest.values()):.0f} mm"


def test_retired_poses_are_rejected_by_the_current_check():
    """使わなくなった姿勢は、いまの検査で本当に弾かれること（理由を忘れないため）。"""
    rp = _repeatability()
    for name in rp.RETIRED:
        with pytest.raises(SystemExit):
            rp.check_excursions(rp.POSES[name]["raw"])


def test_measurement_poses_leave_room_for_the_excursion():
    """目標 ±DELTA が、実測した可動範囲の内側に収まっている。"""
    rp = _repeatability()
    for name, pose in rp.POSES.items():
        for servo_id in rp.MEASURED_JOINTS:
            limits = rp.RANGES[str(servo_id)]
            target = pose["raw"][servo_id]
            assert limits["min"] + 100 <= target - rp.DELTA, f"姿勢 {name} の ID={servo_id} が下端に近い"
            assert target + rp.DELTA <= limits["max"] - 100, f"姿勢 {name} の ID={servo_id} が上端に近い"


def test_summarize_separates_spread_from_hysteresis():
    """近づく向きによる差を、ばらつきと取り違えないこと。"""
    rp = _repeatability()
    records = []
    for cycle in range(5):
        records.append({"cycle": cycle, "direction": "下から", "target": 2000, "arrived": 2010})
        records.append({"cycle": cycle, "direction": "上から", "target": 2000, "arrived": 1990})
    result = rp.summarize(records)
    step = 360 / 4096
    assert result["ばらつき[deg]"] == pytest.approx(0.0)  # 各向きの中ではぶれていない
    assert result["ヒステリシス[deg]"] == pytest.approx(-20 * step)  # 上から来ると 20 カウント手前
    assert result["系統ずれ[deg]"] == pytest.approx(0.0)  # 平均すると指令どおり


def test_summarize_separates_slow_drift_from_spread():
    """じわじわ沈む分を、ばらつきと数えないこと。"""
    rp = _repeatability()
    records = []
    for cycle in range(10):
        # 毎回 2 カウントずつ沈むだけで、ばらつきはゼロ
        records.append({"cycle": cycle, "direction": "下から", "target": 2000, "arrived": 2000 + 2 * cycle})
        records.append({"cycle": cycle, "direction": "上から", "target": 2000, "arrived": 2000 + 2 * cycle})
    result = rp.summarize(records)
    step = 360 / 4096
    assert result["ばらつき[deg]"] > 0.5 * step  # そのまま測ると、沈みがばらつきに化ける
    assert result["傾向除去後[deg]"] == pytest.approx(0.0, abs=1e-9)  # 傾向を除けば、ばらつきはない
    assert result["ドリフト[deg/回]"] == pytest.approx(2 * step)
    assert result["ヒステリシス[deg]"] == pytest.approx(0.0)


def test_compensation_pushes_the_command_against_gravity():
    """重力で垂れる向きと逆に、指令をずらしていること。"""
    rp = _repeatability()
    pose = rp.POSES["A"]["raw"]
    corrections = rp.corrections_for(pose)

    # 肩（ID=2）は腕の重さを支えていて、重力トルクが最も大きい
    torques = {sid: rp.gravity_torque(pose, sid) for sid in rp.MEASURED_JOINTS}
    assert abs(torques[2]) == max(abs(t) for t in torques.values())

    # 補正はトルクと逆符号で、比例している
    for sid, correction in corrections.items():
        assert correction == pytest.approx(-rp.GRAVITY_GAIN * torques[sid], abs=1.0)

    # 荷重のない旋回軸には、ほとんど補正がかからない
    assert abs(corrections[1]) <= 1
    # 肩には、実測した系統ずれ（-34 カウント）に見合う補正がかかる。
    # 係数は全姿勢で当てはめたもので、後ろ側の A はやや小さめ（約 29）に出る
    assert 25 <= corrections[2] <= 40


def test_one_sided_correction_adds_half_the_friction():
    """片側からだけ近づくときは、摩擦の半分も先回りで足すこと。"""
    rp = _repeatability()
    pose = rp.POSES["A"]["raw"]
    both = rp.corrections_for(pose)
    below = rp.corrections_for(pose, "下から")
    above = rp.corrections_for(pose, "上から")

    for sid in rp.MEASURED_JOINTS:
        friction_half = (rp.FRICTION_BASE + rp.FRICTION_GAIN * abs(rp.gravity_torque(pose, sid))) / 2
        assert below[sid] - both[sid] == pytest.approx(friction_half, abs=1.0)
        assert both[sid] - above[sid] == pytest.approx(friction_half, abs=1.0)
    # 肩は実測のヒステリシス 32.6 カウントの半分ぶん、余計にずらす
    assert 14 <= below[2] - both[2] <= 20


def test_summarize_reports_no_hysteresis_for_one_sided_data():
    """片側だけのデータから、ヒステリシスを出したことにしないこと。"""
    rp = _repeatability()
    records = [{"cycle": c, "direction": "下から", "target": 2000, "arrived": 2000 + c % 2}
               for c in range(10)]
    result = rp.summarize(records)
    assert result["ヒステリシス[deg]"] != result["ヒステリシス[deg]"]  # NaN
    assert result["ばらつき[deg]"] > 0
