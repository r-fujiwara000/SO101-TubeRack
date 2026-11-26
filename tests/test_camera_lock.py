"""カメラの設定の読み取りと、固定したい値との比べ方を確かめる（カメラは使わない）。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import camera_lock  # noqa: E402

# v4l2-ctl -C の出力。選択肢のある設定は、値のあとに説明が付く
AUTOMATIC = """gain: 255
white_balance_automatic: 1
white_balance_temperature: 3155
auto_exposure: 3 (Aperture Priority Mode)
exposure_time_absolute: 333
focus_automatic_continuous: 1
focus_absolute: 30
"""


def test_parse_reads_values_and_ignores_the_description():
    now = camera_lock.parse(AUTOMATIC)
    assert now["auto_exposure"] == 3
    assert now["white_balance_temperature"] == 3155
    assert len(now) == 7


def test_automatic_camera_is_reported_as_not_locked():
    wrong = camera_lock.differences(camera_lock.parse(AUTOMATIC), camera_lock.MANUAL | camera_lock.VALUES)
    # ゲインと焦点は、自動のときの値がたまたま固定の値と同じ
    assert len(wrong) == 5
    assert any(item.startswith("auto_exposure 3") for item in wrong)


def test_locked_camera_has_no_differences():
    wanted = camera_lock.MANUAL | camera_lock.VALUES
    assert camera_lock.differences(dict(wanted), wanted) == []


def test_a_setting_that_cannot_be_read_counts_as_different():
    wanted = camera_lock.MANUAL | camera_lock.VALUES
    now = {name: value for name, value in wanted.items() if name != "gain"}
    assert camera_lock.differences(now, wanted) == ["gain 読めない（固定は 255）"]


def test_the_camera_is_found_by_its_connection_name_not_by_a_fixed_number(monkeypatch, tmp_path):
    """/dev/video の番号は起動のたびに変わることがある。USB カメラの名前の付いた入口から、今の番号を得る。"""
    real = tmp_path / "video3"
    real.touch()
    link = tmp_path / "usb-some_camera-video-index0"
    link.symlink_to(real)
    monkeypatch.setattr(camera_lock.glob, "glob", lambda pattern: [str(link)])
    assert camera_lock.device() == str(real)
    monkeypatch.setattr(camera_lock.glob, "glob", lambda pattern: [])
    assert camera_lock.device() == "/dev/video0"  # 見つからなければ、いちばんありそうな番号


def test_gain_is_searched_until_the_reference_patch_has_the_wanted_brightness():
    asked = []

    def brighter_with_gain(gain: int) -> float:
        asked.append(gain)
        return 40.0 + 0.6 * gain  # ゲイン 0 で 40、255 で 193

    gain = camera_lock.find_gain(brighter_with_gain, 165)
    assert abs(brighter_with_gain(gain) - 165) <= 0.3
    assert len(set(asked)) <= 10  # 二分法なので、試すゲインは 10 通りまで
    assert camera_lock.find_gain(lambda gain: 300.0, 165) == 0  # 明るすぎる部屋では、いちばん低いゲイン
    assert camera_lock.find_gain(lambda gain: 20.0 + 0.1 * gain, 165) == 255  # 暗すぎる部屋では、いちばん高い


def test_reference_brightness_reads_only_the_patch():
    import numpy as np

    image = np.zeros((720, 1280, 3), np.uint8)
    x0, x1, y0, y1 = camera_lock.REFERENCE_PATCH
    image[y0:y1, x0:x1] = (120, 140, 165)  # B, G, R。明るさは、いちばん大きい 165
    assert camera_lock.reference_brightness(image) == 165.0


def test_the_matched_gain_replaces_the_default_one(monkeypatch, tmp_path):
    monkeypatch.setattr(camera_lock, "ROOT", tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    assert camera_lock.wanted()["gain"] == camera_lock.VALUES["gain"]  # 合わせた記録がなければ、既定の値
    (tmp_path / "data" / "raw" / "camera_lock_20261012_2200.json").write_text('{"gain": 255}')
    (tmp_path / "data" / "raw" / "camera_lock_20261013_0825.json").write_text('{"gain": 163}')
    assert camera_lock.wanted()["gain"] == 163  # いちばん新しい記録
    assert camera_lock.wanted()["exposure_time_absolute"] == camera_lock.VALUES["exposure_time_absolute"]


def test_matching_measures_at_the_gain_it_tries_even_though_each_frame_checks_the_lock(monkeypatch, tmp_path):
    """撮るたびの確かめが、試しているゲインを保存済みの値に戻さない（2026-10-14 の不具合）。"""
    import numpy as np

    monkeypatch.setattr(camera_lock, "ROOT", tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "camera_lock_20261013_1528.json").write_text('{"gain": 142}')
    camera = dict(camera_lock.wanted())
    monkeypatch.setattr(camera_lock, "write", camera.update)
    monkeypatch.setattr(camera_lock, "read", lambda names: {name: camera[name] for name in names})
    monkeypatch.setattr(camera_lock.time, "sleep", lambda seconds: None)

    def grab():
        return np.full((720, 1280, 3), 40.0 + 0.6 * camera["gain"], np.uint8)  # ゲイン 142 で 125

    monkeypatch.setitem(camera_lock._OPEN, "grab", grab)
    found = camera_lock.match()
    assert abs(found["brightness"] - camera_lock.REFERENCE_V) <= 1
    assert camera["gain"] == found["gain"] == camera_lock.wanted()["gain"] != 142
    assert camera_lock._TRYING == {}


def test_a_photo_for_measuring_is_not_taken_when_the_settings_do_not_stay_locked(monkeypatch):
    """記録の写真（frame）は、3 回入れ直して固定できなくてもそのまま撮る。測る写真（measuring_frame）は
    止まる。"""
    import numpy as np
    import pytest

    camera = {**camera_lock.wanted(), "focus_automatic_continuous": 1}  # 焦点が自動に戻ったまま
    monkeypatch.setattr(camera_lock, "write", lambda values: None)  # 入れても効かない
    monkeypatch.setattr(camera_lock, "read", lambda names: {name: camera[name] for name in names})
    monkeypatch.setattr(camera_lock.time, "sleep", lambda seconds: None)
    monkeypatch.setitem(camera_lock._OPEN, "grab", lambda: np.zeros((4, 4, 3), np.uint8))
    assert camera_lock.frame().shape == (4, 4, 3)
    with pytest.raises(SystemExit, match="focus_automatic_continuous"):
        camera_lock.measuring_frame()
    camera["focus_automatic_continuous"] = 0
    assert camera_lock.measuring_frame().shape == (4, 4, 3)
