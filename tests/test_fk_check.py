"""順運動学スクリプトの回帰テスト（実機なしで通る）。

公式モデルの寸法が変わっていないこと、スクリプトが壊れていないことを守る。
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


def _load_fk():
    spec = importlib.util.spec_from_file_location("fk_check", ROOT / "scripts" / "fk_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.forward_kinematics


def test_zero_pose():
    """全関節 0°: 腕を前に水平に伸ばした姿勢。"""
    result = _load_fk()([0, 0, 0, 0, 0])
    assert result["x"] == pytest.approx(391.4, abs=0.5)
    assert result["z"] == pytest.approx(226.5, abs=0.5)
    assert result["pitch"] == pytest.approx(90.0, abs=0.1)


def test_tool_pointing_down():
    """肩・肘・手首の合計が 90° のとき、工具は真下を向く。"""
    result = _load_fk()([0, -11, 37, 64, 0])
    assert result["pitch"] == pytest.approx(0.0, abs=0.1)
    assert result["height"] == pytest.approx(21.2, abs=0.5)
