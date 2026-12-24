# -*- coding: utf-8 -*-
"""阶段 1 权限接线测试：默认 BASIC 初级版，归属（中级功能）三道闸门不可越权。"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.capabilities import (  # noqa: E402
    Capability, Tier, build_runtime_config, env_flag_live, env_flag_truthy,
    env_release_hits, runtime_config_from_env,
)
from mahjong.glasses_page import render_glasses_page  # noqa: E402
from mahjong.live_server import LiveServer, _ensure_table_memory  # noqa: E402


def _make_tiny_video(path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    if not writer.isOpened():
        pytest.skip("当前 OpenCV 无法写入测试视频")
    for _ in range(120):
        writer.write(np.full((180, 320, 3), (40, 110, 60), dtype=np.uint8))
    writer.release()
    return path


def _post(base, path, data):
    req = urllib.request.Request(
        base + path, data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def _get(base, path):
    with urllib.request.urlopen(base + path, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1) 纯配置层
# ---------------------------------------------------------------------------

def test_runtime_config_from_env_defaults_to_basic():
    assert runtime_config_from_env({}).tier == Tier.BASIC
    assert runtime_config_from_env({"MAHJONG_USER_TIER": "intermediate"}).tier == Tier.INTERMEDIATE
    assert runtime_config_from_env({"MAHJONG_USER_LEVEL": "2"}).tier == Tier.INTERMEDIATE
    assert runtime_config_from_env({"MAHJONG_USER_TAG": "admin"}).tier == Tier.ADMIN
    # 非法档位字符串不抛异常，按最安全的 BASIC 处理
    assert runtime_config_from_env({"MAHJONG_USER_TIER": "vip999"}).tier == Tier.BASIC


def test_runtime_config_from_env_hard_caps_owner_for_basic():
    env = {"MAHJONG_OWNER_ENABLED": "1", "MAHJONG_USER_TIER": "basic"}
    cfg = runtime_config_from_env(env)
    assert cfg.hud_owner_enabled() is False
    assert cfg.owner_toggle_allowed() is False
    assert cfg.to_table_memory_kwargs()["ownership"] is False

    env_i = {"MAHJONG_OWNER_ENABLED": "1", "MAHJONG_USER_TIER": "intermediate"}
    cfg_i = runtime_config_from_env(env_i)
    assert cfg_i.hud_owner_enabled() is True
    assert cfg_i.owner_toggle_allowed() is True
    assert cfg_i.to_table_memory_kwargs()["ownership"] is True


def test_centralized_env_helpers_match_legacy_semantics():
    # live_server 旧 _step5b_flag：缺省 True，非 falsy 即开
    assert env_flag_live("X_FLAG", {}) is True
    assert env_flag_live("X_FLAG", {"X_FLAG": "0"}) is False
    assert env_flag_live("X_FLAG", {"X_FLAG": "off"}) is False
    assert env_flag_live("X_FLAG", {"X_FLAG": "anything"}) is True
    # table_memory 旧 _env_on：缺省 False，仅 truthy 集合为开
    assert env_flag_truthy("X_FLAG", {}) is False
    assert env_flag_truthy("X_FLAG", {"X_FLAG": "1"}) is True
    assert env_flag_truthy("X_FLAG", {"X_FLAG": "on"}) is True
    assert env_flag_truthy("X_FLAG", {"X_FLAG": "anything"}) is False
    # 重复读取的释放命中数
    assert env_release_hits({}, default=None) is None
    assert env_release_hits({"MAHJONG_LIVE_FLAG_RELEASE_HITS": "0"}, default=3) == 0
    assert env_release_hits({"MAHJONG_LIVE_FLAG_RELEASE_HITS": "5"}, default=3) == 5
    assert env_release_hits({"MAHJONG_LIVE_FLAG_RELEASE_HITS": "bad"}, default=3) == 3


# ---------------------------------------------------------------------------
# 2) 运行层：live_server 会话 / 建账本 / HUD 接口三道闸门
# ---------------------------------------------------------------------------

def test_basic_session_cannot_enable_owner_by_env_or_hud_api(tmp_path, monkeypatch):
    monkeypatch.setenv("MAHJONG_OWNER_ENABLED", "1")   # 初级用户改环境变量也不能越权
    monkeypatch.delenv("MAHJONG_USER_TIER", raising=False)
    monkeypatch.delenv("MAHJONG_USER_LEVEL", raising=False)
    monkeypatch.delenv("MAHJONG_USER_TAG", raising=False)
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4")
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    base = server.base_url
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=10.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        assert rec.owner_enabled is False
        assert rec.meta()["owner_toggle_allowed"] is False
        assert rec.meta()["user_tier"] == "basic"
        assert rec.meta()["owner_enabled"] is False

        # 运行层：即使有人把内存字段改成 True，建出来的账本 ownership 仍被等级硬顶为 False
        rec.owner_enabled = True
        mem = _ensure_table_memory(rec)
        assert mem.ownership is False

        # 界面层：view 报 owner_toggle_allowed=False 且 owner_enabled 仍 False
        view = _get(base, f"/api/glasses/{sid}?t=1.5")
        assert view["owner_enabled"] is False
        assert view["owner_toggle_allowed"] is False
        assert view["user_tier"] == "basic"

        # 接口层：模拟点 HUD 归属按钮 → 仍不能打开
        status, res = _post(base, f"/api/glasses/{sid}/owner_mode", {"t": 1.5, "on": True})
        assert status == 200, res
        assert "不开放归属" in res["message"]
        assert res["view"]["owner_enabled"] is False
        assert rec.owner_enabled is False
        assert mem.ownership is False
    finally:
        server.stop()


def test_intermediate_session_can_toggle_owner_via_hud_api(tmp_path, monkeypatch):
    monkeypatch.delenv("MAHJONG_OWNER_ENABLED", raising=False)
    monkeypatch.setenv("MAHJONG_USER_TIER", "intermediate")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _make_tiny_video(uploads / "tiny.mp4")
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games")
    base = server.base_url
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=10.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        assert rec.owner_enabled is False
        assert rec.meta()["owner_toggle_allowed"] is True
        assert rec.meta()["user_tier"] == "intermediate"
        view = _get(base, f"/api/glasses/{sid}?t=1.5")
        assert view["owner_toggle_allowed"] is True
        status, res = _post(base, f"/api/glasses/{sid}/owner_mode", {"t": 1.5, "on": True})
        assert status == 200, res
        assert "开启归属" in res["message"]
        assert res["view"]["owner_enabled"] is True
        assert rec.owner_enabled is True
        assert _ensure_table_memory(rec).ownership is True
        status, res = _post(base, f"/api/glasses/{sid}/owner_mode", {"t": 1.5, "on": False})
        assert status == 200 and "关闭归属" in res["message"]
        assert rec.owner_enabled is False
    finally:
        server.stop()


def test_hud_page_hides_owner_toggle_for_basic():
    html = render_glasses_page("sid_test", {
        "session_id": "sid_test", "video_name": "tiny.mp4", "start_time": 0.0, "end_time": 10.0,
        "mode": "sync", "is_simulated": False,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136, "tile_set": "basic_136", "tiles": []},
    })
    assert "owner_toggle_allowed" in html
    assert "b.style.display = allowed ? '' : 'none';" in html
