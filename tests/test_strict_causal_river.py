# -*- coding: utf-8 -*-
"""2026-12-27 用户实测问题防回归：
1) 严禁手牌减少猜牌名提前写到桌面轨迹（牌没亮就锁名）；
2) 严禁未来帧探针/补帧或 abs() 容差把未来识别框/牌名贴到当前画面；
3) 打过的牌牌名一旦锁定不再被刷新/reid/4张规则/邻近新轨迹改写（不每次实时重认）；
4) 视图最终 `rivers['未归属']['ordered']` 顺序恒定（不被 view_assemble 二次排序打乱）。
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

from mahjong.live_server import LiveServer, _env_flag, _lock_recheck_budget
from mahjong.river_ledger import RiverHistoryStabilizer, apply_strict_lock_policy
from mahjong.table_memory import TableMemory
from mahjong.tiles import BASIC_TILE_NAMES


def _mem_prod_like() -> TableMemory:
    m = TableMemory(
        {str(t): 4 for t in BASIC_TILE_NAMES},
        turn_order=("我", "下家", "对家", "上家"), start_player="我",
        ownership=False, lock_min_hits=2, allow_stable_refresh=True,
        strong_refresh=True, live_tracking=True,
    )
    apply_strict_lock_policy(m)
    return m


def _det(box, tile, conf=0.95):
    return {
        "box": list(box), "tile": tile, "conf": conf, "det_conf": 0.95,
        "cls_tile": tile, "cls_conf": conf, "det_tile": tile, "cls_skipped": False,
        "det_id": "d1", "zone": "我",
    }


def test_lock_recheck_and_hand_hint_defaults_off(monkeypatch):
    monkeypatch.delenv("MAHJONG_LOCK_RECHECK", raising=False)
    monkeypatch.delenv("MAHJONG_HAND_DISCARD_LABEL_HINT", raising=False)
    assert _lock_recheck_budget() == 0
    assert _env_flag("MAHJONG_HAND_DISCARD_LABEL_HINT", "0") is False


def test_strict_policy_locks_label_against_refresh_reid_and_copies_rule():
    mem = _mem_prod_like()
    b0 = [300.0, 300.0, 380.0, 350.0]
    # 前 4 帧真实分类为 西风 → 锁定牌名
    for i in range(4):
        mem.update(40.0 + i * 0.5, [_det(b0, "西风", 0.95)], fast=False)
    tr0 = next(iter(mem._tracks.values()))
    assert tr0.label == "西风", f"未按预期锁定西风: {tr0.label}, source={tr0.label_source}"

    # 后续 20 帧即便每帧分类复核都强烈给出别的牌名（模拟旧间歇复核/强刷新/reid），牌名也绝不改变
    for i in range(20):
        mem.update(42.0 + i * 0.5, [_det(b0, "1万", 0.99)], fast=False)
    assert tr0.label == "西风", f"已锁死牌被重认改写: {tr0.label}"

    # 手牌猜测 hand_discard 也不允许改它（默认调用方传 None，这里即便直接测 TableMemory 也只补未锁轨迹）
    assert mem._hand_hint is None


def test_hand_hint_would_stamp_without_none_guard_so_caller_must_pass_none():
    """证明根因真实存在：若把 hand_discard 传给 memory，未锁轨迹会被写上猜测牌名。
    DD R20 解耦：live_server 始终传 hand_discard（归属证据），牌名回填改由
    MAHJONG_HAND_LABEL_HINT（默认 0）在 TableMemory 内部门控——默认关时仍无剧透。"""
    m_plain = TableMemory(
        {str(t): 4 for t in BASIC_TILE_NAMES},
        ownership=False, live_tracking=True,
    )
    m_plain.update(10.0, [], hand_tiles=["5万"] * 10, hand_discard="9筒")
    assert m_plain._hand_hint is not None and m_plain._hand_hint[0] == "9筒"
    # 解耦后：归属证据常开（不再在调用方 None 化）；防剧透由 TableMemory._hand_label_hint_enabled 门控
    # DS 修复轮 R3：喂锚值改为 _hint_feed 暂存变量（MAHJONG_HAND_HINT_TILE_CHECK 默认关时
    # _hint_feed = hs.get("discard") 逐字同值；开时假 hint 置 None），断言按新喂锚形态登记。
    src = Path("mahjong/live_server.py").read_text(encoding="utf-8")
    assert "_hint_feed = hs.get(\"discard\")" in src
    assert "hand_discard=_hint_feed" in src
    from mahjong.flags import FLAG_DEFAULTS
    assert FLAG_DEFAULTS.get("MAHJONG_HAND_LABEL_HINT") == "0"
    assert FLAG_DEFAULTS.get("MAHJONG_HAND_DISCARD_LABEL_HINT") == "0"


def test_no_future_probes_or_extra_future_store_in_worker_source():
    src = Path("mahjong/live_server.py").read_text(encoding="utf-8")
    worker_src = src.split("def _auto_worker", 1)[1]
    # 旧未来帧探针与 t+0.3/0.6 补帧回写 t 的代码必须彻底消失
    assert "round(t + 0.35, 3)" not in worker_src
    assert "t=t, input_t=tt" not in worker_src
    assert "t=t, input_t=alt" not in worker_src
    # 暂停补识别只能 input_t=t
    assert "_store(res, bucket, False, t=t, input_t=t)" in worker_src


def test_glasses_api_never_shows_future_auto_result_on_earlier_video_frame(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "tiny.mp4").write_bytes(b"0" * 1024)
    ldir = tmp_path / "learning"
    server = LiveServer("127.0.0.1", 0, uploads_dir=uploads, games_dir=tmp_path / "games",
                        learning_dir=str(ldir))
    try:
        sid = server.create_glasses_session(
            "hainan_mahjong", video_name="tiny.mp4", start=0.0, end=100.0, auto_enabled=False,
        )
        rec = server.get_session(sid)
        rec.auto_enabled = True
        rec.auto_status = "running"
        row = {
            "tile": "红中", "box": [900, 380, 980, 430], "track_id": 1, "seq": 1,
            "confirmed": True, "locked": True, "first_t": 50.0, "source": "auto",
        }
        rec.auto_result = {
            "ok": True, "t": 50.0, "input_t": 50.0, "status": "running",
            "hand_tiles": ["9万"], "hand": [{"tile": "9万", "box": [300, 800, 380, 900]}],
            "hand_conf": 0.99, "hand_locked": True,
            "table": [dict(row)], "table_tracks": [dict(row)], "table_history": [dict(row)],
            "table_by_zone": {"未归属": ["红中"]}, "melds": [], "turn": {},
            "frame_w": 1920, "frame_h": 1080,
        }

        def get_at(tt: float):
            with urllib.request.urlopen(f"{server.base_url}/api/glasses/{sid}?t={tt}", timeout=10) as r:
                return json.loads(r.read().decode("utf-8"))

        # 视频在 49.5s（牌还没打出来）：t=50.0 的识别结果绝不能贴上来
        v_before = get_at(49.5)
        assert v_before["rivers"]["未归属"]["ordered"] == [], v_before["rivers"]["未归属"]
        assert v_before["table_tiles"] == [], v_before["table_tiles"]
        assert v_before["own_hand"] == [], v_before["own_hand"]

        # 视频走到 50.0s：可以显示 t=50.0 的识别结果
        v_now = get_at(50.0)
        assert [x["tile"] for x in v_now["rivers"]["未归属"]["ordered"]] == ["红中"]
        assert v_now["own_hand"] == ["9万"]
    finally:
        server.stop()


def test_stabilizer_freezes_slot_tile_and_view_assemble_preserves_order():
    st = RiverHistoryStabilizer(exit_grace_s=1.0, tomb_ttl_s=10.0, match_px=40.0, revive_px=50.0)
    boxes = [(100 + i * 90, 300, 170 + i * 90, 350) for i in range(4)]
    names = ["3万", "北风", "7筒", "发财"]
    rows0 = [
        {"track_id": 100 + i, "tile": names[i], "box": list(boxes[i]), "first_t": 10.0 + i * 5, "seq": i + 1}
        for i in range(4)
    ]
    out1 = st.update(rows0, t=10.0)
    assert [r["tile"] for r in out1] == names

    # 1) 中间牌位短暂掉出 0.5s（桥接内）再回来，同时第3个位置来了一个新 track_id 报不同牌名：
    #    桥接保活 + 已冻结牌名不被邻近新轨迹改写；列表顺序严格不变
    t1_rows = [rows0[0], rows0[1], dict(rows0[2], track_id=999, tile="9万"), rows0[3]]
    out2 = st.update(t1_rows, t=10.5)
    assert [r["tile"] for r in out2] == names
    assert [r["track_id"] for r in out2] == [r["track_id"] for r in out1]

    # 2) 用 build_glasses_view 验证下游 view_assemble 按 (t, seq) 排序后顺序依然与 slot 顺序一致
    from mahjong.events import Event  # noqa: F401
    from mahjong.game_io import GameDocument
    from mahjong.glasses import build_glasses_view, load_ruleset_config
    from mahjong.live import SYNC_MODE, LiveAnalysisSession

    rules = load_ruleset_config("hainan_mahjong")
    doc = GameDocument.create_new(rules)
    sess = LiveAnalysisSession(doc, 0.0, 100.0, mode=SYNC_MODE, video_name="x.mp4")
    meta = {
        "session_id": "s", "video_name": "x.mp4", "start_time": 0.0, "end_time": 100.0,
        "mode": SYNC_MODE, "is_simulated": False,
        "rule": {"id": "hainan_mahjong", "name": "海南麻将", "tile_count": 136,
                 "tile_set": "basic_136", "tiles": list(rules.get("tiles") or [])},
    }
    # 故意把 rows0 顺序打乱、first_t 也不同（模拟未归属上游乱序），验证稳定器输出经 build_glasses_view 仍严格按入列顺序
    out3 = st.update(list(reversed(rows0)), t=11.0)
    view = build_glasses_view(doc, rules, sess.analysis_at(11.0), [], 11.0, meta, auto_result={
        "ok": True, "t": 11.0, "hand_tiles": [], "hand": [], "table": [],
        "table_history": out3, "melds": [], "turn": {},
    }, owner_enabled=False)
    ordered = view["rivers"]["未归属"]["ordered"]
    assert [x["tile"] for x in ordered] == names


def test_bowl_exclusion_circle_purges_slots_and_blocks_tomb_revival():
    bvg_box = [801.0, 364.0, 891.0, 422.0]  # 中心 (846, 393)
    st = RiverHistoryStabilizer(exit_grace_s=5.0, tomb_ttl_s=20.0)
    # 内碗误检槽 + 附近真实河牌槽（距内碗中心 95px，安全）
    st.update([
        {"track_id": 2, "tile": "1筒", "box": [795, 366, 931, 434], "first_t": 40.0, "seq": 1},   # 中心(863,400) 距内碗17px
        {"track_id": 20, "tile": "西风", "box": [920, 345, 1010, 395], "first_t": 45.0, "seq": 2},  # 中心(965,370) 距内碗121px
    ], t=50.0, exclude_circle=None)
    assert [r["tile"] for r in st.dead_rows()] == ["1筒", "西风"]

    # 内碗裸露出（禁区开启）：1筒 立即消失且不进墓碑；西风保留
    out = st.update(
        [{"track_id": 20, "tile": "西风", "box": [920, 345, 1010, 395], "first_t": 45.0, "seq": 2}],
        t=50.3, exclude_circle=(846.0, 393.0, 52.0),
    )
    assert [r["tile"] for r in out] == ["西风"]
    assert st.revive_count == 0

    # 模拟后续 NCC 波动掉到阈值以下（禁区临时关闭）+ 内碗位置又冒出 1筒：
    # 由于旧槽已被彻底清除（未进墓碑），此时只能按新轨迹正常判定；禁区再开时仍会立即清除
    out2 = st.update(
        [
            {"track_id": 88, "tile": "白板", "box": [795, 366, 891, 434], "first_t": 51.0, "seq": 3},
            {"track_id": 20, "tile": "西风", "box": [920, 345, 1010, 395], "first_t": 45.0, "seq": 2},
        ],
        t=52.0, exclude_circle=(846.0, 393.0, 52.0),
    )
    assert [r["tile"] for r in out2] == ["西风"]


def test_bowl_radius_gate_clears_inner_bowl_but_keeps_real_nearby_tile():
    from mahjong.river_ledger import BowlViewGate
    g = BowlViewGate()
    bb = [802.0, 364.0, 892.0, 422.0]  # 中心 (847, 393)
    rows = [
        {"track_id": 1, "tile": "1筒", "box": [795, 366, 931, 434]},   # 中心(863,400) 距17.5px → 删
        {"track_id": 2, "tile": "白板", "box": [792, 365, 881, 416]},  # 中心(836.5,390.5) 距11px → 删
        {"track_id": 3, "tile": "北风", "box": [875, 375, 967, 425]},  # 真值北风(921,400) 距74px → 保留
    ]
    kept = g.filter_rows(rows, bb)
    assert [r["tile"] for r in kept] == ["北风"]
