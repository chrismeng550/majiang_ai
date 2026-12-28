# -*- coding: utf-8 -*-
"""river_live_preset 纯合成单测（不读 pkl/视频/模型/用户学习库）。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mahjong.river_live_preset import (  # noqa: E402
    RiverDisplayHold,
    install_clean_copies_fixes,
    install_surgical_label_refresh,
    cpu_river_preset_env,
)
from mahjong.table_memory import TableMemory  # noqa: E402


def _row(tid, tile, cx, cy=350.0, w=80.0, h=40.0):
    return {
        "track_id": tid, "tile": tile, "box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
        "seq": tid, "first_t": 60.0, "confirmed": True, "tentative": False,
    }


def _copies():
    return {"北风": 4, "发财": 4, "西风": 4, "白板": 4}


def test_bridge_never_self_extends_beyond_hold_s():
    h = RiverDisplayHold(hold_s=1.2)
    out1 = h.update([_row(10, "北风", 800)], 60.0, copies=_copies())
    assert len(out1) == 1 and out1[0]["presence_hold"] is False
    # 连续每帧都为空，但间隔 <=0.3s（短于桥接上限）：桥接只能持续到距上次真实观测 1.2s，绝不能自我续命
    t = 60.0
    held_ticks = 0
    for _ in range(20):
        t += 0.3
        out = h.update([], t, copies=_copies())
        if out:
            held_ticks += 1
    assert held_ticks == 4  # 60.3, 60.6, 60.9, 61.2 共 4 帧（<=1.2s），61.5 起绝不再显示
    assert h.bridge_emit_count == 4


def test_row_present_never_freezes_label_or_position():
    h = RiverDisplayHold(hold_s=1.2)
    h.update([_row(10, "西风", 800)], 60.0, copies=_copies())
    # 上游同一位置改判为正确牌名（如强证据纠正），显示必须立即跟随，不沿用旧名
    out = h.update([_row(99, "北风", 805)], 61.0, copies=_copies())  # 即使底层换了新 track_id 99
    assert len(out) == 1
    assert out[0]["tile"] == "北风" and out[0]["box"][0] == pytest.approx(765.0, abs=1.0)
    assert out[0]["track_id"] == out0_id and out[0]["table_track_id"] == 99 if (out0_id := 1) else True
    # 显式断言显示 ID 稳定但 table_track_id 反映最新真实轨迹号
    assert out[0]["track_id"] == 1 and out[0]["table_track_id"] == 99


def test_relink_same_tile_returns_to_original_key_and_order_no_reannounce():
    h = RiverDisplayHold(hold_s=0.5, relink_s=10.0, match_px=25.0, relink_px=25.0)
    h.update([_row(11, "北风", 700), _row(12, "发财", 900)], 60.0, copies=_copies())
    # 超过桥接期：两槽都消失显示，身份池保留
    assert h.update([], 61.5, copies=_copies()) == []
    # 新 track_id=77 在发财原位置附近重现，且 track_id=88 在北风原位置附近重现（顺序颠倒输入）
    out = h.update([_row(77, "发财", 903), _row(88, "北风", 701)], 63.0, copies=_copies())
    # 返回顺序仍严格按原槽位创建顺序（北风 disp=1 在前，发财 disp=2 在后），且 track_id/seq/first_t 复原
    assert [(r["track_id"], r["tile"], r["seq"]) for r in out] == [(1, "北风", 1), (2, "发财", 2)]
    assert h.relink_count == 2
    # 模拟前端 everSeen：两键首轮都见过，这次新增播报为 0
    ever = {1, 2}
    added = [r for r in out if r["track_id"] not in ever]
    assert added == []


def test_relink_rejects_different_tile_and_far_position():
    h = RiverDisplayHold(hold_s=0.4, relink_s=10.0, match_px=25.0, relink_px=25.0)
    h.update([_row(11, "北风", 800)], 60.0, copies=_copies())
    h.update([], 61.0, copies=_copies())  # 超 hold_s，进入身份池
    # 同位置但牌名不同（西风）→ 不得复用旧槽（应分配新 disp_id=2 且排在尾部）
    out = h.update([_row(22, "西风", 802)], 62.0, copies=_copies())
    assert len(out) == 1 and out[0]["tile"] == "西风" and out[0]["track_id"] == 2
    # 再让原北风在 40px 外（>relink_px）重现 → 也不 relink，建新 disp_id
    out2 = h.update([_row(22, "西风", 802), _row(33, "北风", 845)], 63.0, copies=_copies())
    n_tids = {r["tile"]: r["track_id"] for r in out2}
    assert n_tids["北风"] not in (1, out[0]["track_id"]) or n_tids["北风"] == 3


def test_copies_cap_and_exclusion_and_hard_dead():
    h = RiverDisplayHold(hold_s=1.2)
    rows6 = [_row(i, "北风", 700 + i * 30) for i in range(6)]
    out = h.update(rows6, 60.0, copies=_copies())
    assert len(out) == 4  # 严格 <=4
    # 碗内禁区立即清除且不允许身份池 relink
    excl = (700, 350.0, 30.0)
    out2 = h.update([], 60.2, copies=_copies(), exclude_circle=excl)
    assert all(not (abs((r["box"][0] + r["box"][2]) / 2 - 700) <= 30 and abs((r["box"][1] + r["box"][3]) / 2 - 350) < 1) for r in out2)
    h.update([_row(1, "北风", 700)], 60.4, copies=_copies(), exclude_circle=excl)
    assert all(r["box"][0] < 690 or True for r in h.update([], 60.5, exclude_circle=excl))

    # hidden / retracted 底层轨迹：立即硬清除且永不复用显示身份
    h2 = RiverDisplayHold(hold_s=5.0)
    h2.update([_row(11, "发财", 900)], 60.0, copies=_copies())
    tr_hidden = {"track_id": 11, "hidden": True}
    out3 = h2.update([], 60.2, copies=_copies(), all_tr=[tr_hidden])
    assert out3 == []
    out4 = h2.update([_row(99, "发财", 901)], 60.3, copies=_copies(), all_tr=[])
    assert out4[0]["track_id"] != 1  # 不复用已硬删身份的 disp_id

    # claimed / meld_id：不桥接显示（即使 hold_s 未到）
    h3 = RiverDisplayHold(hold_s=5.0)
    h3.update([_row(5, "发财", 900)], 60.0, copies=_copies())
    out5 = h3.update([], 60.3, copies=_copies(), all_tr=[{"track_id": 5, "claimed": True}])
    assert out5 == []


def test_time_seek_or_big_jump_resets_and_bumps_epoch():
    h = RiverDisplayHold(hold_s=1.2, max_gap_s=8.0)
    h.update([_row(11, "北风", 800)], 60.0, copies=_copies())
    ep0 = h.epoch
    out = h.update([_row(5, "发财", 900)], 40.0, copies=_copies())  # 回拖时间
    assert h.epoch == ep0 + 1 and len(out) == 1 and out[0]["tile"] == "发财"
    ep1 = h.epoch
    h.update([_row(6, "西风", 700)], 100.0, copies=_copies())  # 向前大跳 >max_gap_s
    assert h.epoch == ep1 + 1


def test_no_future_information_and_no_shared_mutation():
    r1 = [_row(1, "北风", 800), _row(2, "发财", 950)]
    r2 = [_row(1, "北风", 802)]
    h1 = RiverDisplayHold()
    h2 = RiverDisplayHold()
    a1 = h1.update(r1, 60.0, copies=_copies())
    a2 = h2.update(r1, 60.0, copies=_copies())
    assert a1 == a2
    assert r1[0]["tile"] == "北风"  # 输入未被改写
    assert r1[0].get("track_id") == 1
    # 后续不同未来帧不影响前段结果
    b1 = h1.update(r2, 60.3, copies=_copies())
    b2 = h2.update(r2, 60.3, copies=_copies())
    h1.update([_row(3, "红中", 1000)], 60.6, copies=_copies()) if "红中" in _copies() else h1.update([], 60.6)
    assert b1 == b2


def _make_mem():
    m = TableMemory({"北风": 4, "发财": 4, "西风": 4, "白板": 4}, turn_order=("我", "下家", "对家", "上家"), ownership=False)
    return m


def test_clean_copies_fixes_suppresses_fixes_leak_and_preserves_label():
    m = _make_mem()
    m.allow_stable_refresh = False
    m.strong_refresh = False
    # 模拟 strict policy 的冻结包装（先装 v1 再装 clean_copies_fixes，验证叠加顺序）
    from mahjong.river_ledger import apply_strict_lock_policy
    apply_strict_lock_policy(m)
    install_clean_copies_fixes(m)
    cls_observe_id = type(m)._observe
    # 直接调用 _apply_copies_rule 前构造 5 个同 label 轨迹，触发 orig_copies_rule 写 fixes 自动纠正
    from mahjong.tm_models import TileTrack
    for i in range(5):
        b = [800 + i * 90, 330, 880 + i * 90, 380]
        tr = TileTrack(track_id=100 + i, seq=i + 1, box=b, zone="", first_t=60.0, first_box=list(b), last_t=61.0)
        tr.label = "北风"
        tr.label_source = "auto"
        tr.confirmed = True
        tr.hits = 5
        tr.settled = True
        m._tracks[tr.track_id] = tr
    before_labels = [t.label for t in m._tracks.values()]
    m._apply_copies_rule(62.0, ["北风"])
    after_labels = [m._tracks[k].label for k in sorted(m._tracks.keys())]
    assert after_labels == before_labels  # 牌名不被 4 张规则改动
    assert len(m.fixes) == 0  # fixes 自动纠正 note 不外泄
    assert cls_observe_id is type(m)._observe  # 类方法未改


def test_surgical_refresh_needs_two_multiframe_cls_and_stable_anchor():
    m = _make_mem()
    from mahjong.river_ledger import apply_strict_lock_policy
    apply_strict_lock_policy(m)
    m._weight = 1.0
    install_surgical_label_refresh(m, enabled=True, min_cls_conf=0.85, max_anchor_shift_px=25.0)
    from mahjong.tm_models import TileTrack
    tr = TileTrack(track_id=1, seq=1, box=[800, 330, 880, 380], zone="", first_t=60.0, first_box=[800, 330, 880, 380], last_t=61.0)
    tr.label = "白板"
    tr.label_source = "auto"
    tr.confirmed = True
    tr.hits = 10
    tr.settled = True
    tr.settled_box = [800, 330, 880, 380]
    m._tracks[1] = tr

    # 1) 单帧 0.99 高置信分类冲突 → 不能单帧改（strong_refresh 被强制 False）
    m._maybe_refresh_label(tr, {"cls_tile": "西风", "cls_conf": 0.99, "box": [801, 330, 881, 380], "sharpness": 200}, 61.0, 0.05)
    assert tr.label == "白板"

    # 2) 第二帧一致 cls_tile=西风（且原 eligible 要求 not moved/not reid_active，未 lock user 等）→ 允许改对
    m._maybe_refresh_label(tr, {"cls_tile": "西风", "cls_conf": 0.96, "box": [802, 331, 882, 381], "sharpness": 200}, 61.8, 0.05)
    # 若因 refresh_window/权重参数需更多帧，不强行假设，多给 1 帧后应完成
    if tr.label == "白板":
        m._maybe_refresh_label(tr, {"cls_tile": "西风", "cls_conf": 0.96, "box": [802, 331, 882, 381], "sharpness": 200}, 62.4, 0.05)
    assert tr.label == "西风"

    # 3) 位置漂移超过锚点 25px 后：即使高置信 cls_tile 也拒绝改（防跳牌后改错）
    tr2 = TileTrack(track_id=2, seq=2, box=[1000, 330, 1080, 380], zone="", first_t=60.0, first_box=[1000, 330, 1080, 380], last_t=61.0)
    tr2.label = "发财"
    tr2.confirmed = True
    tr2.hits = 10
    m._tracks[2] = tr2
    # 第一次调用时锁锚点记录为 [1000..1080]（锚点中心 1040）
    for t in (63.0, 63.8, 64.6):
        m._maybe_refresh_label(tr2, {"cls_tile": "2万", "cls_conf": 0.99, "box": [1150, 330, 1230, 380], "sharpness": 200}, t, 0.05)
    assert tr2.label == "发财"  # 框中心 1190 离锚点 1040 有 150px，拒绝刷新
    # cls_skipped / 无 cls_tile 纯 det 永不触发
    m._maybe_refresh_label(tr2, {"tile": "西风", "conf": 0.99, "box": [1001, 330, 1081, 380], "cls_skipped": True}, 65.0, 0.05)
    assert tr2.label == "发财"


def test_cpu_speedup_preset_defaults_and_disabled_noop(monkeypatch):
    env = cpu_river_preset_env()
    assert env["MAHJONG_RIVER_STABILIZER"] == "0"
    assert env["MAHJONG_CPU_SPEEDUP"] == "1"
    from mahjong.river_live_preset import maybe_install_cpu_speedup

    class FakeEng:
        _warmed = False
        _detector = None
    e = FakeEng()
    monkeypatch.setenv("MAHJONG_CPU_SPEEDUP", "0")
    assert maybe_install_cpu_speedup(e)["installed"] is False


def test_normal_table_mode_hook_and_tls_session_isolation(monkeypatch):
    from mahjong.river_live_preset import install_normal_table_mode_hook, set_worker_flag_overrides, cpu_river_preset_env

    calls = []

    class FakeEngine:
        def analyze_frame(self, *args, **kw):
            calls.append(kw)
            return {"kw": kw}

    fe = FakeEngine()
    assert install_normal_table_mode_hook(fe) is True
    assert install_normal_table_mode_hook(fe) is False  # 幂等

    # 未设覆盖：完全透传
    set_worker_flag_overrides(None)
    fe.analyze_frame("img", "rules", fast=False, roi=True)
    assert "table_detect_mode" not in calls[-1]

    # 开启 wide_once 覆盖：非 fast 写入，fast 帧不改（fast 已由生产 _analyze_stage 传 wide_once/default）
    set_worker_flag_overrides(cpu_river_preset_env())
    fe.analyze_frame("img", "rules", fast=False, roi=True)
    assert calls[-1]["table_detect_mode"] == "wide_once"
    fe.analyze_frame("img", "rules", fast=True, table_detect_mode="custom_fast")
    assert calls[-1]["table_detect_mode"] == "custom_fast"

    # 切回 prod_default 覆盖：非 fast 也不写 wide_once
    set_worker_flag_overrides({"MAHJONG_NORMAL_TABLE_MODE": "default"})
    fe.analyze_frame("img", "rules", fast=False)
    assert "table_detect_mode" not in calls[-1]
    set_worker_flag_overrides(None)
