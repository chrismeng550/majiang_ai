# -*- coding: utf-8 -*-
"""动态麻将轨迹稳定性专项测试（10 个真实场景 + 2 个等价性约束）。

不修改生产测试文件；直接驱动 TableMemory（生产同参子集），重点验证：
  1. 已确认牌被推动 1.2 张牌后恢复原 track_id / seq / first_t / 牌名 / 用户标记；
  2. 模糊帧异牌名 conf=0.60 不覆盖已确认牌名；
  3. 旧牌移动同时出现真正新牌 → 旧牌复活 + 新牌正常创建，不合并也不漏；
  4. 两张同名旧牌同时移动 → 一对一复活，不合并；
  5. 多个历史轨迹竞争同一新框 → pending_association，不强制选择；
  6. 牌群共同移动 → 各自保持历史身份；
  7. 牌池部分移动 → 移动/未移动各自恢复；
  8. 摄像头整体移动 → 不重建轨迹；
  9. 被推动后短暂完全遮挡再出现 → 轨迹连续；
  10. 用户手动修正牌重新出现 → 保留修正与标记。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong.table_memory import TableMemory  # noqa: E402
from mahjong.tiles import BASIC_TILE_NAMES  # noqa: E402

COPIES = {t: 4 for t in BASIC_TILE_NAMES}
HAND = [f"{i}万" for i in range(1, 10)] + ["1筒", "2筒", "3筒", "红中"]
TILE_W = 80.0      # 一张牌宽（px），1.2 张牌 = 96 px


def _det(tile, x, y=300, w=80, h=110, conf=0.95, **extra):
    r = {"tile": tile, "conf": conf, "box": [x, y, x + w, y + h], "zone": "对家"}
    r.update(extra)
    return r


def _mem(**kw):
    kw.setdefault("live_tracking", True)
    kw.setdefault("remove_locked_after", 3)
    kw.setdefault("lock_min_hits", 1)
    kw.setdefault("ownership", False)
    return TableMemory(COPIES, turn_order=("我", "下家", "对家", "上家"), start_player="我", **kw)


def _upd(mem, t, rows, **kw):
    kw.setdefault("hand_tiles", HAND)
    return mem.update(t, rows, **kw)


def _hist_map(mem):
    return {r["track_id"]: r for r in mem.history_rows()}


def _gone_setup(extra_rows=(), remove_after=3):
    """确认 西风@400、9万@700（+可选额外牌），再让除 9万 外的牌进 _gone。"""
    mem = _mem(remove_locked_after=remove_after)
    base = [_det("西风", 400), _det("9万", 700)] + list(extra_rows)
    for k in range(4):
        _upd(mem, 1.0 + k * 0.5, base)
    h0 = _hist_map(mem)
    # 让西风（及额外牌）进入 _gone；9万 留在 _tracks 作为局部运动锚点
    for k in range(4):
        _upd(mem, 3.5 + k * 0.5, [_det("9万", 700)])
    return mem, h0


def _shift(rows, dx, dy=0.0):
    return [dict(r, box=[r["box"][0] + dx, r["box"][1] + dy,
                         r["box"][2] + dx, r["box"][3] + dy])
            if "box" in r else dict(r) for r in rows]


# ---------------------------------------------------------------------------
# 1. 西风推动 1.2 张牌距离后恢复原 track_id
# ---------------------------------------------------------------------------

def test_01_west_pushed_1_2_tiles_recovers_original_track():
    mem, h0 = _gone_setup()
    xf0 = next(r for r in h0.values() if r["tile"] == "西风")
    tid = xf0["track_id"]
    dx = -1.2 * TILE_W
    out = _upd(mem, 5.6, [_det("9万", 700 + dx), _det("西风", 400 + dx)])
    xf = next(r for r in out if r["tile"] == "西风")
    assert xf["track_id"] == tid
    assert xf["seq"] == xf0["seq"] and xf["first_t"] == xf0["first_t"]
    assert xf["tile"] == "西风"
    hist = _hist_map(mem)
    assert sum(1 for r in hist.values() if r["tile"] == "西风") == 1
    # 旧牌复活不产生新出牌事件：seq 未新增，history 条数未增加
    assert len(hist) == len(h0)


# ---------------------------------------------------------------------------
# 2. 模糊帧四筒 conf=0.60 不覆盖西风
# ---------------------------------------------------------------------------

def test_02_blurry_4tong_conf060_never_overwrites_west():
    mem = _mem()
    for k in range(4):
        _upd(mem, 1.0 + k * 0.5, [_det("西风", 400, conf=0.95)])
    xf0 = next(r for r in mem.history_rows() if r["tile"] == "西风")
    # 低质量 + 异牌名 conf=0.60 的模糊帧
    for k in range(3):
        _upd(mem, 3.5 + k * 0.3, [_det("4筒", 400, conf=0.60, quality=0.15, sharpness=30.0)])
    rows = mem.history_rows()
    assert sum(1 for r in rows if r["track_id"] == xf0["track_id"]) == 1
    xf = next(r for r in rows if r["track_id"] == xf0["track_id"])
    assert xf["tile"] == "西风"
    assert sum(1 for r in rows if r["tile"] == "4筒") == 0


# ---------------------------------------------------------------------------
# 3. 旧牌移动同时出现真正新四筒
# ---------------------------------------------------------------------------

def test_03_old_west_moves_and_true_new_4tong_coexist():
    mem, h0 = _gone_setup()
    xf0 = next(r for r in h0.values() if r["tile"] == "西风")
    dx = -1.2 * TILE_W
    rows = [_det("9万", 700 + dx), _det("西风", 400 + dx), _det("4筒", 1100, conf=0.92)]
    for t in (5.6, 6.0):
        _upd(mem, t, rows)
    xf = next(r for r in mem.history_rows() if r["tile"] == "西风")
    four = next(r for r in mem.history_rows() if r["tile"] == "4筒")
    assert xf["track_id"] == xf0["track_id"] and xf["seq"] == xf0["seq"]
    assert four["track_id"] != xf0["track_id"] and four["seq"] > xf0["seq"]
    # 新牌召回：真新牌确实进历史；旧牌不重复
    assert len([r for r in mem.history_rows() if r["tile"] == "西风"]) == 1
    assert len([r for r in mem.history_rows() if r["tile"] == "4筒"]) == 1


# ---------------------------------------------------------------------------
# 4. 两张西风同时移动不合并
# ---------------------------------------------------------------------------

def test_04_two_west_tiles_pushed_together_not_merged():
    # 两张西风@400/@560（相距 2 张牌）+ 9万@900 作为局部运动锚点
    mem = _mem()
    base = [_det("西风", 400), _det("西风", 560), _det("9万", 900)]
    for k in range(4):
        _upd(mem, 1.0 + k * 0.5, base)
    h0 = _hist_map(mem)
    wests0 = sorted((v for v in h0.values() if v["tile"] == "西风"), key=lambda r: r["box"][0])
    assert len(wests0) == 2
    for k in range(4):
        _upd(mem, 3.5 + k * 0.5, [_det("9万", 900)])
    dx = -1.2 * TILE_W
    rows = [_det("9万", 900 + dx), _det("西风", 400 + dx), _det("西风", 560 + dx)]
    for t in (5.6, 6.0):
        _upd(mem, t, rows)
    wests1 = sorted((r for r in mem.history_rows() if r["tile"] == "西风"), key=lambda r: r["box"][0])
    assert len(wests1) == 2
    assert sorted(r["track_id"] for r in wests1) == sorted(r["track_id"] for r in wests0)
    assert sorted(r["seq"] for r in wests1) == sorted(r["seq"] for r in wests0)


# ---------------------------------------------------------------------------
# 5. 多个历史轨迹竞争同一个新框
# ---------------------------------------------------------------------------

def test_05_competing_history_tracks_go_pending_not_forced():
    mem, h0 = _gone_setup(extra_rows=[_det("西风", 480)])
    tids = [r["track_id"] for r in h0.values() if r["tile"] == "西风"]
    assert len(tids) == 2
    #  detections 位于两条西风旧位置正中间（440），且无局部运动证据（9万 不动）
    out = _upd(mem, 5.6, [_det("9万", 700), _det("西风", 440)])
    chosen = [r for r in out if r["track_id"] in tids]
    assert not chosen, "有歧义时不能强制选某一条旧轨迹"
    pend = [t for t in mem._tracks.values() if t.pending_association]
    assert pend and set(tids).issubset(set(pend[0].assoc_candidates)) or (pend and pend[0].assoc_candidates)


# ---------------------------------------------------------------------------
# 6. 牌群共同移动
# ---------------------------------------------------------------------------

def test_06_group_shift_keeps_each_track_identity():
    # 4 张确认牌：西风@400、9万@700、发财@1000（三张旧牌将进 _gone），1条@1300 留作局部运动锚点
    mem = _mem()
    base = [_det("西风", 400), _det("9万", 700), _det("发财", 1000), _det("1条", 1300)]
    for k in range(4):
        _upd(mem, 1.0 + k * 0.5, base)
    h0 = _hist_map(mem)
    old_ids = {v["tile"]: v["track_id"] for v in h0.values() if v["tile"] in ("西风", "9万", "发财")}
    for k in range(4):
        _upd(mem, 3.5 + k * 0.5, [_det("1条", 1300)])
    assert len([t for t in mem._gone if t.track_id in old_ids.values()]) == 3
    dx = -1.2 * TILE_W
    rows = [_det("1条", 1300 + dx), _det("西风", 400 + dx),
            _det("9万", 700 + dx), _det("发财", 1000 + dx)]
    for t in (6.2, 6.6):
        _upd(mem, t, rows)
    hist = mem.history_rows()
    for tile in ("西风", "9万", "发财"):
        got = [r for r in hist if r["tile"] == tile]
        assert len(got) == 1, f"{tile} 应恰好 1 条历史，实得 {len(got)}"
        assert got[0]["track_id"] == old_ids[tile]
    assert len(hist) == 4  # 3 张旧牌 + 1 张锚点牌


# ---------------------------------------------------------------------------
# 7. 牌池部分移动
# ---------------------------------------------------------------------------

def test_07_partial_pool_shift():
    mem, h0 = _gone_setup(extra_rows=[_det("发财", 1000)])
    old_ids = {v["tile"]: v["track_id"] for v in h0.values() if v["tile"] in ("西风", "9万", "发财")}
    dx = -1.2 * TILE_W
    # 西风、9万 随局部推动移位；发财 停在原处
    rows = [_det("9万", 700 + dx), _det("西风", 400 + dx), _det("发财", 1000)]
    for t in (5.6, 6.0):
        _upd(mem, t, rows)
    hist = mem.history_rows()
    for tile in ("西风", "9万", "发财"):
        got = [r for r in hist if r["tile"] == tile]
        assert len(got) == 1 and got[0]["track_id"] == old_ids[tile]
    assert len(hist) == 3


# ---------------------------------------------------------------------------
# 8. 摄像头整体移动
# ---------------------------------------------------------------------------

def test_08_camera_global_pan_does_not_regenerate_tracks():
    mem = _mem()
    for k in range(4):
        _upd(mem, 1.0 + k * 0.5, [_det("西风", 400), _det("9万", 700), _det("发财", 1000)])
    h0 = _hist_map(mem)
    assert len(h0) == 3
    # 摄像头整体平移：motion 把所有已有轨迹按相同向量 warp，检测框也整体平移
    pan = [[1.0, 0.0, -96.0], [0.0, 1.0, -20.0], [0.0, 0.0, 1.0]]
    rows = [_det("西风", 400 - 96, 300 - 20), _det("9万", 700 - 96, 300 - 20),
            _det("发财", 1000 - 96, 300 - 20)]
    for t in (3.5, 4.0, 4.5):
        _upd(mem, t, rows, motion=pan)
    h1 = _hist_map(mem)
    assert set(h1) == set(h0), "摄像头整体移动不应新建/丢失 track_id"
    assert len(h1) == 3
    assert all(h1[tid]["seq"] == h0[tid]["seq"] and h1[tid]["first_t"] == h0[tid]["first_t"]
               for tid in h0)


# ---------------------------------------------------------------------------
# 9. 被推动后短暂完全遮挡再出现
# ---------------------------------------------------------------------------

def test_09_pushed_then_brief_full_occlusion_then_reappear():
    mem = _mem(remove_locked_after=10)
    for k in range(4):
        _upd(mem, 1.0 + k * 0.5, [_det("西风", 400), _det("9万", 700)])
    xf0 = next(r for r in mem.history_rows() if r["tile"] == "西风")
    dx = -1.2 * TILE_W
    # 推动一帧 + 3 帧完全遮挡 + 原位重现
    _upd(mem, 3.5, [_det("9万", 700 + dx), _det("西风", 400 + dx)])
    for k in range(3):
        _upd(mem, 4.0 + k * 0.3, [])
    out = _upd(mem, 5.0, [_det("9万", 700 + dx), _det("西风", 400 + dx)])
    xf = next(r for r in out if r["tile"] == "西风")
    assert xf["track_id"] == xf0["track_id"]
    assert len([r for r in mem.history_rows() if r["tile"] == "西风"]) == 1


# ---------------------------------------------------------------------------
# 10. 用户手动修正牌重新出现后仍保留修正
# ---------------------------------------------------------------------------

def test_10_user_corrected_tile_keeps_correction_on_reappearance():
    mem, h0 = _gone_setup()
    xf0 = next(r for r in h0.values() if r["tile"] == "西风")
    tid = xf0["track_id"]
    tr = next(t for t in mem._gone if t.track_id == tid)
    tr.label = "9筒"
    tr.user_fixed = True
    tr.mark_key = "mk-user-1"
    _upd(mem, 5.6, [_det("9万", 700), _det("西风", 400, conf=0.95)])
    got = mem._tracks.get(tid)
    assert got is not None and got.label == "9筒" and got.user_fixed is True
    assert got.mark_key == "mk-user-1"
    assert got.seq == xf0["seq"] and got.first_t == xf0["first_t"]
