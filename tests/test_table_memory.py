# -*- coding: utf-8 -*-
"""牌桌记忆（增量识别 / 跟踪 / 轮转归属 / 规则纠错）测试。"""
import numpy as np
import pytest

from mahjong.learning import (
    apply_corrections_to_auto,
    lookup_track_fix,
    record_table_correction,
)
from mahjong.table_memory import HandStabilizer, TableMemory, estimate_motion, _small_gray, warp_box
from mahjong.tiles import BASIC_TILE_NAMES

COPIES = {tile: 4 for tile in BASIC_TILE_NAMES}


def _det(tile, x, y=300, w=80, h=110, zone="对家", conf=0.9):
    return {"tile": tile, "conf": conf, "box": [x, y, x + w, y + h], "zone": zone}


def _mem(**kwargs):
    kwargs.setdefault("turn_order", ("我", "下家", "对家", "上家"))
    kwargs.setdefault("start_player", "我")
    return TableMemory(COPIES, **kwargs)


def test_turn_attribution_rotates_from_dealer():
    mem = _mem()
    boxes = [100, 300, 500, 700, 900]
    tiles = ["5万", "6条", "3筒", "9万", "东风"]
    expected = ["我", "下家", "对家", "上家", "我"]
    rows = []
    for i in range(5):
        rows.append(_det(tiles[i], boxes[i], zone="对家"))  # 故意给错区域，验证按轮转推断
        out = mem.update(float(i + 1), rows)
        newest = [r for r in out if r["seq"] == i + 1][0]
        assert newest["zone"] == expected[i]
        assert newest["zone_source"] == "turn"
    assert mem.summary()["next_player"] == "下家"


def test_locked_track_is_not_relabelled_or_reassigned():
    mem = _mem()
    mem.update(1.0, [_det("5万", 100, conf=0.9)])
    out = mem.update(2.0, [_det("5万", 100, conf=0.9)])
    assert out[0]["locked"] is True and out[0]["tile"] == "5万"
    zone_before = out[0]["zone"]
    # 后续帧模型改口成 6万、区域也变成下家：已锁定的牌名和归属都不能再变
    for i in range(3):
        out = mem.update(3.0 + i, [_det("6万", 100, zone="下家", conf=0.95)])
        assert out[0]["tile"] == "5万"
        assert out[0]["zone"] == zone_before
        assert out[0]["track_id"] == 1
        assert len(out) == 1


def test_occlusion_keeps_track_and_no_duplicate_on_return():
    mem = _mem()
    mem.update(1.0, [_det("3条", 100)])
    out = mem.update(2.0, [_det("3条", 100)])
    assert out[0]["tile"] == "3条" and out[0]["locked"] is True
    tid = out[0]["track_id"]
    # 被手挡住：漏检 1 帧仍显示；连续 2 帧算遮挡不显示，但记忆还在（记牌仍计入）
    assert len(mem.update(3.0, [])) == 1
    assert mem.update(4.0, []) == []
    assert "3条" in mem.counted_tiles()
    # 重新出现：恢复原轨迹，不新建
    out = mem.update(5.0, [_det("3条", 100)])
    assert len(out) == 1 and out[0]["track_id"] == tid and out[0]["tile"] == "3条"
    assert len([r for r in mem.rows()]) == 1


def test_baseline_multiple_new_tiles_does_not_advance_turn():
    mem = _mem()
    out = mem.update(1.0, [
        _det("1万", 100, zone="下家"),
        _det("2万", 300, zone="对家"),
        _det("3万", 500, zone="上家"),
    ])
    assert {r["tile"]: r["zone"] for r in out} == {"1万": "下家", "2万": "对家", "3万": "上家"}
    assert all(r["zone_source"] == "det" for r in out)
    # 之后单独出现的新牌从庄家（我）开始轮转
    out2 = mem.update(2.0, [
        _det("1万", 100, zone="下家"),
        _det("2万", 300, zone="对家"),
        _det("3万", 500, zone="上家"),
        _det("4万", 700, zone="对家"),
    ])
    new_row = [r for r in out2 if r["tile"] == "4万"][0]
    assert new_row["zone"] == "我" and new_row["zone_source"] == "turn"


def test_hand_discard_labels_newest_track_as_me():
    mem = _mem()
    mem.update(1.0, [_det("7条", 100, zone="对家")])
    out = mem.update(2.0, [
        _det("7条", 100, zone="对家"),
        _det("3筒", 300, zone="对家"),
    ], hand_discard="9万")
    newest = [r for r in out if r["seq"] == 2][0]
    assert newest["tile"] == "9万"
    assert newest["zone"] == "我"
    assert newest["source"] == "hand"
    assert mem.summary()["next_player"] == "下家"


def test_fallback_lock_stops_label_flicker():
    mem = _mem()
    # 模型对同一张牌反复改口（5万/6万 交替）：前 3 帧未锁，第 4 帧按最高票锁定后不再变化
    for i in range(4):
        out = mem.update(1.0 + i, [_det("5万" if i % 2 == 0 else "6万", 100, conf=0.5)])
    assert out[0]["locked"] is True
    locked_tile = out[0]["tile"]
    for i in range(3):
        out = mem.update(5.0 + i, [_det("6万" if locked_tile == "5万" else "5万", 100, conf=0.9)])
        assert out[0]["tile"] == locked_tile


def test_false_positive_rolls_back_turn_order():
    mem = _mem()
    out = mem.update(1.0, [_det("1万", 100)])  # 只出现一帧的误检，按轮转先占“我”
    assert out[0]["zone"] == "我"
    mem.update(2.0, [])  # 下一帧消失：TENTATIVE 被丢弃，轮转回退
    assert mem.summary()["next_player"] == "我"
    out = mem.update(3.0, [_det("2万", 300)])
    assert out[0]["zone"] == "我" and out[0]["zone_source"] == "turn"


def test_copies_rule_relabels_weakest_track():
    mem = _mem()
    rows_t1 = [_det("5万", 100, conf=0.5)] + [_det("5万", 300 + 200 * i, conf=1.0) for i in range(4)]
    mem.update(1.0, rows_t1)
    rows_t2 = [_det("6万", 100, conf=0.5)] + [_det("5万", 300 + 200 * i, conf=1.0) for i in range(4)]
    out = mem.update(2.0, rows_t2)
    fixed = [r for r in out if r["tile"] == "6万"]
    assert len(fixed) == 1
    assert fixed[0]["source"] == "rule"
    assert mem.fixes and "5万" in mem.fixes[-1]["reason"]
    # 其余四张 5万 保持
    assert sum(1 for r in out if r["tile"] == "5万") == 4


def test_estimate_motion_returns_original_coordinates():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(7)
    base = np.zeros((720, 1280, 3), dtype=np.uint8)
    # 画一张有丰富角点的纹理图（随机圆 + 方块 + 文字）
    for _ in range(160):
        x, y = int(rng.integers(0, 1280)), int(rng.integers(0, 720))
        color = tuple(int(v) for v in rng.integers(80, 255, 3))
        cv2.circle(base, (x, y), int(rng.integers(4, 14)), color, -1)
    for x in range(0, 1280, 160):
        cv2.line(base, (x, 0), (x, 720), (200, 200, 200), 1)
    cv2.putText(base, "MAHJONG 123", (400, 400), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3)
    dx, dy = 36, 18
    shifted = np.roll(np.roll(base, dx, axis=1), dy, axis=0)
    g1 = _small_gray(base, 640)
    g2 = _small_gray(shifted, 640)
    motion = estimate_motion(g1, g2, orig_size=(1280, 720))
    assert motion is not None and motion.shape == (3, 3)
    moved = warp_box([400, 300, 480, 410], motion)
    assert moved is not None
    cx0, cy0 = (400 + 480) / 2.0, (300 + 410) / 2.0
    cx1, cy1 = (moved[0] + moved[2]) / 2.0, (moved[1] + moved[3]) / 2.0
    assert abs((cx1 - cx0) - dx) < 12
    assert abs((cy1 - cy0) - dy) < 12


def test_hand_stabilizer_holds_occlusion_and_reports_discard():
    stab = HandStabilizer()
    out = stab.update(1.0, ["1万", "2万", "3万", "4万"])
    assert out["tiles"] == ["1万", "2万", "3万", "4万"] and not out["held"]
    # 变短只出现一帧：先保留（可能是手指遮挡）
    held = stab.update(2.0, ["1万", "2万", "3万"])
    assert held["held"] is True and held["tiles"] == ["1万", "2万", "3万", "4万"]
    # 连续两帧一致：确认打出 4万
    changed = stab.update(3.0, ["1万", "2万", "3万"])
    assert changed["removed"] == ["4万"] and changed["held"] is False
    # 变长立即接受（摸牌）
    grown = stab.update(4.0, ["1万", "2万", "3万", "5万"])
    assert grown["added"] == ["5万"] and not grown["held"]


def test_confirm_persists_on_track_and_revert_restores():
    mem = _mem()
    mem.update(1.0, [_det("5万", 100, conf=0.9)])
    out = mem.update(2.0, [_det("5万", 100, conf=0.9)])
    tid = out[0]["track_id"]
    info = mem.confirm(tid, tile="东风", zone="上家")
    assert info is not None and info["tile"] == "东风" and info["zone"] == "上家"
    track = mem.get(tid)
    track.fix_id = 77
    # 后续帧模型继续给错牌名/错归属：用户纠正后的轨迹不再被改
    for i in range(4):
        out = mem.update(3.0 + i, [_det("6万", 100, zone="下家", conf=0.95)])
        assert out[0]["tile"] == "东风" and out[0]["zone"] == "上家"
        assert out[0]["corrected"] is True and out[0]["correction_id"] == 77
    # 撤销纠正：恢复为自动识别
    assert mem.revert(77) == 1
    assert mem.get(tid).user_fixed is False
    assert mem.get(tid).label is None


def test_memory_lookup_fix_applies_to_one_track_only():
    calls = []

    def lookup(first_t, box):
        calls.append((first_t, box))
        return {"id": 42, "tile": "东风", "zone": "上家"}

    mem = _mem(memory_lookup=lookup)
    out = mem.update(1.0, [_det("1万", 100), _det("2万", 300)])
    assert len(out) == 2
    restored = [r for r in out if r["user"]]
    assert len(restored) == 1 and restored[0]["tile"] == "东风" and restored[0]["zone"] == "上家"
    assert restored[0]["correction_id"] == 42


def test_lookup_track_fix_rejects_far_time(tmp_path):
    np = pytest.importorskip("numpy")
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    video = tmp_path / "v.mp4"
    ldir = tmp_path / "learning"
    box = [100, 100, 180, 220]
    saved = record_table_correction(
        video, 58.0,
        [{"box": box, "predicted": "2万", "prev_zone": "对家", "tile": "西风", "zone": "下家", "delete": False}],
        frame=frame, learning_dir=ldir,
    )
    assert lookup_track_fix(video, 58.5, box, learning_dir=ldir) is not None
    # 35 秒后同位置出现的另一张牌不能套用这条纠正
    assert lookup_track_fix(video, 93.0, box, learning_dir=ldir) is None
    assert saved["ids"]


def test_box_in_known_matches_locked_tiles_only():
    from mahjong.vision_auto import _box_in_known

    known = [[100, 100, 180, 220], [400, 100, 480, 220]]
    assert _box_in_known([104, 102, 182, 222], known) is True
    assert _box_in_known([300, 100, 380, 220], known) is False
    assert _box_in_known([700, 100, 780, 220], known) is False


def test_record_and_lookup_track_fix_and_include_table_flag(tmp_path):
    np = pytest.importorskip("numpy")
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    video = tmp_path / "v.mp4"
    ldir = tmp_path / "learning"
    box = [100, 100, 180, 220]
    saved = record_table_correction(
        video, 10.0,
        [{"box": box, "predicted": "5万", "prev_zone": "我", "tile": "6万", "zone": "我", "delete": False}],
        frame=frame, learning_dir=ldir,
    )
    assert saved["saved"] == 1 and len(saved["ids"]) == 1
    found = lookup_track_fix(video, 10.0, box, learning_dir=ldir)
    assert found is not None
    assert found["id"] == saved["ids"][0] and found["tile"] == "6万" and found["hide"] is False

    auto = {
        "t": 10.0, "table": [{"tile": "5万", "zone": "我", "box": box, "conf": 0.8}],
        "table_by_zone": {"我": ["5万"]}, "hand": [], "hand_tiles": [],
    }
    out_without, _ = apply_corrections_to_auto(video, 10.0, auto, learning_dir=ldir, include_table=False)
    assert out_without["table"][0]["tile"] == "5万"
    out_with, _ = apply_corrections_to_auto(video, 10.0, auto, learning_dir=ldir)
    assert out_with["table"][0]["tile"] == "6万"


def test_settle_freezes_box_and_ignores_jitter():
    """落定即锁定：连续稳定 6 帧后冻结位置，检测抖动不再改写框和牌名。"""
    mem = _mem()
    mem.update(1.0, [_det("5万", 100, conf=0.9)])
    out = mem.update(2.0, [_det("5万", 100, conf=0.9)])
    assert out[0]["locked"] is True and out[0]["settled"] is False
    for i in range(6):
        out = mem.update(3.0 + i, [_det("5万", 100, conf=0.9)])
    assert out[0]["settled"] is True
    frozen = list(out[0]["box"])
    # 之后检测抖动 ±6px（< 0.25 张牌宽）不改写框，牌名保持
    for i, dx in enumerate((6, -5, 4, -6, 3)):
        out = mem.update(10.0 + i, [_det("5万", 100 + dx, conf=0.9)])
        assert out[0]["tile"] == "5万" and out[0]["locked"] is True
        assert out[0]["box"] == frozen


def test_settled_track_unlocks_when_pushed_and_reidentifies():
    """落定后被顶走（连续 3 帧位移 > 0.7 张牌）才解锁重识别；单帧抖动不解锁。"""
    mem = _mem()
    mem.update(1.0, [_det("5万", 100, conf=0.9)])
    mem.update(2.0, [_det("5万", 100, conf=0.9)])
    for i in range(6):
        out = mem.update(3.0 + i, [_det("5万", 100, conf=0.9)])
    assert out[0]["settled"] is True
    # 单帧大位移：不解锁
    out = mem.update(9.5, [_det("6万", 160, conf=0.9)])
    assert out[0]["tile"] == "5万" and out[0]["settled"] is True
    # 回到原位：位移计数清零
    out = mem.update(9.8, [_det("5万", 100, conf=0.9)])
    assert out[0]["tile"] == "5万" and out[0]["settled"] is True
    # 被顶走 60px（0.75 张牌宽，仍在匹配门限 0.8 内）连续 3 帧：解锁，牌名清空等待重新识别
    for i in range(3):
        out = mem.update(10.0 + i, [_det("6万", 160, conf=0.9)])
    assert out[0]["tile"] == "?" and out[0]["locked"] is False
    assert any("位置大幅移动" in f["reason"] for f in mem.fixes)
    # 新位置连续两帧 6万：重新锁定为新牌名
    mem.update(13.0, [_det("6万", 160, conf=0.9)])
    out = mem.update(14.0, [_det("6万", 160, conf=0.9)])
    assert out[0]["tile"] == "6万" and out[0]["locked"] is True


def test_settle_freezes_box_and_ignores_jitter():
    """落定即锁定：连续稳定 6 帧后冻结位置，检测抖动不再改写框和牌名。"""
    mem = _mem()
    mem.update(1.0, [_det("5万", 100, conf=0.9)])
    out = mem.update(2.0, [_det("5万", 100, conf=0.9)])
    assert out[0]["locked"] is True and out[0]["settled"] is False
    for i in range(6):
        out = mem.update(3.0 + i, [_det("5万", 100, conf=0.9)])
    assert out[0]["settled"] is True
    frozen = list(out[0]["box"])
    # 之后检测抖动 ±6px（< 0.25 张牌宽）不改写框，牌名保持
    for i, dx in enumerate((6, -5, 4, -6, 3)):
        out = mem.update(10.0 + i, [_det("5万", 100 + dx, conf=0.9)])
        assert out[0]["tile"] == "5万" and out[0]["locked"] is True
        assert out[0]["box"] == frozen


def test_settled_track_unlocks_when_pushed_and_reidentifies():
    """落定后被顶走（连续 3 帧位移 > 0.7 张牌）才解锁重识别；单帧抖动不解锁。"""
    mem = _mem()
    mem.update(1.0, [_det("5万", 100, conf=0.9)])
    mem.update(2.0, [_det("5万", 100, conf=0.9)])
    for i in range(6):
        out = mem.update(3.0 + i, [_det("5万", 100, conf=0.9)])
    assert out[0]["settled"] is True
    # 单帧大位移：不解锁
    out = mem.update(9.5, [_det("6万", 160, conf=0.9)])
    assert out[0]["tile"] == "5万" and out[0]["settled"] is True
    # 回到原位：位移计数清零
    out = mem.update(9.8, [_det("5万", 100, conf=0.9)])
    assert out[0]["tile"] == "5万" and out[0]["settled"] is True
    # 被顶走 60px（0.75 张牌宽，仍在匹配门限 0.8 内）连续 3 帧：解锁，牌名清空等待重新识别
    for i in range(3):
        out = mem.update(10.0 + i, [_det("6万", 160, conf=0.9)])
    assert out[0]["tile"] == "?" and out[0]["locked"] is False
    assert any("位置大幅移动" in f["reason"] for f in mem.fixes)
    # 新位置连续两帧 6万：重新锁定为新牌名
    mem.update(13.0, [_det("6万", 160, conf=0.9)])
    out = mem.update(14.0, [_det("6万", 160, conf=0.9)])
    assert out[0]["tile"] == "6万" and out[0]["locked"] is True
