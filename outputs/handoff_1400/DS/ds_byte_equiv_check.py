# -*- coding: utf-8 -*-
"""DS 修复轮：默认关逐字节等价证据生成器。

方法：同一组输入序列（含 F1-F6 全部触发路径 + 常规牌局流），
分别用 (a) HEAD 基线 table_memory（git show 导出的快照模块）与
(b) 当前工作区模块（全部新开关默认关）构造 TableMemory 重放，
对比 update 返回值、tracks/melds/fixes/transfers 全量状态逐一相等。
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.pop("MAHJONG_HAND_HINT_KEEP_FIRST", None)
os.environ.pop("MAHJONG_HAND_HINT_LOWER_BOUND", None)
os.environ.pop("MAHJONG_HAND_HINT_PREDEAL_NO_CONSUME", None)
os.environ.pop("MAHJONG_HAND_HINT_LABEL_MATCH_CLEAR", None)
os.environ.pop("MAHJONG_HAND_V2_MANUAL_RESET", None)

_B0 = [300.0, 300.0, 380.0, 350.0]
_B1 = [420.0, 300.0, 500.0, 350.0]
_B2 = [540.0, 300.0, 620.0, 350.0]
_B3 = [660.0, 300.0, 740.0, 350.0]
_HAND13 = ["1万"] * 13
_HAND12 = ["1万"] * 12


def _det(box, tile, conf=0.95, det_id="d"):
    return {"box": list(box), "tile": tile, "conf": conf, "det_conf": conf,
            "cls_tile": tile, "cls_conf": conf, "det_tile": tile, "cls_skipped": False,
            "det_id": det_id, "zone": "我"}


def scenario(mem_cls, tile_names):
    """覆盖 F1-F6 触发路径 + 常规流的复合剧本。"""
    mem = mem_cls({str(t): 4 for t in tile_names},
                  turn_order=("我", "下家", "对家", "上家"), start_player="我",
                  lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
                  quality_weighting=True, live_turn_recovery=True, turn_recover_streak=2,
                  occlude_after=4, live_meld_turn=True, live_ambiguity_pass=True,
                  live_flag_release_hits=3, origin_strong_conf=0.80, origin_weak_mode=True,
                  live_recovery_require_anchor=True, live_rotation_counting=True,
                  live_tracking=True, assoc_margin=0.20, row_box_mode="current",
                  ownership=True)
    out = []
    # F1 路径：claim_grace deferred 旧轨迹 + 未来 hint（负时间差）
    for i in range(4):
        out.append(mem.update(10.0 + i * 0.5, [_det(_B0, "西风", det_id="d0")], fast=False))
    mem._hand_hint = ("2万", 44.0)   # 模拟未来 hint
    out.append(mem.update(11.0, [_det(_B0, "西风", det_id="d0")], fast=False))
    mem._hand_hint = None
    # 发牌帧（F2 路径）：旧物 + 首次手牌 13 张 + 同帧 discard
    for i in range(2):
        out.append(mem.update(20.0 + i * 0.5, [_det(_B0, "西风", det_id="d0")],
                              fast=False, hand_tiles=()))
    out.append(mem.update(21.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
                          fast=False, hand_tiles=_HAND13, hand_discard="1万"))
    out.append(mem.update(21.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
                          fast=False, hand_tiles=_HAND13))
    # F4 路径：连续两帧 discard
    out.append(mem.update(24.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                                 _det(_B2, "2万", det_id="d2")],
                          fast=False, hand_tiles=_HAND12, hand_discard="2万"))
    out.append(mem.update(24.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                                 _det(_B2, "2万", det_id="d2"), _det(_B3, "3万", det_id="d3")],
                          fast=False, hand_tiles=["1万"] * 11, hand_discard="3万"))
    out.append(mem.update(25.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                                 _det(_B2, "2万", det_id="d2"), _det(_B3, "3万", det_id="d3")],
                          fast=False, hand_tiles=["1万"] * 11))
    # F5 路径：turn_certain + hint 压制
    mem._turn_certain = True
    mem._next_turn = "下家"
    mem._last_player = "我"
    out.append(mem.update(28.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
                          fast=False, hand_tiles=["1万"] * 11, hand_discard="1万"))
    out.append(mem.update(28.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
                          fast=False, hand_tiles=["1万"] * 11))
    # F6 路径：meld override + hint 同帧
    mem._set_meld_override("对家")
    out.append(mem.update(32.0, [_det(_B0, "西风", det_id="d0"), _det(_B2, "2万", det_id="d2")],
                          fast=False, hand_tiles=["1万"] * 11, hand_discard="2万"))
    out.append(mem.update(32.5, [_det(_B0, "西风", det_id="d0"), _det(_B2, "2万", det_id="d2")],
                          fast=False, hand_tiles=["1万"] * 11))
    # 常规轮转流
    for i, (bx, tl) in enumerate([(_B1, "4万"), (_B2, "5万"), (_B3, "6万")]):
        out.append(mem.update(36.0 + i * 2.0, [_det(_B0, "西风", det_id="d0"), _det(bx, tl, det_id="d%d" % (i + 1))],
                              fast=False, hand_tiles=["1万"] * 11))
    # 状态快照（tracks/melds/fixes/transfers 全量）
    state = {
        "rows": [[str(x) for x in r] for r in mem.rows()],
        "tracks": [
            {k: getattr(tr, k) for k in
             ("track_id", "seq", "zone", "zone_source", "zone_uncertain", "zone_conf",
              "label", "label_source", "ev_hand", "ev_claim", "ev_origin", "owner_locked",
              "conflict", "decided", "predeal", "turn_counted", "first_t", "confirm_t")}
            for tr in sorted(mem._tracks.values(), key=lambda x: x.track_id)
        ],
        "melds": [dict(m) for m in mem.melds],
        "fixes": [dict(f) for f in mem.fixes],
        "transfers": [dict(x) for x in mem.transfers],
        "turn_certain": mem._turn_certain,
        "next_turn": mem._next_turn,
        "last_player": mem._last_player,
        "anchored": mem._anchored,
        "hand_hint": repr(mem._hand_hint),
    }
    return out, state


def load_head_module():
    """从 git HEAD 导出 table_memory.py 到临时包内文件，作为独立模块加载。"""
    src = subprocess.run(["git", "show", "HEAD:mahjong/table_memory.py"],
                         capture_output=True, check=True).stdout
    # HEAD 的 table_memory.py 相对导入 mahjong 包内模块——放临时文件到 mahjong/ 下加载最稳，
    # 跑完删除。模块名用 _ds_head_table_memory 避免与真 mahjong.table_memory 冲突。
    tmp = os.path.join(ROOT, "mahjong", "_ds_head_table_memory_tmp.py")
    with open(tmp, "wb") as f:
        f.write(src)
    try:
        if "mahjong._ds_head_table_memory_tmp" in sys.modules:
            del sys.modules["mahjong._ds_head_table_memory_tmp"]
        mod = __import__("mahjong._ds_head_table_memory_tmp", fromlist=["TableMemory"])
    finally:
        pass
    return mod


def main():
    import mahjong.table_memory as cur_tm
    from mahjong.tiles import BASIC_TILE_NAMES
    head_mod = load_head_module()
    head_cls = getattr(head_mod, "TableMemory")
    cur_cls = cur_tm.TableMemory

    out_head, st_head = scenario(head_cls, BASIC_TILE_NAMES)
    out_cur, st_cur = scenario(cur_cls, BASIC_TILE_NAMES)

    equal = (out_head == out_cur) and (st_head == st_cur)
    report = {
        "default_off_byte_equivalence": equal,
        "update_outputs_equal": out_head == out_cur,
        "state_equal": st_head == st_cur,
        "n_update_calls": len(out_head),
        "base_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                      capture_output=True, text=True).stdout.strip(),
    }
    if not equal:
        # 首个差异定位
        for i, (a, b) in enumerate(zip(out_head, out_cur)):
            if a != b:
                report["first_diff_update_idx"] = i
                report["first_diff_head"] = str(a)[:300]
                report["first_diff_cur"] = str(b)[:300]
                break
        for k in st_head:
            if st_head[k] != st_cur.get(k):
                report["state_diff_key"] = k
                report["state_head"] = str(st_head[k])[:400]
                report["state_cur"] = str(st_cur.get(k))[:400]
                break
    with open(os.path.join(os.path.dirname(__file__), "ds_default_off_byte_equiv.json"),
              "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    # 清理临时快照模块文件
    tmp = os.path.join(ROOT, "mahjong", "_ds_head_table_memory_tmp.py")
    try:
        os.remove(tmp)
        pyc = tmp + "c"
        if os.path.exists(pyc):
            os.remove(pyc)
    except OSError:
        pass
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if equal else 1


if __name__ == "__main__":
    sys.exit(main())
