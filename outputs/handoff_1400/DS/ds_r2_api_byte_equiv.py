# -*- coding: utf-8 -*-
"""DS 修复轮 R2：默认关逐字节等价——API payload 面（res 序列化 JSON 字节对比）。

扩版 v2（一轮 ds_byte_equiv_check.py 只比 TableMemory 内部状态；本版补 API 面）：
对同一输入剧本（覆盖 F1-F6 全部触发路径），分别用 HEAD 基线模块与工作区模块
（全开关默认关）跑 live_server._run 的 API 输出构造链路等价物，对
res["table"] / res["table_by_zone"] / res["table_tracks"] / memory.rows() /
memory.history_rows() / memory.summary() / melds / transfers / fixes
做 json.dumps(..., ensure_ascii=False, sort_keys=True) 字节级对比。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for k in ("MAHJONG_HAND_HINT_KEEP_FIRST", "MAHJONG_HAND_HINT_LOWER_BOUND",
          "MAHJONG_HAND_HINT_PREDEAL_NO_CONSUME", "MAHJONG_HAND_HINT_LABEL_MATCH_CLEAR",
          "MAHJONG_HAND_V2_MANUAL_RESET"):
    os.environ.pop(k, None)

_B0 = [300.0, 300.0, 380.0, 350.0]
_B1 = [420.0, 300.0, 500.0, 350.0]
_B2 = [540.0, 300.0, 620.0, 350.0]
_B3 = [660.0, 300.0, 740.0, 350.0]
_HAND13 = ["1万"] * 13


def _det(box, tile, conf=0.95, det_id="d"):
    return {"box": list(box), "tile": tile, "conf": conf, "det_conf": conf,
            "cls_tile": tile, "cls_conf": conf, "det_tile": tile, "cls_skipped": False,
            "det_id": det_id, "zone": "我"}


def _mk_mem(mod):
    return mod.TableMemory(
        {"1万": 4, "2万": 4, "3万": 4, "4万": 4, "5万": 4, "6万": 4,
         "西风": 4, "红中": 4},
        turn_order=("我", "下家", "对家", "上家"), start_player="我",
        lock_min_hits=2, fast_weight=0.25, allow_stable_refresh=True,
        quality_weighting=True, live_turn_recovery=True, turn_recover_streak=2,
        occlude_after=4, live_meld_turn=True, live_ambiguity_pass=True,
        live_flag_release_hits=3, origin_strong_conf=0.80, origin_weak_mode=True,
        live_recovery_require_anchor=True, live_rotation_counting=True,
        live_tracking=True, assoc_margin=0.20, row_box_mode="current",
        ownership=True)


def api_payload_of(mem) -> dict:
    """live_server._run 的 API 输出面等价物：res 序列化前的 table 相关字段。"""
    res = {}
    tracked = mem.rows()
    # live_server.py:1122-1148 的 visible/by_zone 过滤链（API res["table"] 面）
    _tent_min = 0.30
    visible = [r for r in tracked if r.get("tile") != "?"
               and (not r.get("tentative") or float(r.get("det_conf") or 0.0) >= _tent_min)]
    by_zone: dict[str, list] = {}
    for r in visible:
        if r.get("meld") or r.get("claimed"):
            continue
        by_zone.setdefault(str(r.get("zone") or "?"), []).append(str(r.get("tile") or ""))
    res["table"] = visible
    res["table_by_zone"] = by_zone
    res["table_tracks"] = tracked   # live_server.py:1227
    # 历史牌河面（:1151-1158）
    try:
        hist = mem.history_rows()
    except AttributeError:
        hist = None
    res["table_history"] = hist
    res["summary"] = mem.summary()
    res["melds"] = list(getattr(mem, "melds", []))
    res["transfers"] = list(getattr(mem, "transfers", []))
    res["fixes"] = list(getattr(mem, "fixes", []))
    return res


def scenario(mem) -> None:
    """覆盖 F1-F6 全部触发路径的 update 剧本。"""
    # 常规帧建立基线
    for i in range(4):
        mem.update(10.0 + i * 0.5, [_det(_B0, "西风", det_id="d0")], fast=False)
    # F1：模拟未来 hint + 更早轨迹 confirm（负时间差）
    mem._hand_hint = ("2万", 44.0)
    mem.update(11.0, [_det(_B0, "西风", det_id="d0")], fast=False)
    mem._hand_hint = None
    # F2：发牌前旧物 + 发牌帧同帧 discard
    for i in range(2):
        mem.update(20.0 + i * 0.5, [_det(_B0, "西风", det_id="d0")],
                   fast=False, hand_tiles=())
    mem.update(21.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13, hand_discard="1万")
    mem.update(21.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=_HAND13)
    # F4：连续两帧 discard
    mem.update(24.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                      _det(_B2, "2万", det_id="d2")],
               fast=False, hand_tiles=["1万"] * 12, hand_discard="2万")
    mem.update(24.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                      _det(_B2, "2万", det_id="d2"), _det(_B3, "3万", det_id="d3")],
               fast=False, hand_tiles=["1万"] * 11, hand_discard="3万")
    mem.update(25.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1"),
                      _det(_B2, "2万", det_id="d2"), _det(_B3, "3万", det_id="d3")],
               fast=False, hand_tiles=["1万"] * 11)
    # F5：turn_certain + hint 压制
    mem._turn_certain = True
    mem._next_turn = "下家"
    mem._last_player = "我"
    mem.update(28.0, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=["1万"] * 11, hand_discard="1万")
    mem.update(28.5, [_det(_B0, "西风", det_id="d0"), _det(_B1, "1万", det_id="d1")],
               fast=False, hand_tiles=["1万"] * 11)
    # F6：meld override + hint 同帧
    mem._set_meld_override("对家")
    mem.update(32.0, [_det(_B0, "西风", det_id="d0"), _det(_B2, "2万", det_id="d2")],
               fast=False, hand_tiles=["1万"] * 11, hand_discard="2万")
    mem.update(32.5, [_det(_B0, "西风", det_id="d0"), _det(_B2, "2万", det_id="d2")],
               fast=False, hand_tiles=["1万"] * 11)
    # 常规轮转收尾
    for i, (bx, tl) in enumerate([(_B1, "4万"), (_B2, "5万"), (_B3, "6万")]):
        mem.update(36.0 + i * 2.0,
                   [_det(_B0, "西风", det_id="d0"), _det(bx, tl, det_id="d%d" % (i + 1))],
                   fast=False, hand_tiles=["1万"] * 11)


def load_head_module():
    src = subprocess.run(["git", "show", "HEAD:mahjong/table_memory.py"],
                         capture_output=True, check=True).stdout
    tmp = os.path.join(ROOT, "mahjong", "_ds_r2_head_tm_tmp.py")
    with open(tmp, "wb") as f:
        f.write(src)
    try:
        name = "mahjong._ds_r2_head_tm_tmp"
        if name in sys.modules:
            del sys.modules[name]
        mod = __import__(name, fromlist=["TableMemory"])
        return mod
    finally:
        pass


def main() -> int:
    import mahjong.table_memory as cur_tm
    head_mod = load_head_module()

    head_mem = _mk_mem(head_mod)
    scenario(head_mem)
    head_payload = api_payload_of(head_mem)

    cur_mem = _mk_mem(cur_tm)
    scenario(cur_mem)
    cur_payload = api_payload_of(cur_mem)

    tmp = os.path.join(ROOT, "mahjong", "_ds_r2_head_tm_tmp.py")
    try:
        os.remove(tmp)
        if os.path.exists(tmp + "c"):
            os.remove(tmp + "c")
    except OSError:
        pass

    report = {"checks": {}, "all_equal": True}
    for key in head_payload:
        hb = json.dumps(head_payload[key], ensure_ascii=False, sort_keys=True,
                        default=str).encode("utf-8")
        cb = json.dumps(cur_payload[key], ensure_ascii=False, sort_keys=True,
                        default=str).encode("utf-8")
        equal = hb == cb
        report["checks"][key] = {
            "equal": equal,
            "head_sha256_prefix": __import__("hashlib").sha256(hb).hexdigest()[:16],
            "cur_sha256_prefix": __import__("hashlib").sha256(cb).hexdigest()[:16],
            "head_bytes": len(hb), "cur_bytes": len(cb),
        }
        if not equal:
            report["all_equal"] = False
            report["first_diff_" + key] = {
                "head": hb[:400].decode("utf-8", "replace"),
                "cur": cb[:400].decode("utf-8", "replace"),
            }
    out = os.path.join(os.path.dirname(__file__), "ds_r2_api_byte_equiv.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2)[:2000])
    return 0 if report["all_equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
