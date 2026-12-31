# -*- coding: utf-8 -*-
"""GEMMA 1510 轮——归属守恒定量（R1/R2 口径，只读）。

数据源（零生产触碰，只读已有落盘）：
  1) 两缓存离线重放：outputs/pkg_live/cache_dyn_40_100_s3.pkl（稠密）/ cache_dyn_40_100.pkl（稀疏），
     用与 DD 1390 ABBA 相同的回放框架（eval_dynamic_ab.make_memory，ownership=True）逐帧喂 TableMemory，
     然后审计 mem 内部账本（_tracks/_gone/history_rows/melds）——不是只看 history_rows 视图，
     而是把"视图排除掉的行"也翻出来，量静默丢失。
  2) 真机影子：outputs/handoff_1360/DD/pass_00/01_owner.json（R17 两趟 ownership=True 60-100s），
     同口径审计 seq 槽账目。

口径（对应 docs/目标_归属守恒原子状态_20261231.md R1/R2）：
  分母（打牌总数）= 离线重放中 TableMemory 判定"进过牌河链（_chain/_history）"的唯一物理牌数
  （seq 槽位去重，track_id 聚合同一物理牌）；
  三档：已识别归属（槽内出现过 ZONES 归属且 owner_conf>0）/ 显式未识别（owner_unknown=True 出现过）/ 
  静默丢失（出现在 _history 却从未产生任何归属行、也无 owner_unknown 行 —— R1 违例）。
  副露吸收（R2）：claimed=True 或 meld_id is not None 的轨迹数；其中 from_player/from_tile 保账的笔数（R2 达标）。
  重复记账（R5）：同一 track_id 既有 meld_id 又同时出现在 history_rows 的次数。

红线：assert "280_320" not in 任何缓存名；只读；不写 corrections.db；不跑真机。
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PKG = ROOT / "outputs" / "pkg_live"
H1360 = ROOT / "outputs" / "handoff_1360" / "DD"

sys.path.insert(0, str(PKG))
sys.path.insert(0, str(ROOT))

TURN = ("我", "下家", "对家", "上家")
ATTRIB_SRC = ("turn", "turn_recovered", "hand", "origin", "meld_takeover", "meld_zone", "user", "mark", "claim")


def replay_ledger(cache_name: str) -> dict:
    """回放缓存到 TableMemory（ownership=True，生产 rel 预设同款参数），审计内部账本。"""
    assert "280_320" not in cache_name, "HOLDOUT_FORBIDDEN"
    import eval_dynamic_ab as E
    from mahjong.vision_auto import _box_in_known

    items = pickle.loads((PKG / cache_name).read_bytes())
    t0 = float(items[0]["t"])
    items = [it for it in items if float(it["t"]) >= t0 - 1e-9]
    mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                        strong_refresh_conf=0.90, strong_refresh_any_conf=0.97, ownership=True)
    for it in items:
        t, rows, hand, motion = float(it["t"]), it["rows"], it.get("hand"), it.get("motion")
        ids = mem.pick_recheck_ids(t, 4)
        known = mem.locked_boxes(motion, exclude_ids=ids)
        ri = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
        mem.update(t, ri, motion=motion, fast=False, hand_tiles=hand or None)

    # ---- 账本审计（TableMemory 内部，非视图）----
    with mem._lock:
        all_tracks = list(mem._tracks.values()) + list(mem._gone)
    by_seq: dict[int, list] = defaultdict(list)
    for tr in all_tracks:
        by_seq[int(tr.seq)].append(tr)

    slots = {}
    for seq, trs in by_seq.items():
        trs.sort(key=lambda x: x.first_t)
        # 去掉开局旧物（predeal）与一闪而过未确认轨迹（不算打牌）
        real = [tr for tr in trs if tr.confirmed and not getattr(tr, "predeal", False)]
        if not real:
            continue
        owners = set()
        unknown_seen = False
        for tr in real:
            if tr.zone in TURN and tr.zone_conf and float(tr.zone_conf) > 0:
                owners.add(tr.zone)
            if tr.owner_unknown:
                unknown_seen = True
        meld_trs = [tr for tr in real if tr.meld_id is not None]
        claimed_trs = [tr for tr in real if tr.claimed]
        slots[seq] = {
            "tile": str(real[0].label or "?"),
            "owners": sorted(owners),
            "owner_unknown": unknown_seen,
            "meld_id": meld_trs[0].meld_id if meld_trs else None,
            "claimed": bool(claimed_trs),
            "track_ids": sorted(tr.track_id for tr in real),
        }

    # 归宿三档（R1）：以"槽位最终是否定出归属"为准（owners 非空 = 已识别）
    attributed = sum(1 for s in slots.values() if s["owners"])
    unknown = sum(1 for s in slots.values() if not s["owners"] and s["owner_unknown"])
    silent = [seq for seq, s in slots.items() if not s["owners"] and not s["owner_unknown"]]

    # R2 副露吸收
    melds = [dict(m) for m in mem.melds]
    absorbed = [s for s in slots.values() if s["claimed"] or s["meld_id"] is not None]
    absorbed_with_owner = [s for s in absorbed if s["owners"]]

    # R5 重复记账
    hist_ids = set()
    for r in mem.history_rows():
        if r.get("track_id") is not None:
            hist_ids.add(int(r["track_id"]))
    dup = [s for s in slots.values()
           if (s["meld_id"] is not None or s["claimed"])
           and any(tid in hist_ids for tid in s["track_ids"])]

    return {
        "cache": cache_name,
        "n_frames": len(items),
        "t_range": [float(items[0]["t"]), float(items[-1]["t"])],
        "denominator": len(slots),                       # 打牌总数（唯一物理牌槽）
        "attributed": attributed,                        # 已识别归属
        "explicit_unknown": unknown,                     # 显式未识别
        "silent_lost": len(silent),                      # 静默丢失（R1 违例）
        "silent_lost_seqs": silent[:20],
        "conservation_gap_pct": round(100.0 * (len(silent) + len(dup)) / max(1, len(slots)), 2),
        "absorbed_by_meld": len(absorbed),               # R2 被副露吸收
        "absorbed_with_owner": len(absorbed_with_owner), # 其中保住"谁打的"账
        "melds_total": len(melds),
        "melds_with_from_player": sum(1 for m in melds if m.get("from_player")),
        "melds_with_from_tile": sum(1 for m in melds if m.get("from_tile")),
        "melds_uncertain": sum(1 for m in melds if m.get("uncertain")),
        "r5_double_counted": len(dup),                   # R5 重复记账
        "owner_source_hist": dict(Counter(
            str(tr.zone_source) for trs in by_seq.values() for tr in trs
            if tr.confirmed and not getattr(tr, "predeal", False))),
    }


def shadow_ledger() -> dict:
    """真机影子两趟（R17）：history_rows 已排除 claimed/meld 行——能测视图级静默丢失。"""
    out = {}
    for name in ("pass_00_owner.json", "pass_01_owner.json"):
        with open(H1360 / name, encoding="utf-8") as f:
            d = json.load(f)
        slots: dict[int, list] = defaultdict(list)
        for _, rs in d["frames"]:
            for r in rs:
                slots[int(r["seq"])].append(r)
        attributed = unknown = 0
        for rows in slots.values():
            owners = {r.get("owner") for r in rows if r.get("owner") in TURN}
            if owners:
                attributed += 1
            else:
                unknown += 1
        out[name] = {
            "denominator": len(slots),
            "attributed": attributed,
            "explicit_unknown": unknown,
            "silent_lost_view": 0,  # history_rows 不含 unknown 标记行的排除逻辑——视图层口径下 unknown 也显示
            "note": "影子数据只含 history_rows 可见行；claimed/meld 行被视图排除无法在此渠道审计，静默丢失走离线重放口径",
        }
    return out


def main() -> int:
    res = {"offline": {}, "shadow": shadow_ledger()}
    for cache in ("cache_dyn_40_100_s3.pkl", "cache_dyn_40_100.pkl"):
        res["offline"][cache] = replay_ledger(cache)
    out = HERE / "conservation_metrics.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    for cache, m in res["offline"].items():
        print(f"{cache}: 打牌总数={m['denominator']} 已识别={m['attributed']} "
              f"显式未识别={m['explicit_unknown']} 静默丢失={m['silent_lost']} "
              f"守恒差={m['conservation_gap_pct']}%")
        print(f"    副露吸收={m['absorbed_by_meld']}(保住归属账 {m['absorbed_with_owner']}) "
              f"melds={m['melds_total']}(有from_player {m['melds_with_from_player']}/"
              f"有from_tile {m['melds_with_from_tile']}/uncertain {m['melds_uncertain']}) "
              f"R5重复={m['r5_double_counted']}")
    print("saved ->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
