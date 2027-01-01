# -*- coding: utf-8 -*-
"""新2 C 线离线证据统计：杠候选证据链（纯只读，不接生产、不写库、不读留出段）。

数据面（按派工单口径）：
- 【判据段】真机 60–160s 内部账本两趟：outputs/handoff_1610/GEMMA/ledger_pass_00.json / _01.json
- 【判据段】GT 60–160s：outputs/pkg_annot/labels_v4.jsonl（只取 60000<=t_ms<=160000）
- 【探索/回归段】离线缓存：40–100s 稠密(s3) / 稀疏(v5)、100–145s 稠密(s3)
  —— 按纪律：40–100s 好段只作探索/回归，不作判据。
- 【对照】Qwen 1710 事件层影子的 meld 行：outputs/handoff_1710/QWEN/shadow_tables_*.json

输出：outputs/新2/gang_evidence_stats.json
运行：.venv/Scripts/python.exe -X utf8 outputs/新2/gang_evidence_stats.py
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mahjong.table_regions import meld_zone_of_box  # noqa: E402
from mahjong.tm_geometry import tile_distance  # noqa: E402

HERE = Path(__file__).resolve().parent
W, H = 1920, 1080  # 视频分辨率（缓存中的框坐标都在这套像素里）

LEDGER_PATHS = [ROOT / "outputs/handoff_1610/GEMMA/ledger_pass_00.json",
                ROOT / "outputs/handoff_1610/GEMMA/ledger_pass_01.json"]
GT_PATH = ROOT / "outputs/pkg_annot/labels_v4.jsonl"
CACHES = {
    "dense_40_100_s3": ROOT / "outputs/pkg_live/cache_dyn_40_100_s3.pkl",
    "sparse_40_100_v5": ROOT / "outputs/pkg_live/cache_dyn_40_100_v5.pkl",
    "dense_100_145_s3": ROOT / "outputs/proposal_eval_1227/cache_dyn_100_145_s03.pkl",
}
SHADOW_DIR = ROOT / "outputs/handoff_1710/QWEN"


def _assert_no_holdout(p: Path) -> None:
    assert "280_320" not in p.name and "280_320" not in str(p), "HOLDOUT_FORBIDDEN"


# --------------------------------------------------------------------- 真机 60-160 账本


def ledger_stats() -> dict:
    out = {"files": [], "n_melds": 0, "by_action": {}, "gang_records": [], "claimed_total": 0}
    by_action = collections.Counter()
    for p in LEDGER_PATHS:
        _assert_no_holdout(p)
        led = json.loads(p.read_text(encoding="utf-8"))["ledger"]
        melds = led.get("melds") or []
        claimed = led.get("claimed") or []
        out["files"].append(p.name)
        out["n_melds"] += len(melds)
        out["claimed_total"] += len(claimed)
        for m in melds:
            by_action[m.get("action")] += 1
        claimed_tiles = {str(c.get("tile") or "") for c in claimed}
        for m in melds:
            tiles = m.get("tiles") or []
            if len(tiles) < 4 and m.get("action") not in ("gang", "ming_gang", "an_gang", "bu_gang"):
                continue
            t0 = float(m.get("t", 0.0))
            # 同刻同玩家同牌、但 action 不同的另一条副露（重复副露/误标特征）
            dup = [x for x in melds if (x is not m and x.get("player") == m.get("player")
                                        and x.get("tile") == m.get("tile")
                                        and abs(float(x.get("t", 0.0)) - t0) <= 1.0
                                        and str(x.get("action")) != str(m.get("action")))]
            # track 首现时刻跨度（同一组 4 张的 track 是否同一时刻出现）
            slots = led.get("slots") or {}
            firsts = []
            for tid in (m.get("track_ids") or []):
                sl = slots.get(str(tid))
                if sl and sl.get("first_t") is not None:
                    firsts.append(float(sl.get("first_t")))
            spread = (max(firsts) - min(firsts)) if firsts else None
            out["gang_records"].append({
                "file": p.name, "id": m.get("id"), "t": t0, "player": m.get("player"),
                "action": m.get("action"), "tile": m.get("tile"), "n_tiles": len(tiles),
                "source": m.get("source"), "uncertain": m.get("uncertain"),
                "from_track_id": m.get("from_track_id"),
                "from_player_empty": not bool(m.get("from_player")),
                "claimed_discard_match": bool(m.get("tile") in claimed_tiles),
                "same_time_other_action_meld_ids": [d.get("id") for d in dup],
                "track_first_t_spread_s": round(spread, 3) if spread is not None else None,
                "track_ids": list(m.get("track_ids") or []),
                "dup_track_ids_overlap": sorted(
                    set(m.get("track_ids") or []) & {t for d in dup for t in (d.get("track_ids") or [])}
                ) if dup else [],
            })
    out["by_action"] = dict(by_action)
    return out


# --------------------------------------------------------------------- GT 60-160 副露带


def gt_meld_zone_stats() -> dict:
    _assert_no_holdout(GT_PATH)
    rows = [json.loads(l) for l in GT_PATH.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    sub = [r for r in rows if 60000 <= int(r["t_ms"]) <= 160000]
    by_t: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in sub:
        if "副露带" in str(r.get("zone") or ""):
            by_t[int(r["t_ms"])][(str(r["zone"]), str(r.get("tile") or ""))] += 1
    hist = collections.Counter()
    for t, c in by_t.items():
        hist[max(c.values())] += 1
    groups = collections.defaultdict(int)
    for t, c in by_t.items():
        for k, v in c.items():
            groups[f"{k[0]}|{k[1]}"] = max(groups[f"{k[0]}|{k[1]}"], v)
    return {
        "gt_rows_60_160": len(sub),
        "frames_with_meld_zone_labels": len(by_t),
        "max_group_size_hist": {str(k): v for k, v in sorted(hist.items())},
        "max_group_size": max(hist) if hist else 0,
        "n_frames_with_4plus_group": sum(v for k, v in hist.items() if k >= 4),
        "groups": dict(groups),
    }


# --------------------------------------------------------------------- 离线缓存探索


def _dedupe_boxes(boxes: list, dist_thr: float = 0.5) -> list:
    """同 (副露带, 牌名) 的框按中心距去重（0.5 张牌以内视为同一张牌的重复框）。"""
    uniq = []
    for b in boxes:
        if all(tile_distance(b, u) > dist_thr for u in uniq):
            uniq.append(b)
    return uniq


def cache_stats() -> dict:
    import pickle
    out: dict = {}
    for name, p in CACHES.items():
        _assert_no_holdout(p)
        d = pickle.loads(p.read_bytes())
        n = len(d)
        hand_total_drop_ge3 = 0
        hand_same_tile_ge4 = 0
        hand_single_removal = 0
        hand_single_removal_no_table_5s = 0
        raw4_frames = 0
        dedupe4_frames = 0
        dedupe3_frames = 0
        for i, x in enumerate(d):
            rows = x.get("rows") or []
            # 副露带分组（原始 & 去重）
            raw = collections.defaultdict(list)
            for r in rows:
                z = meld_zone_of_box(r.get("box"), W, H)
                if z and r.get("tile"):
                    raw[(z, str(r.get("tile")))].append(r.get("box"))
            if raw and max(len(v) for v in raw.values()) >= 4:
                raw4_frames += 1
            g4 = g3 = False
            for k, bs in raw.items():
                u = _dedupe_boxes(bs)
                if len(u) >= 4:
                    g4 = True
                if len(u) >= 3:
                    g3 = True
            dedupe4_frames += int(g4)
            dedupe3_frames += int(g3)
            # 手牌差分
            if i == 0:
                continue
            h0 = collections.Counter(str(t) for t in (d[i - 1].get("hand") or []) if t)
            h1 = collections.Counter(str(t) for t in (x.get("hand") or []) if t)
            rem = h0 - h1
            tot = sum(rem.values())
            if tot >= 3:
                hand_total_drop_ge3 += 1
            if rem and max(rem.values()) >= 4:
                hand_same_tile_ge4 += 1
            if tot == 1:
                hand_single_removal += 1
                tile = next(iter(rem))
                win = [y for y in d[i:] if float(y["t"]) - float(x["t"]) <= 5.0]
                if not any(any(str(r.get("tile")) == tile for r in (y.get("rows") or [])) for y in win):
                    hand_single_removal_no_table_5s += 1
        out[name] = {
            "frames": n, "t_range": [round(float(d[0]["t"]), 2), round(float(d[-1]["t"]), 2)],
            "hand_total_removal_ge3": hand_total_drop_ge3,
            "hand_same_tile_removal_ge4": hand_same_tile_ge4,
            "meldzone_raw_4group_frames": raw4_frames,
            "meldzone_dedup_4group_frames": dedupe4_frames,
            "meldzone_dedup_3group_frames": dedupe3_frames,
            "hand_single_removal_events": hand_single_removal,
            "hand_single_removal_no_table_match_5s": hand_single_removal_no_table_5s,
        }
    return out


# --------------------------------------------------------------------- Qwen shadow 对照


def shadow_meld_stats() -> dict:
    out = {}
    for fn in ("shadow_tables_dense_40_100.json", "shadow_tables_sparse_40_100.json",
               "shadow_tables_dense_100_145.json"):
        p = SHADOW_DIR / fn
        _assert_no_holdout(p)
        d = json.loads(p.read_text(encoding="utf-8"))
        meld_rows = [r for r in d["ledger_rows"] if r.get("kind") == "meld"]
        out[fn] = {
            "meld_rows": len(meld_rows),
            "meld_row_tiles": [r.get("tile") for r in meld_rows],
            "hints_total": len(d.get("hints") or []),
            "hints_expired": sum(1 for h in (d.get("hints") or []) if h.get("expired")),
        }
    return out


def qwen_hint_latency() -> dict:
    out = {}
    for fn in ("shadow_tables_dense_40_100.json", "shadow_tables_sparse_40_100.json",
               "shadow_tables_dense_100_145.json"):
        p = SHADOW_DIR / fn
        d = json.loads(p.read_text(encoding="utf-8"))
        cands = {c.get("ceid"): c for c in d["candidates"]}
        lat = []
        for h in d.get("hints") or []:
            cb = cands.get(h.get("consumed_by"))
            if cb is None:
                lat.append({"t": h.get("t"), "tile": h.get("tile"), "consumed": False,
                            "latency_s": None})
            else:
                lat.append({"t": h.get("t"), "tile": h.get("tile"), "consumed": True,
                            "latency_s": round(float(cb.get("t_first")) - float(h.get("t")), 3)})
        out[fn] = lat
    allc = [x for v in out.values() for x in v if x["consumed"]]
    return {"per_file": out,
            "consumed": len(allc),
            "total": sum(len(v) for v in out.values()),
            "latencies": [x["latency_s"] for x in allc],
            "consumed_gt_1s": sum(1 for x in allc if x["latency_s"] is not None and x["latency_s"] > 1.0)}


def main() -> None:
    res = {
        "ledger_60_160": ledger_stats(),
        "gt_60_160": gt_meld_zone_stats(),
        "caches_exploratory": cache_stats(),
        "shadow_melds": shadow_meld_stats(),
        "shadow_hint_latency": qwen_hint_latency(),
    }
    (HERE / "gang_evidence_stats.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
