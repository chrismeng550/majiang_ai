# -*- coding: utf-8 -*-
"""离线对比：现网账本视图 vs 专门弃牌流水（严准入+遮挡保留+牌名多重集口径与位置口径同报）。"""
import sys, pickle, collections
sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1")
sys.path.insert(0, "D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live")
import eval_dynamic_ab as E
import dead_ledger_eval_lib as L
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter

gt = L.gt_snapshots()


def stable_ledger_step(state, mem, t, min_hits=3, vanish_s=None):
    """纯增量更新流水。state: dict tid -> entry。返回排序后的条目列表。"""
    entries = state
    all_tr = {}
    for tr in list(getattr(mem, "_tracks", {}).values()):
        all_tr[tr.track_id] = tr
    for tr in list(getattr(mem, "_gone", [])):
        all_tr.setdefault(tr.track_id, tr)
    # 更新已在流水的轨迹
    for tid in list(entries.keys()):
        tr = all_tr.get(tid)
        if tr is None:
            # 轨迹对象已销毁（removed 清理）：保留条目（它确实上桌过），仅当超过 vanish_s（若设）未见才淘汰
            if vanish_s is not None and t - entries[tid]["last_seen_t"] > vanish_s:
                del entries[tid]
            continue
        if tr.hidden:
            del entries[tid]
            continue
        if tr.meld_id is not None:
            # 已明确组成副露：从"出牌流水"移到副露（不再当弃牌重复算）
            del entries[tid]
            continue
        # 只认副露带多边形（位置移动后又进副露带的除外：非遮挡可见时检查位置）
        if tr.misses == 0 and tr.state != "occluded" and meld_zone_of_box(tr.box, 1920, 1080):
            # 移入副露带且正在可见 → 不是弃牌
            del entries[tid]
            continue
        entries[tid]["last_seen_t"] = t
        # 非遮挡静止可见时更新位置（跟推牌走但不闪）；牌名用锁定 label（有则用）
        if tr.misses == 0 and tr.state not in ("occluded",) and not tr.moving:
            entries[tid]["box"] = [round(v, 1) for v in tr.box]
        # 牌名：锁定牌名优先（记忆内部 refresh 已把关），未锁定时保留准入时的稳定票
        if tr.label:
            entries[tid]["tile"] = str(tr.label)
        # 行状态直接复用 _row 的归属字段但改成账本态，避免下游 occluded 过滤
        r = dict(mem._row(tr))
        r.update({
            "track_id": tid, "tile": entries[tid]["tile"], "box": entries[tid]["box"],
            "tentative": False, "confirmed": True, "meld": False, "claimed": False,
            "predeal": False, "track_state": "ledger_kept", "moved": False, "moving": False,
            "collision": False, "pending_association": False, "first_t": entries[tid]["first_t"],
        })
        entries[tid]["row"] = r
    # 新轨迹准入（严门槛：已 confirmed、hits 足够、非遮挡可见中、不在副露带）
    for tid, tr in all_tr.items():
        if tid in entries or tr.hidden or tr.meld_id is not None or tr.claimed:
            continue
        if mem._is_predeal(tr) or not tr.confirmed or int(tr.hits or 0) < min_hits:
            continue
        if tr.state == "occluded" or tr.removed or tr.misses > 0 or tr.moving or tr.collision:
            continue   # 只在本帧干净可见时准入，防止外推残影进门
        if meld_zone_of_box(tr.box, 1920, 1080):
            continue
        tile = str(tr.label or "")
        if not tile or tile == "?":
            continue
        r = dict(mem._row(tr))
        r.update({"tentative": False, "confirmed": True, "meld": False, "claimed": False,
                  "predeal": False, "track_state": "ledger_kept", "moved": False, "moving": False})
        entries[tid] = {"track_id": tid, "tile": tile, "box": list(tr.box), "first_t": tr.first_t,
                        "last_seen_t": t, "row": r, "tile_locked": bool(tr.label)}
    return [entries[k]["row"] for k in sorted(entries.keys(), key=lambda k: entries[k]["first_t"])]


def run_eval(tag, mode, min_hits=3, vanish_s=None):
    summary = []
    for cache in ("cache_dyn_40_100_s3_v5.pkl", "cache_dyn_40_100_v5.pkl"):
        items = pickle.loads(open(f"outputs/pkg_live/{cache}", "rb").read())
        mem = E.make_memory(row_box_mode="current", refresh_moved=True, strong_refresh=True,
                            strong_refresh_conf=0.90, strong_refresh_any_conf=0.97,
                            meld_zone_lookup=lambda box: meld_zone_of_box(box, 1920, 1080))
        f_pos = []
        st = {}
        prev_tiles = None
        for it in items:
            t, rows, hand, motion = it["t"], it["rows"], it["hand"], it["motion"]
            ids = mem.pick_recheck_ids(t, 4)
            known = mem.locked_boxes(motion, exclude_ids=ids)
            rows_in = [E._strip_cls(r) if _box_in_known(r["box"], known) else dict(r) for r in rows]
            mem.update(t, rows_in, motion=motion, fast=False, hand_tiles=hand or None, hand_discard=None)
            if mode == "old":
                h = mem.history_rows()
                all_tr = list(getattr(mem, "_tracks", {}).values()) + list(getattr(mem, "_gone", []))
                h = _drop_stale_occluded_history(h, all_tr, max_misses=8)
                h = filter_dead_history_rows(h, hide_occluded=True)
                h = _filter_hand_band_history(h, [], 1920, 1080)
                h = apply_fp_filter(h, now_t=float(t), tracks=all_tr)
            else:
                h = stable_ledger_step(st, mem, t, min_hits=min_hits, vanish_s=vanish_s)
            tiles = sorted(str(r.get("tile") or "") for r in h)
            prev_tiles = tiles
            f_pos.append((float(t), [{"tile": str(r.get("tile") or ""), "box": list(r["box"])} for r in h]))
        # 位置口径（45px GT）
        mp = L.eval_frames(f_pos, (40, 100))
        # 牌名多重集口径：只看 Counter(tile) 交集（记牌器口径）
        tc = tg = tp = exact = n = 0
        for tg_t, glist in sorted(gt.items()):
            if not (40 <= tg_t <= 100):
                continue
            ft, rows = min(f_pos, key=lambda x: abs(x[0] - tg_t))
            if abs(ft - tg_t) > 0.5:
                continue
            n += 1
            cg = collections.Counter(g["tile"] for g in glist)
            cp = collections.Counter(r["tile"] for r in rows)
            tc += sum((cg & cp).values()); tg += sum(cg.values()); tp += sum(cp.values())
            if cg == cp:
                exact += 1
        seg = "稠密" if "s3" in cache else "稀疏"
        summary.append(f"{seg}: 牌名P={tc/max(1,tp):.3f} 牌名R={tc/max(1,tg):.3f} 整手计数吻合={exact}/{n} | 45px位置P={mp['precision']:.3f} R={mp['recall']:.3f} 闪没={mp['churn']['removed_events']}")
    print(f"{tag:30s} | " + " || ".join(summary))


run_eval("旧视图链(现网)", "old")
for mh in (2, 3, 4):
    run_eval(f"弃牌流水 hits>={mh} 无限保留", "new", min_hits=mh)
run_eval("弃牌流水 hits>=3 保留15s", "new", min_hits=3, vanish_s=15.0)
