# -*- coding: utf-8 -*-
import sys, pickle, json, collections
from pathlib import Path
ROOT=Path("D:/AI-Projects/mahjong_ai_v1"); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/"outputs/pkg_live"))
import eval_dynamic_ab as E
import dead_ledger_eval_lib as L
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known, _white_fixture_reject
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter

LIVE=ROOT/"outputs/pkg_live"
for name,cache in [("dense","cache_dyn_40_100_s3_v5.pkl"),("sparse","cache_dyn_40_100_v5.pkl")]:
    items=pickle.loads((LIVE/cache).read_bytes())
    mem=E.make_memory(row_box_mode="current",refresh_moved=True,strong_refresh=True,strong_refresh_conf=0.90,strong_refresh_any_conf=0.97,meld_zone_lookup=lambda b:meld_zone_of_box(b,1920,1080))
    stages=collections.defaultdict(list)
    for it in items:
        t,rows,hand,motion=float(it["t"]),it["rows"],it.get("hand"),it.get("motion")
        rows=[r for r in rows if True]
        rows,_=_white_fixture_reject([dict(r) for r in rows])
        ids=mem.pick_recheck_ids(t,4); known=mem.locked_boxes(motion,exclude_ids=ids)
        rows_in=[E._strip_cls(r) if _box_in_known(r["box"],known) else dict(r) for r in rows]
        mem.update(t,rows_in,motion=motion,fast=False,hand_tiles=hand or None,hand_discard=None)
        h0=mem.history_rows()
        all_tr=list(mem._tracks.values())+list(mem._gone)
        h1=_drop_stale_occluded_history(h0,all_tr,max_misses=8)
        h2=filter_dead_history_rows(h1,hide_occluded=True)
        h3=_filter_hand_band_history(h2,[],1920,1080)
        h4=apply_fp_filter(h3,now_t=t,tracks=all_tr)
        h5=_exclude_meldzone_ledger_rows(h4,1920,1080)
        h5=L.filter_output_rows([{"tile":str(r.get("tile") or ""),"box":list(r["box"]),"track_id":r.get("track_id")} for r in h5 if not r.get("meld") and not r.get("claimed") and not r.get("predeal")])
        for k,hh in [("0_history_rows",h0),("1_drop_stale",h1),("2_dead_view",h2),("3_hand_band",h3),("4_fp_filter",h4),("5_final",h5)]:
            stages[k].append((t,[(int(r["track_id"]),str(r.get("tile") or "")) for r in hh if r.get("track_id") is not None]))
    print(f"=== {name} 死牌消失-重现(reentry)归因（track_id 离开视图后 >1s 内重现） ===")
    for k,arr in stages.items():
        reentry=collections.Counter(); last_t={}
        for i in range(1,len(arr)):
            prev_ids={tid for tid,_ in arr[i-1][1]}; cur_ids={tid for tid,_ in arr[i][1]}
            for tid in (prev_ids-cur_ids): last_t[tid]=arr[i][0]
            for tid in (cur_ids-prev_ids):
                if tid in last_t and arr[i][0]-last_t[tid]<=5.0: reentry[tid]+=1
        # 牌名翻转（同一 track_id 相邻两次出现 label 不同）
        flips=0; prev_map={}
        for t,lst in arr:
            for tid,tl in lst:
                if tid in prev_map and prev_map[tid]!=tl: flips+=1
                prev_map[tid]=tl
        print(f"  {k:<16} avg_rows={sum(len(x) for _,x in arr)/len(arr):.2f} reentry_events={sum(reentry.values())} distinct_tid_reenter={len(reentry)} flips={flips}")
    # final 层面 未归属来源切换（table_history 空 -> 退回 auto_table）次数
    hist_empty=sum(1 for _,lst in stages["5_final"] if not lst)
    print(f"  table_history 为空的帧数: {hist_empty}/{len(stages['5_final'])}")
