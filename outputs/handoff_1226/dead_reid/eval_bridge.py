# -*- coding: utf-8 -*-
import sys, pickle
from pathlib import Path
sys.path.insert(0,"D:/AI-Projects/mahjong_ai_v1"); sys.path.insert(0,"D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live")
import eval_dynamic_ab as E, dead_ledger_eval_lib as L
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known, _white_fixture_reject
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter
LIVE=Path("D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live")

class Bridge:
    def __init__(self, ttl):
        self.ttl=ttl; self.last={}  # tid -> (row, t)
    def apply(self, rows, t):
        out=[]; used_pos=[]
        cur_tids=set()
        for r in rows:
            tid=r.get("track_id"); cur_tids.add(tid)
            self.last[tid]=(dict(r),t); out.append(dict(r)); used_pos.append(r["box"])
        if self.ttl<=0: return out
        # 补回最近 ttl 秒内出现过、本帧被过滤掉、且当前位置没被别的行占住的行
        for tid,(r,lt) in self.last.items():
            if tid in cur_tids: continue
            if t-lt>self.ttl: continue
            bx=r["box"]; cx,cy=(bx[0]+bx[2])/2,(bx[1]+bx[3])/2
            occupied=False
            for ub in used_pos:
                ux,uy=(ub[0]+ub[2])/2,(ub[1]+ub[3])/2
                if ((ux-cx)**2+(uy-cy)**2)**0.5<=45: occupied=True; break
            if not occupied:
                out.append(dict(r)); used_pos.append(bx)
        out.sort(key=lambda r:(r.get("seq") if r.get("seq") is not None else 1e9))
        return out

for name,cache in [("dense","cache_dyn_40_100_s3_v5.pkl"),("sparse","cache_dyn_40_100_v5.pkl")]:
    items=pickle.loads((LIVE/cache).read_bytes())
    for ttl in (0.0,0.6,1.2,2.0):
        mem=E.make_memory(row_box_mode="current",refresh_moved=True,strong_refresh=True,strong_refresh_conf=0.90,strong_refresh_any_conf=0.97,meld_zone_lookup=lambda b:meld_zone_of_box(b,1920,1080))
        br=Bridge(ttl)
        frames=[]; arr=[]
        for it in items:
            t,rows,hand,motion=float(it["t"]),it["rows"],it.get("hand"),it.get("motion")
            rows,_=_white_fixture_reject([dict(r) for r in rows])
            ids=mem.pick_recheck_ids(t,4); known=mem.locked_boxes(motion,exclude_ids=ids)
            rows_in=[E._strip_cls(r) if _box_in_known(r["box"],known) else dict(r) for r in rows]
            mem.update(t,rows_in,motion=motion,fast=False,hand_tiles=hand or None,hand_discard=None)
            h=mem.history_rows(); all_tr=list(mem._tracks.values())+list(mem._gone)
            h=_drop_stale_occluded_history(h,all_tr,max_misses=8); h=filter_dead_history_rows(h,hide_occluded=True)
            h=_filter_hand_band_history(h,[],1920,1080); h=apply_fp_filter(h,now_t=t,tracks=all_tr)
            h=_exclude_meldzone_ledger_rows(h,1920,1080)
            h=[{"tile":str(r.get("tile") or ""),"box":list(r["box"]),"track_id":r.get("track_id"),"seq":r.get("seq")} for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
            h=L.filter_output_rows(h); h=br.apply(h,t) if ttl>0 else h
            frames.append((t,h)); arr.append((t,[(r["track_id"],r["tile"]) for r in h]))
        r=L.eval_frames(frames,(40,100)); ch=r["churn"]
        # reentry by tid
        last_t={}; ree=0
        for i in range(1,len(arr)):
            prev={x for x,_ in arr[i-1][1]}; cur={x for x,_ in arr[i][1]}
            for x in (prev-cur): last_t[x]=arr[i][0]
            for x in (cur-prev):
                if x in last_t and arr[i][0]-last_t[x]<=5.0: ree+=1
        print(f"{name} ttl={ttl}: P={r['precision']} R={r['recall']} Top1={r['top1']} churn=({ch['removed_events']},{ch['renamed_at_pos_events']},{ch['order_inversions']}) reentry={ree}")
