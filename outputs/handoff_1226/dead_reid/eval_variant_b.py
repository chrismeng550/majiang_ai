# -*- coding: utf-8 -*-
import sys, pickle, math, collections
from pathlib import Path
sys.path.insert(0,"D:/AI-Projects/mahjong_ai_v1"); sys.path.insert(0,"D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live")
import eval_dynamic_ab as E, dead_ledger_eval_lib as L
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known, _white_fixture_reject
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter
LIVE=Path("D:/AI-Projects/mahjong_ai_v1/outputs/pkg_live")

class LabelHold:
    def __init__(self, hold_s=1.5):
        self.hold_s=hold_s; self.hist={}
    def apply(self, rows, t):
        out=[]; seen=set()
        for r in rows:
            tid=r.get("track_id"); tl=str(r.get("tile") or ""); seen.add(tid)
            h=self.hist.get(tid)
            if h is None:
                self.hist[tid]={"cur":tl,"cand":None,"since":t}; out.append(dict(r)); continue
            if tl==h["cur"]:
                h["cand"]=None; out.append(dict(r)); continue
            if h["cand"]!=tl: h["cand"]=tl; h["since"]=t; out.append({**r,"tile":h["cur"]})
            elif t-h["since"]>=self.hold_s:
                h["cur"]=tl; h["cand"]=None; out.append(dict(r))
            else: out.append({**r,"tile":h["cur"]})
        for k in list(self.hist):
            if k not in seen: del self.hist[k]
        return out

for name,cache in [("dense","cache_dyn_40_100_s3_v5.pkl"),("sparse","cache_dyn_40_100_v5.pkl")]:
    items=pickle.loads((LIVE/cache).read_bytes())
    for hold in (0.0,1.0,2.0):
        mem=E.make_memory(row_box_mode="current",refresh_moved=True,strong_refresh=True,strong_refresh_conf=0.90,strong_refresh_any_conf=0.97,meld_zone_lookup=lambda b:meld_zone_of_box(b,1920,1080))
        lh=LabelHold(hold) if hold>0 else None
        frames=[]; noempty=[]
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
            h=L.filter_output_rows(h)
            if lh: h=lh.apply(h,t)
            frames.append((t,h))
        r=L.eval_frames(frames,(40,100)); ch=r["churn"]
        print(f"{name} hold={hold}: P={r['precision']} R={r['recall']} Top1={r['top1']} churn=({ch['removed_events']},{ch['renamed_at_pos_events']},{ch['order_inversions']})")
