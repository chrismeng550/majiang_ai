# -*- coding: utf-8 -*-
import sys, pickle, json, math, collections
from pathlib import Path
ROOT=Path("D:/AI-Projects/mahjong_ai_v1"); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/"outputs/pkg_live"))
import eval_dynamic_ab as E, dead_ledger_eval_lib as L
from mahjong.table_regions import meld_zone_of_box
from mahjong.vision_auto import _box_in_known, _white_fixture_reject
from mahjong.live_server import _drop_stale_occluded_history, _filter_hand_band_history, _exclude_meldzone_ledger_rows
from mahjong.dead_ledger import filter_dead_history_rows
from mahjong.fp_filter_cand import apply_fp_filter
from mahjong.dead_slot_view import DeadSlotView

LIVE=ROOT/"outputs/pkg_live"
def pair_map(pairs):
    seen=collections.Counter(); out={}
    for t,g,p in pairs:
        k=(t,g,seen[(t,g)]); seen[(t,g)]+=1; out[k]=p
    return out
def snap_pairs(frames):
    cleaned=[(float(t),L.filter_output_rows(rows)) for t,rows in frames]; out=[]
    for tg,glist in sorted(L.gt_snapshots().items()):
        if not (40-L.TOL_S<=tg<=100+L.TOL_S): continue
        ft,rr=min(cleaned,key=lambda x:abs(x[0]-tg))
        if abs(ft-tg)>L.TOL_S: continue
        used=set()
        for p in rr:
            px,py=(p["box"][0]+p["box"][2])/2,(p["box"][1]+p["box"][3])/2; bj,bd=None,45.0
            for j,g in enumerate(glist):
                if j in used: continue
                d=math.hypot(px-float(g["cx"]),py-float(g["cy"]))
                if d<=bd: bj,bd=j,d
            if bj is not None: used.add(bj); out.append((round(tg,3),str(glist[bj]["tile"]),str(p["tile"])))
    return out
def stability(arr):
    # arr: [(t, [(tid,tile),...])]
    last_t={}; reentry=0
    for i in range(1,len(arr)):
        prev={x for x,_ in arr[i-1][1]}; cur={x for x,_ in arr[i][1]}
        for x in (prev-cur): last_t[x]=arr[i][0]
        for x in (cur-prev):
            if x in last_t and arr[i][0]-last_t[x]<=5.0: reentry+=1
    pm={}; flips=0
    for t,lst in arr:
        for tid,tl in lst:
            if tid in pm and pm[tid]!=tl: flips+=1
            pm[tid]=tl
    # 每秒增减次数（列表成员变化总次数 / 媒体秒数）
    adds=rems=0
    for i in range(1,len(arr)):
        a={x for x,_ in arr[i-1][1]}; b={x for x,_ in arr[i][1]}
        adds+=len(b-a); rems+=len(a-b)
    dur=arr[-1][0]-arr[0][0]
    return {"reentry":reentry,"flips":flips,"adds_per_s":round(adds/max(1e-6,dur),3),"rems_per_s":round(rems/max(1e-6,dur),3),
            "avg_rows":round(sum(len(x) for _,x in arr)/len(arr),2)}

res={}
for name,cache in [("dense","cache_dyn_40_100_s3_v5.pkl"),("sparse","cache_dyn_40_100_v5.pkl")]:
    items=pickle.loads((LIVE/cache).read_bytes())
    def run(use_slot):
        mem=E.make_memory(row_box_mode="current",refresh_moved=True,strong_refresh=True,strong_refresh_conf=0.90,strong_refresh_any_conf=0.97,meld_zone_lookup=lambda b:meld_zone_of_box(b,1920,1080))
        sv=DeadSlotView() if use_slot else None
        frames=[]; arr=[]
        for it in items:
            t,rows,hand,motion=float(it["t"]),it["rows"],it.get("hand"),it.get("motion")
            rows,_=_white_fixture_reject([dict(r) for r in rows])
            ids=mem.pick_recheck_ids(t,4); known=mem.locked_boxes(motion,exclude_ids=ids)
            rows_in=[E._strip_cls(r) if _box_in_known(r["box"],known) else dict(r) for r in rows]
            mem.update(t,rows_in,motion=motion,fast=False,hand_tiles=hand or None,hand_discard=None)
            if not use_slot:
                h=mem.history_rows(); all_tr=list(mem._tracks.values())+list(mem._gone)
                h=_drop_stale_occluded_history(h,all_tr,max_misses=8)
                h=filter_dead_history_rows(h,hide_occluded=True)
                h=_filter_hand_band_history(h,[],1920,1080)
                h=apply_fp_filter(h,now_t=t,tracks=all_tr)
                h=_exclude_meldzone_ledger_rows(h,1920,1080)
            else:
                h=mem.history_rows(); all_tr=list(mem._tracks.values())+list(mem._gone)
                h1=_drop_stale_occluded_history(h,all_tr,max_misses=8)
                h2=filter_dead_history_rows(h1,hide_occluded=True)
                h3=_filter_hand_band_history(h2,[],1920,1080)
                h4=apply_fp_filter(h3,now_t=t,tracks=all_tr)
                hprod=_exclude_meldzone_ledger_rows(h4,1920,1080)
                hraw=_exclude_meldzone_ledger_rows(mem.history_rows(),1920,1080)
                live_ids={int(tr.track_id) for tr in mem._tracks.values() if tr.live and not tr.removed}
                elig=[r for r in hraw if r.get("track_id") in live_ids]
                h=sv.update(hprod,elig,t)
            rr=[{"tile":str(r.get("tile") or ""),"box":list(r["box"]),"track_id":r.get("track_id")} for r in h if not r.get("meld") and not r.get("claimed") and not r.get("predeal")]
            rr=L.filter_output_rows(rr)
            frames.append((t,rr)); arr.append((t,[(r["track_id"],r["tile"]) for r in rr if r["track_id"] is not None]))
        return frames,arr,sv
    f0,a0,_=run(False); f1,a1,sv=run(True)
    r0,r1=L.eval_frames(f0,(40,100)),L.eval_frames(f1,(40,100))
    bp,cp=snap_pairs(f0),snap_pairs(f1); bm,cm=pair_map(bp),pair_map(cp)
    fx=br=0
    for k,b in bm.items():
        if k not in cm: continue
        c,g=cm[k],k[1]
        if b!=g and c==g: fx+=1
        elif b==g and c!=g: br+=1
    res[name]={"base":r0,"cand":r1,"fixed":fx,"broken":br,"stability_base":stability(a0),"stability_cand":stability(a1),"sv_stats":sv.stats}
    print(f"=== {name} ===")
    print("  base P/R/Top1:",r0["precision"],r0["recall"],r0["top1"],"churn",r0["churn"])
    print("  cand P/R/Top1:",r1["precision"],r1["recall"],r1["top1"],"churn",r1["churn"],"fx/br",fx,br)
    print("  stability base:",res[name]["stability_base"])
    print("  stability cand:",res[name]["stability_cand"],"sv_stats:",sv.stats)
json.dump(res,open(ROOT/"outputs/handoff_1226/dead_reid/dead_slot_eval.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
