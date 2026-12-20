import json, cv2, numpy as np, math
cases=json.load(open("outputs/failure_audit_20261220/cases.json",encoding="utf-8"))
logs=["data/learning/diagnostics/麻将素材1_cda17f5394b0_20261219_201047.jsonl",
      "data/learning/diagnostics/麻将素材1_dc80071b47cc_20261219_212335.jsonl"]
L={}
for f in logs:
    rows=[json.loads(l) for l in open(f,encoding="utf-8") if l.strip()]
    L[f.split("/")[-1]]=rows
cap=cv2.VideoCapture(r"data/uploads/麻将素材1.mp4"); fps=cap.get(cv2.CAP_PROP_FPS)
def frame(t):
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(round(t*fps))); ok,img=cap.read(); return img
def shift(t,dt=0.4):
    a=frame(t-dt); b=frame(t+dt)
    if a is None or b is None: return None
    # use upper background band (wall/table far region), exclude hands region y 300-700
    ga=cv2.cvtColor(a[0:260,:],cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb=cv2.cvtColor(b[0:260,:],cv2.COLOR_BGR2GRAY).astype(np.float32)
    ga=cv2.resize(ga,None,fx=0.5,fy=0.5); gb=cv2.resize(gb,None,fx=0.5,fy=0.5)
    (dx,dy),resp=cv2.phaseCorrelate(ga,gb)
    return round(dx*2,1), round(dy*2,1), round(resp,2)
out=[]
for c in cases:
    t=c["t"]
    ctx={"idx":c["idx"],"t":t,"kind":c["kind"],"pred":c["pred"],"corr":c["corr"],"zone":c["zone"],"prev":c["prev"],"bbox":c["bbox"],"note":c["note"]}
    ctx["shift"]=shift(t)
    # nearest rows
    for name,rows in L.items():
        near=[r for r in rows if abs(r["t"]-t)<=0.45]
        if near:
            r=min(near,key=lambda r:abs(r["t"]-t))
            ctx.setdefault("rows",{})[name[:12]]={"t":r["t"],"frame":r["frame"],"n":len(r["targets"]),"raw":len(r["raw_dets"]),
               "targets":[{"tid":x["track_id"],"tile":x["tile"],"st":x["motion_state"],"own":x.get("owner"),"bbox":[round(v) for v in x["bbox"]],"conf":x.get("class_conf"),"top3":x.get("class_top3",[])[:3],"det_tile":x.get("det_tile"),"misses":x.get("misses")} for x in r["targets"]]}
    # transitions within window
    trs=[]
    for name,rows in L.items():
        for r in rows:
            if abs(r["t"]-t)<=1.3:
                for tr in r.get("transitions",[]):
                    if tr.get("type") in ("det_reassigned",): continue
                    trs.append({"log":name[:12],"t":r["t"],**{k:v for k,v in tr.items() if k not in ("class_top3","top3")}})
    trs.sort(key=lambda x:x["t"])
    ctx["transitions"]=trs
    out.append(ctx)
json.dump(out,open("outputs/failure_audit_20261220/context.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
for c in out:
    sh=c["shift"]
    print(f"#{c['idx']:>2} t={c['t']:7.3f} {c['kind']:<10} pred={c['pred']} -> {c['corr'] or 'NONE'} | shift(dx,dy,resp)={sh} | n_tr={len(c['transitions'])}")
