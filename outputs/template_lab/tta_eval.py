# -*- coding: utf-8 -*-
import json, cv2, numpy as np, sys
from collections import Counter
sys.path.insert(0,".")
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine, class_to_tile
gt=json.load(open("config/vision_eval.json",encoding="utf-8")); f90=[f for f in gt["frames"] if int(f["t"])==90][0]; GT=f90["table_tiles"]
rules=load_ruleset_config(gt.get("ruleset") or "hainan_mahjong"); eng=get_vision_engine(); eng.warmup()
cap=cv2.VideoCapture(r"data/uploads/麻将素材1.mp4"); fps=cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_FRAMES,int(round(90*fps))); ok,img=cap.read()
rows=eng.analyze_frame(img,rules).get("table") or []
def rot_crop(crop, ang):
    h,w=crop.shape[:2]; s=int(np.hypot(w,h))+4
    c=np.full((s,s,3),235,np.uint8); y0,x0=(s-h)//2,(s-w)//2; c[y0:y0+h,x0:x0+w]=crop
    M=cv2.getRotationMatrix2D((s/2,s/2),ang,1.0)
    return cv2.warpAffine(c,M,(s,s),borderValue=(235,235,235)),(s,s)
ang_list=[0,90,180,270,15,-15,30,-30,45,-45]
base=[];tta=[];out=[]
for r in rows:
    x0,y0,x1,y1=[int(round(v)) for v in r["box"]]; pad=4
    crop=img[max(0,y0-pad):y1+pad, max(0,x0-pad):x1+pad]
    best=(None,-1,0); a0=None
    for a in ang_list:
        rc,sz=rot_crop(crop,a); res=eng._classify_crops(rc,[[0,0,sz[0],sz[1]]])
        if not res: continue
        tile=class_to_tile(res[0][0]); conf=float(res[0][1])
        if a==0: a0=(tile,conf)
        if conf>best[1]: best=(tile,conf,a)
    base.append(a0[0] if a0 else ""); tta.append(best[0]); out.append({"engine":r["tile"],"engine_conf":r.get("conf"),"cls0":a0,"tta":best})
    print(f"  engine={r['tile']:<3}({r.get('conf')}) | cls@0={a0[0]:<4}({a0[1]:.2f}) | TTA={best[0]:<4}({best[1]:.2f}) ang={best[2]}")
def sc(p): c=sum((Counter(GT)&Counter(p)).values()); return c, round(c/len(GT),2), round(c/max(1,len(p)),2)
print("GT:",GT)
print("engine:",sc([r["tile"] for r in rows]),"| cls@0:",sc(base),"| rotation-TTA:",sc(tta))
json.dump(out,open("outputs/template_lab/tta_t90.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
