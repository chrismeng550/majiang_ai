# -*- coding: utf-8 -*-
"""从 vision_eval 标注帧的手牌抽取模板（手牌竖立、正面、分辨率最高）。"""
import json, cv2, numpy as np, os, sys
sys.path.insert(0, ".")
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine
gt=json.load(open("config/vision_eval.json",encoding="utf-8"))
rules=load_ruleset_config(gt.get("ruleset") or "hainan_mahjong")
eng=get_vision_engine(); eng.warmup()
cap=cv2.VideoCapture(r"data/uploads/麻将素材1.mp4"); fps=cap.get(cv2.CAP_PROP_FPS)
os.makedirs("outputs/template_lab/templates",exist_ok=True)
tpl=[]; meta=[]
for f in gt["frames"]:
    t=int(f["t"]); cap.set(cv2.CAP_PROP_POS_FRAMES,int(round(t*fps))); ok,img=cap.read()
    res=eng.analyze_frame(img,rules)
    hand=res.get("hand") or []
    gth=f.get("hand") or []
    if len(hand)!=len(gth):
        print("skip t",t,"hand",len(hand),"gt",len(gth)); continue
    for r,label in zip(hand,gth):
        b=r["box"]; x0,y0,x1,y1=[int(round(v)) for v in b]
        crop=img[max(0,y0):y1,max(0,x0):x1]
        h,w=crop.shape[:2]
        # 去掉上边 3D 顶面和左右白边一点，保留牌面
        inner=crop[int(h*0.04):int(h*0.94), int(w*0.05):int(w*0.95)]
        if inner.size==0: continue
        img96=cv2.resize(inner,(72,104),interpolation=cv2.INTER_AREA)
        tpl.append({"tile":label,"t":t,"box":[x0,y0,x1,y1],"img":img96})
        meta.append({"idx":len(tpl)-1,"tile":label,"t":t,"bbox":[x0,y0,x1,y1],"pred":r.get("tile")})
np.savez_compressed("outputs/template_lab/templates/hand_templates.npz",
    imgs=np.stack([x["img"] for x in tpl]), tiles=np.array([x["tile"] for x in tpl]))
json.dump(meta,open("outputs/template_lab/templates/hand_templates.json","w",encoding="utf-8"),ensure_ascii=False,indent=0)
import collections
print("templates:",len(tpl),"classes:",len(set(x["tile"] for x in tpl)))
print(dict(collections.Counter(x["tile"] for x in tpl)))
