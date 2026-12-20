# -*- coding: utf-8 -*-
import json, cv2, numpy as np, os, sys
sys.path.insert(0, ".")
from mahjong.glasses import load_ruleset_config
from mahjong.vision_auto import get_vision_engine
rules=load_ruleset_config("hainan_mahjong"); eng=get_vision_engine(); eng.warmup()
cap=cv2.VideoCapture(r"data/uploads/麻将素材1.mp4"); fps=cap.get(cv2.CAP_PROP_FPS)
def grab(t):
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(round(t*fps))); ok,img=cap.read(); return img
extra_frames=[
 (48.289,["7万","西风","2筒","8万","5条","白板","2万","8万","1筒","2万"]),
 (48.469,["7万","南风","2筒","8万","5条","白板","2万","8万","1筒","2万","8条"]),
 (50.422,["5筒","5筒","7万","南风","2筒","7万","5万","白板","2万","8万","1筒","2万","发财","6万"]),
 (62.0,["1筒","2筒","5筒","4筒","2万","2万","4万","7万","8万","8万","6条","白板","发财"]),
]
z=np.load("outputs/template_lab/templates/hand_templates.npz",allow_pickle=True)
imgs=list(z["imgs"]); tiles=list(z["tiles"])
meta=json.load(open("outputs/template_lab/templates/hand_templates.json",encoding="utf-8"))
for t,gth in extra_frames:
    img=grab(t); res=eng.analyze_frame(img,rules); hand=res.get("hand") or []
    if len(hand)!=len(gth): print("skip t",t,len(hand),len(gth)); continue
    for r,label in zip(hand,gth):
        x0,y0,x1,y1=[int(round(v)) for v in r["box"]]
        crop=img[max(0,y0):y1,max(0,x0):x1]; h,w=crop.shape[:2]
        inner=crop[int(h*0.04):int(h*0.94), int(w*0.05):int(w*0.95)]
        imgs.append(cv2.resize(inner,(72,104),interpolation=cv2.INTER_AREA)); tiles.append(label)
        meta.append({"idx":len(imgs)-1,"tile":label,"t":t,"bbox":[x0,y0,x1,y1],"pred":r.get("tile")})
np.savez_compressed("outputs/template_lab/templates/all_templates.npz",imgs=np.stack(imgs),tiles=np.array(tiles))
json.dump(meta,open("outputs/template_lab/templates/all_templates.json","w",encoding="utf-8"),ensure_ascii=False,indent=0)
import collections
print("total templates",len(tiles),"classes",len(set(tiles)))
print(dict(collections.Counter(tiles)))
