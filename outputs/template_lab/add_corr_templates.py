# -*- coding: utf-8 -*-
import json, cv2, numpy as np, sqlite3
z=np.load("outputs/template_lab/templates/all_templates.npz",allow_pickle=True)
imgs=list(z["imgs"]); tiles=[str(t) for t in z["tiles"]]
meta=json.load(open("outputs/template_lab/templates/all_templates.json",encoding="utf-8"))
cap=cv2.VideoCapture(r"data/uploads/麻将素材1.mp4"); fps=cap.get(cv2.CAP_PROP_FPS)
con=sqlite3.connect("file:data/learning/corrections.db?mode=ro",uri=True); con.row_factory=sqlite3.Row
picks=[('43.34','西风',71),('47.148','西风',95),('74.063','红中',79),('75.662','9万',113),('72.291','9万',106),('81.23','9万',80),
       ('70.409','1条',92),('72.957','1条',98),('70.333','发财',105)]
byid={r["id"]:dict(r) for r in con.execute("select * from corrections")}
for ts,label,cid in picks:
    r=byid[cid]; t=float(ts); b=json.loads(r["bbox"])
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(round(t*fps))); ok,img=cap.read()
    x0,y0,x1,y1=[int(round(v)) for v in b]
    x0=max(0,x0); y0=max(0,y0); x1=min(1920,x1); y1=min(1080,y1)
    crop=img[y0:y1,x0:x1]
    imgs.append(cv2.resize(crop,(72,104),interpolation=cv2.INTER_AREA)); tiles.append(label)
    meta.append({"idx":len(imgs)-1,"tile":label,"t":t,"bbox":[x0,y0,x1,y1],"src":"corrections"})
np.savez_compressed("outputs/template_lab/templates/all_templates.npz",imgs=np.stack(imgs),tiles=np.array(tiles))
json.dump(meta,open("outputs/template_lab/templates/all_templates.json","w",encoding="utf-8"),ensure_ascii=False,indent=0)
import collections
print("total",len(tiles),"classes",len(set(tiles))); print(dict(collections.Counter(tiles)))
